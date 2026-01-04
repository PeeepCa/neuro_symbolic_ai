"""
Virtual Try-On module for Symboliq Optician.
Overlays glasses images onto face images using landmarks.
"""

import cv2
import numpy as np
import uuid
from pathlib import Path
from typing import Dict, Optional, Tuple
from utils.logging import get_logger

logger = get_logger(__name__)

class VirtualTryOn:
    """Handles virtual try-on of glasses."""
    
    def __init__(self, output_dir: str = "mcp_server/optician/data/tryon_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def overlay_glasses(
        self,
        face_path: str,
        glasses_path: str,
        landmarks: Dict[str, Tuple[int, int]]
    ) -> Dict[str, str]:
        """
        Overlay glasses onto a face image.
        
        Args:
            face_path: Path to user's face photo
            glasses_path: Path to glasses PNG (must have alpha channel)
            landmarks: Dictionary of key landmarks from FaceAnalyzer
            
        Returns:
            Dictionary with paths to the generated image
        """
        try:
            # 1. Load images
            face_img = cv2.imread(face_path)
            if face_img is None:
                raise ValueError(f"Could not load face image: {face_path}")
                
            # Read glasses with alpha channel
            glasses_img = cv2.imread(glasses_path, cv2.IMREAD_UNCHANGED)
            if glasses_img is None:
                raise ValueError(f"Could not load glasses image: {glasses_path}")
                
            # Check if glasses have alpha channel
            if glasses_img.shape[2] != 4:
                # If no alpha, assume white background and convert to transparent
                logger.warning("Glasses image has no alpha channel. Attempting to add one.")
                glasses_img = self._add_alpha_channel(glasses_img)
            
            # [NEW] Auto-crop to content to remove whitespace
            glasses_img = self._crop_to_content(glasses_img)
            
            # 2. Key landmarks
            # Eyes: Uses outer corners for width/rotation
            left_eye = landmarks['left_eye_outer']  # (x, y)
            right_eye = landmarks['right_eye_outer']
            
            # 3. Calculate Geometry & Scaling
            
            # Calculate Face Width (Cheek-to-Cheek) for better scaling
            if 'cheek_left' in landmarks and 'cheek_right' in landmarks:
                p1 = landmarks['cheek_left']
                p2 = landmarks['cheek_right']
                face_width = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
            else:
                 # Fallback to eyes (Eye width * ~2.0 equals face width roughly?)
                 eye_dist = np.sqrt((left_eye[0]-right_eye[0])**2 + (left_eye[1]-right_eye[1])**2)
                 face_width = eye_dist * 1.8

            # Scaling: Glasses should be slightly wider than face (Cheek width)
            GLASSES_WIDTH_FACTOR = 1.05 # 5% wider than face cheekbones
            target_width = int(face_width * GLASSES_WIDTH_FACTOR)
            
            # Angle: Rotation of face (using eyes)
            delta_x = right_eye[0] - left_eye[0]
            delta_y = right_eye[1] - left_eye[1]
            angle = np.degrees(np.arctan2(delta_y, delta_x))
            
            # Center point: Midpoint between eyes
            center_x = (left_eye[0] + right_eye[0]) // 2
            center_y = (left_eye[1] + right_eye[1]) // 2
            
            # 4. Transform Glasses
            
            # Resize
            scale = target_width / glasses_img.shape[1]
            target_height = int(glasses_img.shape[0] * scale)
            glasses_resized = cv2.resize(glasses_img, (target_width, target_height), interpolation=cv2.INTER_AREA)
            
            # Rotate
            glasses_rotated = self._rotate_image(glasses_resized, -angle)
            
            # 5. Position Calculation
            
            # The glasses center should align with the nose bridge (or slightly above eye line)
            # Calculate overlay position
            g_h, g_w = glasses_rotated.shape[:2]
            
            # Center of the glasses image
            g_center_x = g_w // 2
            g_center_y = g_h // 2
            
            # Top-left corner on face image
            # Adjustment: Move slightly down from eye midpoint? Or use nose bridge?
            # Nose bridge is typically where the bridge sits.
            if 'nose_bridge' in landmarks:
                bridge = landmarks['nose_bridge']
                # But glasses image center might not be the bridge (if frame is tall).
                # Assuming glasses image is centered.
                # Align glasses center Y with bridge Y?
                center_y = bridge[1]
                
                # Fine-tune: often slightly lower than high bridge landmark
                # center_y += int(face_width * 0.05)
            
            x1 = center_x - g_center_x
            y1 = center_y - g_center_y
            
            # 6. Composite Images
            result_img = self._overlay_transparent(face_img, glasses_rotated, x1, y1)
            
            # 7. Save Output
            filename = f"tryon_{uuid.uuid4().hex[:8]}.jpg"
            output_path = self.output_dir / filename
            
            cv2.imwrite(str(output_path), result_img)
            
            logger.info(f"Generated try-on image: {output_path}")
            
            return {
                "filename": filename,
                "path": str(output_path),
                "url_suffix": f"/optician/tryon/{filename}"
            }
            
        except Exception as e:
            logger.error(f"Error in virtual try-on: {e}")
            raise

    def _rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image around its center while keeping full content."""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Calculate new bounding dimensions
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        # Adjust translation
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        
        return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

        return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

    def _crop_to_content(self, image: np.ndarray) -> np.ndarray:
        """Crop image to visible content (remove transparent borders)."""
        # Alpha channel is at index 3
        if image.shape[2] < 4: return image
        
        alpha = image[:, :, 3]
        # Find non-zero alpha
        coords = cv2.findNonZero(alpha)
        if coords is None: return image # Empty image
        
        x, y, w, h = cv2.boundingRect(coords)
        # Add small padding?
        return image[y:y+h, x:x+w]

    def _overlay_transparent(self, background: np.ndarray, foreground: np.ndarray, x_offset: int, y_offset: int) -> np.ndarray:
        """Overlay transparent PNG onto background."""
        bg_h, bg_w, bg_channels = background.shape
        fg_h, fg_w, fg_channels = foreground.shape
        
        # Ensure foreground has alpha channel
        if fg_channels < 4:
            return background
        
        # Crop foreground if it goes outside background
        if x_offset >= bg_w or y_offset >= bg_h:
            return background
            
        w = fg_w
        h = fg_h
        
        if x_offset < 0:
            w += x_offset
            foreground = foreground[:, -x_offset:]
            x_offset = 0
            
        if y_offset < 0:
            h += y_offset
            foreground = foreground[-y_offset:, :]
            y_offset = 0
            
        if x_offset + w > bg_w:
            w = bg_w - x_offset
            foreground = foreground[:, :w]
            
        if y_offset + h > bg_h:
            h = bg_h - y_offset
            foreground = foreground[:h, :]
            
        if w <= 0 or h <= 0:
            return background
            
        # Extract alpha channel
        alpha = foreground[:, :, 3] / 255.0
        
        # Separate RGB channels
        fg_rgb = foreground[:, :, :3]
        
        # Get ROI from background
        bg_roi = background[y_offset:y_offset+h, x_offset:x_offset+w]
        
        # Blend
        for c in range(3):
            bg_roi[:, :, c] = (alpha * fg_rgb[:, :, c] + (1.0 - alpha) * bg_roi[:, :, c])
            
        # Put back
        result = background.copy()
        result[y_offset:y_offset+h, x_offset:x_offset+w] = bg_roi
        
        return result
        
    def _add_alpha_channel(self, image: np.ndarray) -> np.ndarray:
        """Add alpha channel to RGB image, making white pixels transparent."""
        # Convert to RGBA
        rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        
        # Find white pixels (approximate)
        threshold = 240
        white = np.all(image >= [threshold, threshold, threshold], axis=2)
        
        # Set alpha to 0 for white pixels
        rgba[white, 3] = 0
        
        return rgba
