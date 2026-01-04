"""
Face analysis module for Symboliq Optician.
Uses MediaPipe Tasks API (FaceLandmarker) to detect facial landmarks and classify face shape.
"""

import cv2
import numpy as np
import mediapipe as mp
import requests
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
from utils.logging import get_logger

logger = get_logger(__name__)

class FaceAnalyzer:
    """Analyzes face shape using MediaPipe FaceLandmarker."""
    
    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    
    def __init__(self, model_dir: str = "mcp_server/optician/data"):
        """Initialize MediaPipe FaceLandmarker."""
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / "face_landmarker.task"
        
        self._ensure_model_exists()
        
        # Initialize Landmarker
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
        
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        
        self.landmarker = FaceLandmarker.create_from_options(options)
        
        # Key landmark indices (Same as Face Mesh)
        self.LANDMARKS = {
            # Face contour
            'chin': 152,
            'forehead': 10,
            
            # Width measurements
            'cheek_left': 234,
            'cheek_right': 454,
            'jaw_left': 58,
            'jaw_right': 288,
            
            # For glasses placement (Virtual Try-On)
            'left_eye_outer': 33,
            'left_eye_inner': 133,
            'right_eye_outer': 263,
            'right_eye_inner': 362,
            'nose_bridge': 168,  # Between eyes
            'nose_tip': 1
        }
        
    def _ensure_model_exists(self):
        """Download model if not present."""
        if not self.model_path.exists():
            logger.info(f"Downloading face_landmarker model to {self.model_path}...")
            try:
                response = requests.get(self.MODEL_URL, timeout=60)
                response.raise_for_status()
                with open(self.model_path, 'wb') as f:
                    f.write(response.content)
                logger.info("Model downloaded successfully.")
            except Exception as e:
                logger.error(f"Failed to download model: {e}")
                raise RuntimeError(f"Could not download FaceLandmarker model: {e}")

    def analyze_image(self, image_path: str) -> dict:
        """
        Analyze face in the image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing shape analysis and landmarks
        """
        if not image_path:
             raise ValueError("image_path is None or empty in analyze_image. Ensure the file was uploaded and path passed correctly.")

        try:
            # Load image using MediaPipe attributes
            mp_image = mp.Image.create_from_file(image_path)
            
            # Detect faces
            detection_result = self.landmarker.detect(mp_image)
            
            if not detection_result.face_landmarks:
                raise ValueError("No face detected in the image")
                
            # Get first face
            face_landmarks = detection_result.face_landmarks[0]
            
            # Get image dimensions for normalization
            h, w = mp_image.height, mp_image.width
            
            # Extract key points (normalized 0-1 to pixel coordinates)
            points = {}
            for name, idx in self.LANDMARKS.items():
                landmark = face_landmarks[idx]
                points[name] = (int(landmark.x * w), int(landmark.y * h))
                
            # Get all landmarks for advanced try-on
            all_landmarks = [
                (int(lm.x * w), int(lm.y * h)) 
                for lm in face_landmarks
            ]
            
            # Calculate measurements
            face_width = self._distance(points['cheek_left'], points['cheek_right'])
            face_height = self._distance(points['forehead'], points['chin'])
            jaw_width = self._distance(points['jaw_left'], points['jaw_right'])
            
            # Calculate ratios
            width_height_ratio = face_width / face_height if face_height > 0 else 0
            jaw_cheek_ratio = jaw_width / face_width if face_width > 0 else 0
            
            # Determine shape
            shape = self._classify_shape(width_height_ratio, jaw_cheek_ratio)
            recommendations = self._get_recommendations(shape)
            
            logger.info(f"Analyzed face: shape={shape}, w/h={width_height_ratio:.2f}, j/c={jaw_cheek_ratio:.2f}")
            
            return {
                "shape": shape,
                "ratios": {
                    "width_height": round(width_height_ratio, 2),
                    "jaw_cheek": round(jaw_cheek_ratio, 2)
                },
                "recommendations": recommendations,
                "landmarks": points,  # Key points
                "all_landmarks": all_landmarks,  # Full mesh
                "image_dims": {"width": w, "height": h}
            }
            
        except Exception as e:
            logger.error(f"Error analyzing face: {e}")
            raise

    def _distance(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance between two points."""
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def _classify_shape(self, wh_ratio: float, jc_ratio: float) -> str:
        """Classify face shape based on geometric ratios."""
        if jc_ratio > 0.9:
            return "Square"
        elif wh_ratio > 0.85:
            return "Round"
        elif jc_ratio < 0.8:
            return "Heart"
        else:
            return "Oval"

    def _get_recommendations(self, shape: str) -> dict:
        """Get glasses recommendations based on face shape."""
        recommendations = {
            "Square": {
                "best_styles": ["Round", "Oval", "Aviator", "Cat Eye"],
                "avoid": ["Square", "Geometric"],
                "reason": "Soft, curved frames balance strong jawlines."
            },
            "Round": {
                "best_styles": ["Rectangular", "Square", "Geometric", "Wayfarer"],
                "avoid": ["Round", "Small"],
                "reason": "Angular frames add definition to soft features."
            },
            "Heart": {
                "best_styles": ["Aviator", "Wayfarer", "Oval", "Rimless"],
                "avoid": ["Top-heavy", "Decorated tops"],
                "reason": "Frames that are wider at the bottom balance a narrow chin."
            },
            "Oval": {
                "best_styles": ["Any", "Rectangular", "Round", "Aviator"],
                "avoid": ["Oversized (if they cover eyebrows)"],
                "reason": "Balanced proportions suit almost any frame style."
            }
        }
        return recommendations.get(shape, recommendations["Oval"])
