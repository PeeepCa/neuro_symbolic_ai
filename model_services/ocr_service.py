"""OCR service for text extraction from images using EasyOCR.

EasyOCR provides GPU-accelerated OCR with no external dependencies.
"""

import logging
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
import yaml
import time

logger = logging.getLogger(__name__)

# Try to import required libraries
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    logger.warning("PIL not installed. Install with: pip install Pillow")

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.error("easyocr not installed. Install with: pip install easyocr")


class OCRService:
    """
    OCR service using EasyOCR.
    
    EasyOCR provides:
    - GPU acceleration (CUDA, MPS)
    - No external dependencies
    - Multiple language support
    - Good accuracy
    """
    
    def __init__(
        self,
        config: Optional[Union[str, Dict]] = None,
        lang: str = "en"
    ):
        """
        Initialize OCR service.
        
        Args:
            config: Optional config path or dict (not used, for API compatibility)
            lang: Language code ('en', 'de', 'fr', etc.)
        """
        self.lang = lang
        self.reader = None
        self.backend = "easyocr" if EASYOCR_AVAILABLE else None
        
        if not EASYOCR_AVAILABLE:
            logger.error("EasyOCR not available - OCR will not work")
        
        logger.info(f"OCRService initialized (backend={self.backend}, lang={self.lang})")
    
    def _init_easyocr(self):
        """Initialize EasyOCR reader lazily."""
        if self.reader is None and EASYOCR_AVAILABLE:
            logger.info("Initializing EasyOCR reader...")
            # Map common language codes
            lang_map = {'eng': 'en', 'deu': 'de', 'fra': 'fr', 'spa': 'es'}
            lang = lang_map.get(self.lang, self.lang)
            
            # Initialize with GPU if available
            self.reader = easyocr.Reader([lang], gpu=True)
            logger.info("EasyOCR reader initialized")
    
    def extract_text(
        self,
        image_path: str,
        return_boxes: bool = False,
        confidence_threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Extract text from an image.
        
        Args:
            image_path: Path to the image file
            return_boxes: Whether to return bounding box coordinates
            confidence_threshold: Minimum confidence score (0-1)
            
        Returns:
            Dictionary containing extracted text and metadata
        """
        if not PIL_AVAILABLE:
            return {'text': '', 'segments': [], 'error': 'PIL not installed'}
        
        if not EASYOCR_AVAILABLE:
            return {'text': '', 'segments': [], 'error': 'EasyOCR not installed'}
        
        try:
            self._init_easyocr()
            
            if self.reader is None:
                return {'text': '', 'segments': [], 'error': 'EasyOCR reader not initialized'}
            
            logger.info(f"Performing EasyOCR on image: {image_path}")
            start_time = time.time()
            
            # Run EasyOCR
            results = self.reader.readtext(image_path)
            logger.info(f"EasyOCR returned {len(results)} raw results")
            
            # Parse results
            segments = []
            boxes = []
            confidence_scores = []
            
            for (bbox, text, conf) in results:
                if conf >= confidence_threshold:
                    segments.append(text)
                    confidence_scores.append(conf)
                    if return_boxes:
                        x_coords = [p[0] for p in bbox]
                        y_coords = [p[1] for p in bbox]
                        boxes.append([
                            min(x_coords),
                            min(y_coords),
                            max(x_coords) - min(x_coords),
                            max(y_coords) - min(y_coords)
                        ])
            
            full_text = ' '.join(segments)
            avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0
            inference_time = time.time() - start_time
            
            logger.info(f"EasyOCR extracted {len(segments)} text segments in {inference_time:.2f}s")
            
            result = {
                'text': full_text,
                'segments': segments,
                'confidence_scores': confidence_scores,
                'average_confidence': avg_confidence,
                'inference_time': inference_time
            }
            
            if return_boxes:
                result['boxes'] = boxes
            
            return result
            
        except Exception as e:
            logger.error(f"EasyOCR failed: {e}", exc_info=True)
            return {'text': '', 'segments': [], 'error': str(e)}
    
    def extract_text_from_region(
        self,
        image_path: str,
        region: Tuple[int, int, int, int]
    ) -> str:
        """
        Extract text from a specific region of an image.
        
        Args:
            image_path: Path to the image file
            region: Tuple of (left, top, right, bottom) coordinates
            
        Returns:
            Extracted text from the region
        """
        if not PIL_AVAILABLE:
            return ""
        
        try:
            image = Image.open(image_path)
            cropped = image.crop(region)
            
            # Save to temp file
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                tmp_path = tmp.name
                cropped.save(tmp_path)
            
            result = self.extract_text(tmp_path)
            
            # Cleanup
            Path(tmp_path).unlink(missing_ok=True)
            
            return result.get('text', '')
            
        except Exception as e:
            logger.error(f"Region OCR failed: {e}")
            return ""
    
    def batch_extract_text(
        self,
        image_paths: List[str],
        confidence_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """Extract text from multiple images."""
        results = []
        for i, image_path in enumerate(image_paths):
            logger.info(f"Processing image {i+1}/{len(image_paths)}")
            result = self.extract_text(image_path, confidence_threshold=confidence_threshold)
            results.append(result)
        return results
    
    def detect_text_regions(
        self,
        image_path: str,
        confidence_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """Detect text regions with bounding boxes."""
        result = self.extract_text(
            image_path,
            return_boxes=True,
            confidence_threshold=confidence_threshold
        )
        
        regions = []
        boxes = result.get('boxes', [])
        segments = result.get('segments', [])
        confidence_scores = result.get('confidence_scores', [])
        
        for i, (box, text, conf) in enumerate(zip(boxes, segments, confidence_scores)):
            regions.append({
                'id': i,
                'box': box,
                'text': text,
                'confidence': conf
            })
        
        return regions


# Convenience function
def extract_text_from_image(image_path: str, lang: str = "en") -> str:
    """Quick OCR function."""
    service = OCRService(lang=lang)
    result = service.extract_text(image_path)
    return result.get('text', '')
