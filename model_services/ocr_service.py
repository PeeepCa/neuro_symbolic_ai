"""OCR service using PaddleOCR."""

from typing import List, Dict, Tuple, Optional, Union
import yaml
import numpy as np
from paddleocr import PaddleOCR
from utils.logging import get_logger
from utils.image_utils import load_image

logger = get_logger(__name__)


class OCRService:
    """Service for optical character recognition using PaddleOCR."""
    
    def __init__(self, config_path: Union[str, Dict] = "config.yaml"):
        """
        Initialize the OCR service.
        
        Args:
            config_path: Path to configuration file OR configuration dictionary
        """
        if isinstance(config_path, dict):
            self.config = config_path
        else:
            self.config = self._load_config(config_path)
        self.model_config = self.config['models']['ocr']
        self.ocr = None
        
        logger.info("OCRService initialized")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def load_model(self) -> None:
        """Load the PaddleOCR model."""
        if self.ocr is not None:
            logger.info("OCR model already loaded")
            return
        
        try:
            lang = self.model_config.get('lang', 'en')
            use_angle_cls = self.model_config.get('use_angle_cls', True)
            use_gpu = self.model_config.get('use_gpu', False)
            
            logger.info(f"Loading PaddleOCR model (lang={lang}, gpu={use_gpu})")
            
            self.ocr = PaddleOCR(
                lang=lang,
                use_angle_cls=use_angle_cls,
                use_gpu=use_gpu,
                show_log=False
            )
            
            logger.info("OCR model loaded successfully")
        
        except Exception as e:
            logger.error(f"Failed to load OCR model: {e}")
            raise
    
    def extract_text(
        self,
        image_path: str,
        return_boxes: bool = False,
        confidence_threshold: float = 0.5
    ) -> Dict[str, any]:
        """
        Extract text from an image.
        
        Args:
            image_path: Path to the image file
            return_boxes: Whether to return bounding box coordinates
            confidence_threshold: Minimum confidence score for text detection
        
        Returns:
            Dictionary containing extracted text and optionally bounding boxes
        """
        if self.ocr is None:
            self.load_model()
        
        try:
            logger.info(f"Performing OCR on image: {image_path}")
            
            # Run OCR
            result = self.ocr.ocr(image_path, cls=True)
            
            if not result or not result[0]:
                logger.warning(f"No text detected in image: {image_path}")
                return {
                    'text': '',
                    'boxes': [] if return_boxes else None,
                    'confidence_scores': []
                }
            
            # Parse results
            extracted_text = []
            boxes = []
            confidence_scores = []
            
            for line in result[0]:
                box = line[0]  # Bounding box coordinates
                text_info = line[1]  # (text, confidence)
                text = text_info[0]
                confidence = text_info[1]
                
                if confidence >= confidence_threshold:
                    extracted_text.append(text)
                    confidence_scores.append(confidence)
                    
                    if return_boxes:
                        boxes.append(box)
            
            # Combine all text
            full_text = ' '.join(extracted_text)
            
            logger.info(f"Extracted {len(extracted_text)} text segments from image")
            
            result_dict = {
                'text': full_text,
                'segments': extracted_text,
                'confidence_scores': confidence_scores,
                'average_confidence': sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0
            }
            
            if return_boxes:
                result_dict['boxes'] = boxes
            
            return result_dict
        
        except Exception as e:
            logger.error(f"Error during OCR: {e}")
            raise
    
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
        if self.ocr is None:
            self.load_model()
        
        try:
            # Load and crop image
            from utils.image_utils import crop_image
            from PIL import Image
            import tempfile
            import os
            
            image = load_image(image_path)
            cropped = crop_image(image, region)
            
            # Save cropped image temporarily
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                tmp_path = tmp.name
                cropped.save(tmp_path)
            
            # Extract text from cropped region
            result = self.extract_text(tmp_path)
            
            # Clean up temporary file
            os.unlink(tmp_path)
            
            return result['text']
        
        except Exception as e:
            logger.error(f"Error extracting text from region: {e}")
            raise
    
    def batch_extract_text(
        self,
        image_paths: List[str],
        confidence_threshold: float = 0.5
    ) -> List[Dict[str, any]]:
        """
        Extract text from multiple images.
        
        Args:
            image_paths: List of image file paths
            confidence_threshold: Minimum confidence score for text detection
        
        Returns:
            List of extraction results
        """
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
    ) -> List[Dict[str, any]]:
        """
        Detect text regions in an image without extracting text.
        
        Args:
            image_path: Path to the image file
            confidence_threshold: Minimum confidence score for text detection
        
        Returns:
            List of detected text regions with bounding boxes
        """
        result = self.extract_text(
            image_path,
            return_boxes=True,
            confidence_threshold=confidence_threshold
        )
        
        regions = []
        for i, (box, text, confidence) in enumerate(zip(
            result.get('boxes', []),
            result.get('segments', []),
            result.get('confidence_scores', [])
        )):
            regions.append({
                'id': i,
                'box': box,
                'text': text,
                'confidence': confidence
            })
        
        return regions


# Convenience function
def extract_text_from_image(image_path: str, config_path: str = "config.yaml") -> str:
    """Quick OCR function."""
    service = OCRService(config_path)
    result = service.extract_text(image_path)
    return result['text']
