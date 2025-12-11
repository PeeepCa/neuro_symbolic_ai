"""Vision classification service using MobileNetV3."""

import torch
import torch.nn as nn
from torchvision import models, transforms
from typing import List, Dict, Tuple, Union
import yaml
from PIL import Image
from utils.logging import get_logger
from utils.image_utils import load_image

logger = get_logger(__name__)


class VisionService:
    """Service for image classification using MobileNetV3."""
    
    def __init__(self, config_path: Union[str, Dict] = "config.yaml"):
        """
        Initialize the vision service.
        
        Args:
            config_path: Path to configuration file OR configuration dictionary
        """
        if isinstance(config_path, dict):
            self.config = config_path
        else:
            self.config = self._load_config(config_path)
        self.model_config = self.config['models']['vision']
        self.device = self._get_device()
        self.model = None
        self.transform = None
        self.class_labels = None
        
        logger.info("VisionService initialized")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_device(self) -> str:
        """Determine the appropriate device for model execution.
        
        Supports 'auto' mode which automatically detects the best available device.
        Priority: CUDA → MPS (Apple Silicon) → CPU
        """
        device_config = self.model_config.get('device', 'cpu')
        
        # Auto-detect best available device
        if device_config == 'auto':
            if torch.cuda.is_available():
                logger.info("Auto-detected CUDA GPU, using cuda")
                return 'cuda'
            elif torch.backends.mps.is_available():
                logger.info("Auto-detected Apple Silicon, using MPS")
                return 'mps'
            else:
                logger.info("No GPU detected, using CPU")
                return 'cpu'
        
        # Explicit device selection with fallback
        if device_config == 'mps' and torch.backends.mps.is_available():
            return 'mps'
        elif device_config == 'cuda' and torch.cuda.is_available():
            return 'cuda'
        elif device_config == 'cpu':
            return 'cpu'
        else:
            logger.warning(f"Requested device '{device_config}' not available, falling back to CPU")
            return 'cpu'
    
    def load_model(self) -> None:
        """Load the MobileNetV3 model."""
        if self.model is not None:
            logger.info("Model already loaded")
            return
        
        try:
            logger.info("Loading MobileNetV3 model")
            
            # Load pretrained MobileNetV3-small
            self.model = models.mobilenet_v3_small(pretrained=True)
            self.model.to(self.device)
            self.model.eval()
            
            # Define image preprocessing transform
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
            
            # Load ImageNet class labels
            self._load_imagenet_labels()
            
            logger.info(f"Model loaded successfully on {self.device}")
        
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _load_imagenet_labels(self) -> None:
        """Load ImageNet class labels."""
        try:
            # Try to load from file first
            import json
            from pathlib import Path
            
            labels_file = Path("models/vision/imagenet_labels.json")
            
            if labels_file.exists():
                with open(labels_file, 'r') as f:
                    self.class_labels = json.load(f)
            else:
                # Use a subset of common ImageNet labels as fallback
                logger.warning("ImageNet labels file not found, using generic labels")
                self.class_labels = {i: f"class_{i}" for i in range(1000)}
        
        except Exception as e:
            logger.warning(f"Could not load ImageNet labels: {e}")
            self.class_labels = {i: f"class_{i}" for i in range(1000)}
    
    def classify(
        self,
        image_path: str,
        top_k: int = 5
    ) -> List[Dict[str, any]]:
        """
        Classify an image.
        
        Args:
            image_path: Path to the image file
            top_k: Number of top predictions to return
        
        Returns:
            List of top-k predictions with class names and confidence scores
        """
        if self.model is None:
            self.load_model()
        
        try:
            # Load and preprocess image
            image = load_image(image_path)
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            input_tensor = self.transform(image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            # Run inference
            with torch.no_grad():
                output = self.model(input_batch)
            
            # Get probabilities
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            
            # Get top-k predictions
            top_probs, top_indices = torch.topk(probabilities, top_k)
            
            # Format results
            predictions = []
            for prob, idx in zip(top_probs, top_indices):
                class_idx = idx.item()
                predictions.append({
                    'class_id': class_idx,
                    'class_name': self.class_labels.get(class_idx, f"class_{class_idx}"),
                    'confidence': prob.item()
                })
            
            logger.info(f"Classified image: {predictions[0]['class_name']} ({predictions[0]['confidence']:.2%})")
            return predictions
        
        except Exception as e:
            logger.error(f"Error during classification: {e}")
            raise
    
    def batch_classify(
        self,
        image_paths: List[str],
        top_k: int = 5
    ) -> List[List[Dict[str, any]]]:
        """
        Classify multiple images.
        
        Args:
            image_paths: List of image file paths
            top_k: Number of top predictions to return per image
        
        Returns:
            List of prediction lists
        """
        results = []
        
        for i, image_path in enumerate(image_paths):
            logger.info(f"Classifying image {i+1}/{len(image_paths)}")
            predictions = self.classify(image_path, top_k=top_k)
            results.append(predictions)
        
        return results
    
    def extract_features(
        self,
        image_path: str
    ) -> torch.Tensor:
        """
        Extract feature vector from an image.
        
        Args:
            image_path: Path to the image file
        
        Returns:
            Feature vector as torch tensor
        """
        if self.model is None:
            self.load_model()
        
        try:
            # Load and preprocess image
            image = load_image(image_path)
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            input_tensor = self.transform(image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            # Extract features from second-to-last layer
            features = None
            
            def hook(module, input, output):
                nonlocal features
                features = output
            
            # Register hook on the classifier
            handle = self.model.classifier.register_forward_hook(hook)
            
            # Run forward pass
            with torch.no_grad():
                _ = self.model(input_batch)
            
            # Remove hook
            handle.remove()
            
            logger.info(f"Extracted feature vector of shape {features.shape}")
            return features.squeeze()
        
        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            raise
    
    def compare_images(
        self,
        image_path1: str,
        image_path2: str
    ) -> float:
        """
        Compare similarity between two images using feature vectors.
        
        Args:
            image_path1: Path to first image
            image_path2: Path to second image
        
        Returns:
            Similarity score (cosine similarity)
        """
        try:
            # Extract features
            features1 = self.extract_features(image_path1)
            features2 = self.extract_features(image_path2)
            
            # Compute cosine similarity
            similarity = torch.nn.functional.cosine_similarity(
                features1.unsqueeze(0),
                features2.unsqueeze(0)
            ).item()
            
            logger.info(f"Image similarity: {similarity:.4f}")
            return similarity
        
        except Exception as e:
            logger.error(f"Error comparing images: {e}")
            raise
    
    def unload_model(self) -> None:
        """Unload the model from memory."""
        if self.model is not None:
            del self.model
            self.model = None
            
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            elif self.device == 'mps':
                torch.mps.empty_cache()
            
            logger.info("Model unloaded from memory")


# Convenience function
def classify_image(image_path: str, top_k: int = 5, config_path: str = "config.yaml") -> List[Dict[str, any]]:
    """Quick image classification function."""
    service = VisionService(config_path)
    return service.classify(image_path, top_k=top_k)
