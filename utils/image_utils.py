"""Image processing utilities for the neuro-symbolic AI system."""

from pathlib import Path
from typing import Tuple, Optional, Union
import numpy as np
from PIL import Image
from utils.logging import get_logger

logger = get_logger(__name__)


def load_image(image_path: str) -> Image.Image:
    """
    Load an image from file.
    
    Args:
        image_path: Path to the image file
    
    Returns:
        PIL Image object
    
    Raises:
        FileNotFoundError: If image file doesn't exist
        Exception: If image cannot be loaded
    """
    img_file = Path(image_path)
    
    if not img_file.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    try:
        image = Image.open(img_file)
        logger.debug(f"Loaded image: {image_path} (size: {image.size}, mode: {image.mode})")
        return image
    
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        raise


def preprocess_image(
    image: Union[str, Image.Image],
    target_size: Optional[Tuple[int, int]] = None,
    normalize: bool = True,
    convert_rgb: bool = True
) -> np.ndarray:
    """
    Preprocess an image for model input.
    
    Args:
        image: Path to image file or PIL Image object
        target_size: Target size as (width, height). If None, keeps original size
        normalize: Whether to normalize pixel values to [0, 1]
        convert_rgb: Whether to convert image to RGB mode
    
    Returns:
        Preprocessed image as numpy array
    """
    # Load image if path is provided
    if isinstance(image, str):
        image = load_image(image)
    
    # Convert to RGB if needed
    if convert_rgb and image.mode != 'RGB':
        image = image.convert('RGB')
        logger.debug(f"Converted image to RGB mode")
    
    # Resize if target size is specified
    if target_size:
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        logger.debug(f"Resized image to {target_size}")
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Normalize if requested
    if normalize:
        img_array = img_array.astype(np.float32) / 255.0
        logger.debug("Normalized image to [0, 1]")
    
    return img_array


def resize_image(
    image: Union[str, Image.Image],
    target_size: Tuple[int, int],
    maintain_aspect_ratio: bool = False
) -> Image.Image:
    """
    Resize an image to target size.
    
    Args:
        image: Path to image file or PIL Image object
        target_size: Target size as (width, height)
        maintain_aspect_ratio: If True, maintains aspect ratio and pads
    
    Returns:
        Resized PIL Image
    """
    # Load image if path is provided
    if isinstance(image, str):
        image = load_image(image)
    
    if not maintain_aspect_ratio:
        return image.resize(target_size, Image.Resampling.LANCZOS)
    
    # Calculate aspect ratio
    original_width, original_height = image.size
    target_width, target_height = target_size
    
    ratio = min(target_width / original_width, target_height / original_height)
    new_size = (int(original_width * ratio), int(original_height * ratio))
    
    # Resize image
    resized = image.resize(new_size, Image.Resampling.LANCZOS)
    
    # Create new image with padding
    new_image = Image.new('RGB', target_size, (0, 0, 0))
    paste_x = (target_width - new_size[0]) // 2
    paste_y = (target_height - new_size[1]) // 2
    new_image.paste(resized, (paste_x, paste_y))
    
    logger.debug(f"Resized image from {image.size} to {target_size} (aspect ratio maintained)")
    
    return new_image


def convert_image_format(
    image_path: str,
    output_path: str,
    output_format: str = 'PNG'
) -> None:
    """
    Convert image to a different format.
    
    Args:
        image_path: Path to input image
        output_path: Path to save converted image
        output_format: Target format (PNG, JPEG, etc.)
    """
    image = load_image(image_path)
    
    # Convert RGBA to RGB for JPEG
    if output_format.upper() == 'JPEG' and image.mode == 'RGBA':
        rgb_image = Image.new('RGB', image.size, (255, 255, 255))
        rgb_image.paste(image, mask=image.split()[3])
        image = rgb_image
    
    image.save(output_path, format=output_format)
    logger.info(f"Converted image to {output_format}: {output_path}")


def get_image_info(image_path: str) -> dict:
    """
    Get information about an image.
    
    Args:
        image_path: Path to the image file
    
    Returns:
        Dictionary containing image information
    """
    image = load_image(image_path)
    
    return {
        'path': image_path,
        'size': image.size,
        'width': image.size[0],
        'height': image.size[1],
        'mode': image.mode,
        'format': image.format,
        'file_size': Path(image_path).stat().st_size,
    }


def crop_image(
    image: Union[str, Image.Image],
    box: Tuple[int, int, int, int]
) -> Image.Image:
    """
    Crop an image to specified box.
    
    Args:
        image: Path to image file or PIL Image object
        box: Tuple of (left, upper, right, lower) coordinates
    
    Returns:
        Cropped PIL Image
    """
    # Load image if path is provided
    if isinstance(image, str):
        image = load_image(image)
    
    cropped = image.crop(box)
    logger.debug(f"Cropped image to box {box}")
    
    return cropped


def create_thumbnail(
    image_path: str,
    output_path: str,
    size: Tuple[int, int] = (128, 128)
) -> None:
    """
    Create a thumbnail of an image.
    
    Args:
        image_path: Path to input image
        output_path: Path to save thumbnail
        size: Thumbnail size as (width, height)
    """
    image = load_image(image_path)
    image.thumbnail(size, Image.Resampling.LANCZOS)
    image.save(output_path)
    logger.info(f"Created thumbnail: {output_path}")
