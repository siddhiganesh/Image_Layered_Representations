import torch
from PIL import Image
from typing import Tuple, Union
import numpy as np
import os
from pathlib import Path

from .device import get_device

def load_image(image_path: Union[str, Path]) -> Image.Image:
    """Loads an image from the given path."""
    try:
        img = Image.open(image_path).convert("RGB")
        print(f"🖼️ Loaded image: {image_path}")
        return img
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: Image file not found at {image_path}")
    except Exception as e:
        raise IOError(f"Error loading image: {e}")

def save_image(image: Image.Image, path: Path) -> None:
    """Saves a PIL Image to the specified path."""
    try:
        image.save(path)
        print(f"💾 Saved image to: {path}")
    except Exception as e:
        raise IOError(f"Error saving image to {path}: {e}")

def resize_image(image: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
    """Resizes an image while preserving aspect ratio (letterboxing/padding)."""
    width, height = target_size
    original_width, original_height = image.size
    aspect_ratio = original_width / original_height
    
    if aspect_ratio > width / height:
        # Width is the limiting factor
        new_width = width
        new_height = int(new_width / aspect_ratio)
    else:
        # Height is the limiting factor
        new_height = height
        new_width = int(new_height * aspect_ratio)

    resized_img = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # If we need strict square cropping/padding for model input, this needs adjustment.
    # For simplicity in this pipeline, we will resize directly to target_size (640x480 or similar)
    # If the target size is meant to be exactly WxH, we force it.
    
    if new_width != width or new_height != height:
        # Simple resize for model input
        return image.resize(target_size, Image.Resampling.LANCZOS)
    
    return resized_img


def composite_images(
    base_image: Image.Image, 
    layer_images: list[Tuple[Image.Image, float]], 
    layer_alphas: list[float],
    composite_order: list[int] # Indices of layers to composite (e.g., far-to-near)
) -> Image.Image:
    """
    Composites multiple RGBA layers onto a base image using alpha blending.

    Args:
        base_image: The initial RGB image.
        layer_images: List of (Image, alpha) tuples for each layer.
        layer_alphas: List of alpha values corresponding to layer_images.
        composite_order: List of indices of layers to composite (e.g., [2, 1, 0] for far-to-near).

    Returns:
        The final composited RGBA image.
    """
    if not layer_images:
        return base_image

    # Start with the base image as the current canvas
    current_image = base_image.convert("RGBA")

    # Compositing is done in reverse order (Far-to-Near)
    # This ensures that farther objects are drawn first, and nearer objects overwrite them.
    for index in composite_order:
        img, alpha = layer_images[index]
        
        # Ensure layer image has an alpha channel
        if img.mode != "RGBA":
            img = img.convert("RGBA")
            
        # Blend the current image with the new layer
        # alpha blending formula: C_out = C_fg * alpha + C_bg * (1 - alpha)
        
        # Convert PIL images to numpy arrays for efficient blending
        bg_np = np.array(current_image)
        fg_np = np.array(img)
        
        # Separate RGB and Alpha
        bg_rgb = bg_np[:, :, :3]
        bg_alpha = bg_np[:, :, 3] / 255.0 # Normalize alpha to 0-1
        fg_rgb = fg_np[:, :, :3]
        fg_alpha = fg_np[:, :, 3] / 255.0
        
        # Apply blending
        blended_rgb = (fg_rgb * fg_alpha) + (bg_rgb * (1 - fg_alpha))
        blended_alpha = fg_alpha + bg_alpha * (1 - fg_alpha)
        
        # Ensure values are clamped and converted back to 8-bit integers (0-255)
        blended_rgb = np.clip(blended_rgb, 0, 255).astype(np.uint8)
        blended_alpha = np.clip(blended_alpha, 0, 255).astype(np.uint8)
        
        final_layer_np = np.dstack((blended_rgb, blended_alpha))
        
        # Update the canvas
        current_image = Image.fromarray(final_layer_np, 'RGBA')
        
    return current_image

if __name__ == '__main__':
    # Basic unit test for image utilities
    print("Running image_utils unit tests...")
    
    # Create a dummy image for testing
    dummy_path = Path("test_input.jpg")
    try:
        img = Image.new('RGB', (800, 600), color = 'red')
        img.save(dummy_path)

        loaded = load_image(dummy_path)
        print(f"Test 1: Image loaded successfully. Size: {loaded.size}")
        
        saved_path = Path("test_output.png")
        save_image(loaded, saved_path)
        print(f"Test 2: Image saved successfully to {saved_path}")

        # Test resizing
        resized = resize_image(loaded, (400, 300))
        print(f"Test 3: Image resized to: {resized.size}")

        # Test compositing (simple test)
        img2 = Image.new('RGBA', (800, 600), (255, 0, 0, 128)) # Semi-transparent red
        
        # Layer 1: Red foreground
        layer1 = Image.new('RGBA', (800, 600), (255, 0, 0, 255))
        
        # Layer 2: Semi-transparent green
        layer2 = Image.new('RGBA', (800, 600), (0, 255, 0, 128))

        # Composite: Layer 1 (Near), Layer 2 (Far)
        final_composite = composite_images(
            base_image=img,
            layer_images=[(layer1, 1.0), (layer2, 0.5)],
            layer_alphas=[1.0, 0.5],
            composite_order=[0, 1] # Layer 0 (L1) then Layer 1 (L2)
        )
        print(f"Test 4: Compositing successful. Final image mode: {final_composite.mode}")

    except Exception as e:
        print(f"A test failed: {e}")
