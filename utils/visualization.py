import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from typing import Tuple, Optional
from pathlib import Path

from .image_utils import load_image
from config import Config


def plot_depth_map(
    depth_map_data: np.ndarray, original_image: Image.Image, path: str
) -> None:
    """
    Visualizes the depth map and overlays it onto the original image.

    Args:
        depth_map_data: The calculated depth map array (normalized or absolute).
        original_image: The original RGB image.
        path: The path where the visualization image should be saved.
    """
    try:
        # Resize depth map to match image dimensions for overlay
        depth_map_resized = Image.fromarray(
            (depth_map_data * 255).astype(np.uint8)
        ).resize(original_image.size)

        # Simple visualization: overlay depth map as a heatmap
        # We'll use a heatmap for visualization
        depth_overlay = np.apply_links(depth_map_resized.convert("L"), "gray")

        # Combine RGB and Depth Map (e.g., using a color mapping)
        # Simple visualization: Show the depth map directly

        fig, ax = plt.subplots(1, 2, figsize=(12, 6))

        ax[0].imshow(original_image)
        ax[0].set_title("Original Image")
        ax[0].axis("off")

        ax[1].imshow(depth_overlay, cmap="viridis")  # Use a colormap
        ax[1].set_title(f"Depth Map ({path})")
        ax[1].axis("off")

        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"📊 Visualization saved: {path}")

    except Exception as e:
        print(f"❌ Error during depth map visualization: {e}")


def plot_overlay(
    original_image: Image.Image,
    mask_image: Image.Image,
    layer_index: int,
    title: str,
    path: Path,
) -> None:
    """
    Plots a segmentation mask overlayed on the original image.

    Args:
        original_image: The base image.
        mask_image: The segmentation mask (white foreground, black background).
        layer_index: Index of the layer for labeling.
        title: Title for the plot.
        path: Path where the visualization image should be saved.
    """
    try:
        # Ensure mask is in RGB format for overlay visualization
        mask_rgb = mask_image.convert("RGB")

        # Simple overlay: blend the mask onto the original image
        # (Simplification: we just show the mask and the original side by side for clarity)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        axes[0].imshow(original_image)
        axes[0].set_title("Original RGB")
        axes[0].axis("off")

        axes[1].imshow(mask_rgb)
        axes[1].set_title(f"Layer {layer_index} Mask ({title})")
        axes[1].axis("off")

        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"📊 Overlay visualization saved: {path}")

    except Exception as e:
        print(f"❌ Error during mask overlay visualization: {e}")


if __name__ == "__main__":
    # Basic unit test for visualization utilities
    print("Running visualization unit tests...")

    # Setup dummy image and mask
    test_path = Path("test_visual.jpg")
    dummy_img = Image.new("RGB", (640, 480), color="blue")
    dummy_img.save(test_path)

    mask_img = Image.new("L", (640, 480), 0)  # Black mask
    # Draw a white box in the center
    mask_img.putpixel((200, 100), 255)
    mask_img.putpixel((300, 250), 255)
    mask_img.save("test_mask.png")

    # Test plot overlay
    plot_overlay(dummy_img, mask_img, 1, "Test Layer", Path("test_overlay.png"))

    print("Visualization unit tests finished.")
