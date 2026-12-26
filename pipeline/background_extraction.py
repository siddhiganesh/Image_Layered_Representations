
from pathlib import Path
from PIL import Image
from typing import List, Dict, Tuple
import numpy as np

from utils.image_utils import save_image
from config import Config


class BackgroundExtractor:
    """
    Separates foreground objects from the background
    to create a transparent background layer.
    """

    def __init__(self):
        print("BackgroundExtractor initialized.")

    def extract(
        self,
        original_image: Image.Image,
        foreground_layers: List[Dict],
        output_dir: Path
    ) -> Tuple[Image.Image, Dict]:

        print("Starting background extraction...")

        original_image = original_image.convert("RGB")

        W, H = original_image.size

        combined_mask = np.zeros((H, W), dtype=bool)

        # Combine all foreground masks
        for layer in foreground_layers:

            mask_np = np.asarray(
                layer["mask"],
                dtype=bool
            )

            if mask_np.shape != (H, W):
                raise ValueError(
                    f"Mask dimensions {mask_np.shape} "
                    f"do not match image dimensions {(H, W)}. "
                    "Check the segmentation output."
                )

            combined_mask |= mask_np

        # Convert original image to NumPy
        original_np = np.asarray(original_image)

        # Background pixels remain opaque.
        # Foreground pixels become transparent.
        alpha_channel = (
            (~combined_mask).astype(np.uint8) * 255
        )

        background_np = np.dstack(
            (original_np, alpha_channel)
        )

        background_layer = Image.fromarray(
            background_np,
            mode="RGBA"
        )

        # Save background layer
        layers_dir = output_dir / "layers"
        layers_dir.mkdir(parents=True, exist_ok=True)

        background_path = (
            layers_dir / f"{Config.BACKGROUND_NAME}.png"
        )

        save_image(
            background_layer,
            background_path
        )

        metadata = {
            "background_mask_shape": combined_mask.shape,
            "total_foreground_layers": len(foreground_layers),
            "background_path": str(background_path)
        }

        print(
            f"Background extraction complete. "
            f"Size: {background_layer.size}"
        )

        return background_layer, metadata


if __name__ == "__main__":

    print("Running background extraction unit tests...")

    test_image = Image.new(
        "RGB",
        (640, 480),
        color="gray"
    )

    mask1 = np.zeros((480, 640), dtype=bool)
    mask1[100:200, 100:200] = True

    mask2 = np.zeros((480, 640), dtype=bool)
    mask2[300:400, 300:400] = True

    mock_layers = [
        {"mask": mask1},
        {"mask": mask2}
    ]

    extractor = BackgroundExtractor()

    bg_img, meta = extractor.extract(
        test_image,
        mock_layers,
        Path("test_output_bg")
    )

    assert bg_img.mode == "RGBA"
    assert bg_img.size == (640, 480)

    assert bg_img.getpixel((0, 0))[3] == 255
    assert bg_img.getpixel((150, 150))[3] == 0

    print("Background extraction test passed.")
