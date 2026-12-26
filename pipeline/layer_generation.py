
from PIL import Image
import numpy as np
from typing import Dict, Any
from pathlib import Path

from config import Config


class LayerGenerator:
    """
    Generates and saves individual transparent RGBA layers.
    """

    def __init__(self):
        print("LayerGenerator initialized.")

    def generate_layer(
        self,
        original_image: Image.Image,
        mask: np.ndarray
    ) -> Image.Image:

        original_image = original_image.convert("RGB")

        W, H = original_image.size

        rgb_np = np.asarray(original_image)

        mask = np.asarray(mask, dtype=bool)

        if mask.shape != (H, W):
            raise ValueError(
                f"Mask dimensions {mask.shape} do not match "
                f"image dimensions {(H, W)}."
            )

        alpha_channel = mask.astype(np.uint8) * 255

        layer_np = np.dstack(
            (rgb_np, alpha_channel)
        )

        layer_img = Image.fromarray(
            layer_np,
            mode="RGBA"
        )

        print(
            f"Generated RGBA layer: {layer_img.size}, "
            f"Alpha range: {alpha_channel.min()}-"
            f"{alpha_channel.max()}"
        )

        return layer_img

    def save_layer(
        self,
        layer_image: Image.Image,
        output_dir: Path,
        filename: str
    ) -> Path:

        layers_dir = output_dir / "layers"
        layers_dir.mkdir(parents=True, exist_ok=True)

        output_path = layers_dir / filename

        layer_image.save(output_path)

        print(f"Saved layer: {output_path}")

        return output_path


if __name__ == "__main__":

    print("Running LayerGenerator unit tests...")

    img = Image.new(
        "RGB",
        (640, 480),
        color="blue"
    )

    mask = np.zeros((480, 640), dtype=bool)
    mask[100:200, 100:200] = True

    generator = LayerGenerator()

    generated_layer = generator.generate_layer(
        img,
        mask
    )

    assert generated_layer.mode == "RGBA"
    assert generated_layer.size == (640, 480)

    assert generated_layer.getpixel((150, 150))[3] == 255
    assert generated_layer.getpixel((5, 5))[3] == 0

    print("LayerGenerator tests passed.")
