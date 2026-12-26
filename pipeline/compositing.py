
from PIL import Image
from typing import List, Dict
from pathlib import Path


class Compositor:
    """
    Combines foreground RGBA layers over the original image.
    """

    def __init__(self):
        print("Compositor initialized.")

    def composite_final_image(
        self,
        base_image: Image.Image,
        foreground_layers: List[Dict],
        depth_order: List[Dict],
        output_path: Path,
    ) -> Image.Image:

        print("Starting final image compositing...")

        # Use the original image as the base.
        final_image = base_image.convert("RGBA")

        W, H = final_image.size

        if len(foreground_layers) != len(depth_order):
            raise ValueError(
                "Generated foreground layer count does not "
                "match depth ordering count."
            )

        # Layers are stored Near-to-Far.
        # Composite Far-to-Near.
        for generated_layer in reversed(foreground_layers):

            layer_img = generated_layer["image"].convert("RGBA")

            if layer_img.size != (W, H):
                raise ValueError(
                    f"Foreground layer dimensions {layer_img.size} "
                    f"do not match image dimensions {(W, H)}."
                )

            final_image = Image.alpha_composite(
                final_image,
                layer_img
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        final_image.save(output_path)

        print(
            f"Final reconstructed image saved to: {output_path}"
        )

        return final_image


if __name__ == "__main__":

    print("Running compositor unit tests...")

    img = Image.new(
        "RGB",
        (640, 480),
        color="blue"
    )

    fg_img = Image.new(
        "RGBA",
        (640, 480),
        (0, 0, 0, 0)
    )

    fg_pixels = fg_img.load()

    for y in range(100, 200):
        for x in range(100, 200):
            fg_pixels[x, y] = (255, 0, 0, 255)

    mock_layer = {
        "mask": None,
        "class_name": "test_object",
        "instance_id": "test_object_1",
        "depth_value": 0.5
    }

    generated_layers = [
        {
            "data": mock_layer,
            "image": fg_img
        }
    ]

    compositor = Compositor()

    final_img = compositor.composite_final_image(
        base_image=img,
        foreground_layers=generated_layers,
        depth_order=[mock_layer],
        output_path=Path("test_final_output.png")
    )

    assert final_img.size == (640, 480)
    assert final_img.mode == "RGBA"

    assert final_img.getpixel((150, 150)) == (
        255, 0, 0, 255
    )

    assert final_img.getpixel((5, 5)) == (
        0, 0, 255, 255
    )

    print("Compositor tests passed.")
