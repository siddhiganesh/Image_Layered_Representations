
from pathlib import Path
from PIL import Image
from typing import Tuple, Optional
import numpy as np

from utils.image_utils import load_image, resize_image
from config import Config


class Preprocessor:
    """
    Handles image loading, resizing, and YOLO26x depth processing.
    """

    def __init__(self):

        print("Preprocessor initialized.")

        self.depth_model = None

    def preprocess_image(
        self, image_path: Path
    ) -> Tuple[Image.Image, Tuple[int, int]]:

        rgb_image = load_image(image_path)

        original_width, original_height = rgb_image.size

        process_size = Config.PROCESS_RESOLUTION

        scale = min(
            process_size / original_width,
            process_size / original_height
        )

        new_width = int(original_width * scale)
        new_height = int(original_height * scale)

        processed_image = resize_image(
            rgb_image,
            (new_width, new_height)
        )

        print(
            f"Image resized from {rgb_image.size} "
            f"to {processed_image.size}."
        )

        return processed_image, processed_image.size

    def process_depth_map(
        self,
        image_path: Path,
        target_size: Tuple[int, int]
    ) -> Optional[np.ndarray]:

        from models.depth_estimation import DepthEstimationModel

        # Load the depth model only once.
        if self.depth_model is None:

            self.depth_model = DepthEstimationModel()

        depth_map = self.depth_model.estimate_depth(
            image_path,
            target_size=target_size
        )

        if depth_map is None:
            raise RuntimeError(
                "YOLO26x-depth failed to generate a depth map."
            )

        expected_shape = (
            target_size[1],
            target_size[0]
        )

        if depth_map.shape != expected_shape:

            raise ValueError(
                f"Depth map shape {depth_map.shape} "
                f"does not match expected shape {expected_shape}."
            )

        return depth_map


if __name__ == "__main__":

    print("Running preprocessing unit tests...")

    test_path = Path("test_preproc.jpg")

    try:

        test_img = Image.new(
            "RGB",
            (1000, 800),
            color="green"
        )

        test_img.save(test_path)

        preprocessor = Preprocessor()

        processed_img, dims = preprocessor.preprocess_image(
            test_path
        )

        print(
            f"Preprocessing successful. "
            f"Dimensions: {dims}"
        )

        assert dims == (640, 512)

        print("Preprocessing tests passed.")

    except Exception as e:

        print(f"Preprocessing test failed: {e}")

    finally:

        if test_path.exists():
            test_path.unlink()
