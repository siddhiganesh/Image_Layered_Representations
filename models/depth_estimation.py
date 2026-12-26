
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Optional
from PIL import Image
from ultralytics import YOLO

from config import Config
from utils.device import get_device


class DepthEstimationModel:
    """
    Loads YOLO26x-depth and generates a metric depth map.
    """

    def __init__(self, model_path: str = Config.DEPTH_MODEL_PATH):

        self.device = get_device()
        self.model_path = Path(model_path)

        self.model: Optional[YOLO] = None

        self._load_model()

    def _load_model(self) -> None:

        print(
            f"Loading YOLO26x-depth from: "
            f"{self.model_path} on {self.device}..."
        )

        try:

            self.model = YOLO(str(self.model_path))

            if self.model.task != "depth":
                raise RuntimeError(
                    f"Expected a depth model, "
                    f"but loaded task: {self.model.task}"
                )

            self.model.to(self.device)

            print("YOLO26x-depth loaded successfully.")

        except Exception as e:

            self.model = None

            print(f"YOLO26x-depth loading error: {e}")

            raise RuntimeError(
                "Depth Estimation Model initialization failed."
            ) from e

    def estimate_depth(
        self,
        image_path: Path,
        target_size: Optional[tuple] = None
    ) -> Optional[np.ndarray]:

        """
        Generates a metric depth map.

        target_size: (width, height) of the processed RGB image.

        Output:
            2D float32 depth map in metres.
        """

        if self.model is None:
            print("YOLO26x-depth is not loaded.")
            return None

        try:

            image = Image.open(image_path).convert("RGB")

            if target_size is not None:

                image = image.resize(
                    target_size,
                    Image.Resampling.LANCZOS
                )

            image_array = np.asarray(image)

            print("Running YOLO26x-depth inference...")

            results = self.model.predict(
                source=image_array,
                imgsz=768,
                verbose=False
            )

            if not results or results[0].depth is None:

                raise RuntimeError(
                    "YOLO26x-depth did not return a depth map."
                )

            depth_tensor = results[0].depth.data

            if not isinstance(depth_tensor, torch.Tensor):
                raise TypeError(
                    "YOLO26x-depth returned an unexpected output type."
                )

            depth_tensor = depth_tensor.to(
                device=self.device,
                dtype=torch.float32
            )

            # Ensure the depth map has shape (1, 1, H, W).
            if depth_tensor.ndim == 2:
                depth_tensor = depth_tensor.unsqueeze(0).unsqueeze(0)

            elif depth_tensor.ndim == 3:
                depth_tensor = depth_tensor.unsqueeze(1)

            if target_size is not None:

                output_width, output_height = target_size

                depth_tensor = F.interpolate(
                    depth_tensor,
                    size=(output_height, output_width),
                    mode="bilinear",
                    align_corners=False
                )

            depth_map = (
                depth_tensor.squeeze().cpu().numpy()
            ).astype(np.float32)

            if depth_map.ndim != 2:
                raise RuntimeError(
                    f"Unexpected depth map shape: {depth_map.shape}"
                )

            if not np.isfinite(depth_map).all():
                raise RuntimeError(
                    "Depth map contains invalid values."
                )

            print(
                "YOLO26x-depth inference completed."
            )
            print("Depth map shape:", depth_map.shape)
            print(
                f"Depth range: "
                f"{depth_map.min():.3f} m to "
                f"{depth_map.max():.3f} m"
            )

            return depth_map

        except Exception as e:

            print(f"Depth estimation failed: {e}")
            return None


if __name__ == "__main__":

    print("Testing YOLO26x-depth...")

    try:

        depth_model = DepthEstimationModel()

        test_image = Path(
            "uploads/nikolai-kolosov-l3XbWkzc-Ug-unsplash.jpg"
        )

        if test_image.exists():

            depth_map = depth_model.estimate_depth(
                test_image,
                target_size=(640, 480)
            )

            if depth_map is not None:

                print("Test successful.")
                print("Depth map shape:", depth_map.shape)
                print("Minimum depth:", np.min(depth_map), "metres")
                print("Maximum depth:", np.max(depth_map), "metres")

        else:

            print("Test image not found:", test_image)

    except Exception as e:

        print("Test failed:", e)
