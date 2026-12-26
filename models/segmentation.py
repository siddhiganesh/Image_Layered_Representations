
import torch
from ultralytics import YOLO
from typing import Dict, Optional
import numpy as np
from PIL import Image

from config import Config
from utils.device import get_device


class SegmentationModel:
    """
    Handles yolo26x instance segmentation.
    """

    def __init__(self, model_path: str = Config.YOLO_MODEL_PATH):

        self.device = get_device()
        self.model_path = model_path
        self.model: Optional[YOLO] = None

        self._load_model()

    def _load_model(self) -> None:

        print(
            f"Loading yolo26x-seg from: "
            f"{self.model_path} on {self.device}..."
        )

        try:
            self.model = YOLO(self.model_path).to(self.device)
            print("yolo26x-seg loaded successfully.")

        except Exception as e:

            print(f"YOLO loading error: {e}")
            self.model = None

            raise RuntimeError(
                "Segmentation Model initialization failed."
            ) from e

    def perform_inference(
        self,
        image: Image.Image
    ) -> Optional[Dict]:

        """
        Performs inference on a preprocessed RGB image.

        All returned masks have the same dimensions as the input image.
        """

        if self.model is None:
            print("Segmentation model is not loaded.")
            return None

        try:

            image = image.convert("RGB")

            input_width, input_height = image.size

            results = self.model(
                np.asarray(image),
                conf=Config.CONFIDENCE_THRESHOLD,
                verbose=False
            )

            if not results or results[0].masks is None:
                print("No foreground objects detected.")
                return {"objects": []}

            result = results[0]

            boxes = result.boxes.xyxy.cpu().numpy()
            masks = result.masks.data.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            names = result.names

            results_data = []

            for i in range(len(masks)):

                mask_image = Image.fromarray(
                    (masks[i] * 255).astype(np.uint8)
                )

                mask_image = mask_image.resize(
                    (input_width, input_height),
                    Image.Resampling.NEAREST
                )

                mask_np = (
                    np.asarray(mask_image) > 127
                )

                class_id = int(classes[i])

                results_data.append({
                    "box": boxes[i].tolist(),
                    "mask": mask_np,
                    "class_name": names[class_id],
                    "confidence": float(confidences[i])
                })

            print(
                f"YOLO inference complete. "
                f"Detected {len(results_data)} objects."
            )

            if results_data:
                print(
                    "YOLO mask dimensions:",
                    results_data[0]["mask"].shape
                )

            return {"objects": results_data}

        except Exception as e:

            print(f"YOLO inference failed: {e}")
            return None
