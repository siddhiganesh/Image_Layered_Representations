
import torch
import numpy as np
from PIL import Image

from transformers import (
    AutoImageProcessor,
    Mask2FormerForUniversalSegmentation
)

from utils.device import get_device


class SceneSegmentationModel:

    def __init__(self):

        print("Loading Mask2Former Swin-Large scene segmentation model...")

        self.device = get_device()

        self.model_name = (
            "facebook/mask2former-swin-large-ade-semantic"
        )

        # Use a moderate input resolution to control GPU memory.
        self.processor = AutoImageProcessor.from_pretrained(
            self.model_name,
            size={
                "shortest_edge": 512,
                "longest_edge": 768
            }
        )

        # Use half precision on CUDA to reduce GPU memory usage.
        if self.device.type == "cuda":
            self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16
            )
            self.dtype = torch.float16

        else:
            self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
                self.model_name
            )
            self.dtype = torch.float32

        self.model.to(self.device)
        self.model.eval()

        self.id2label = {
            int(key): value
            for key, value in self.model.config.id2label.items()
        }

        print("Mask2Former Swin-Large loaded successfully.")

    def perform_inference(self, image: Image.Image):

        image = image.convert("RGB")

        original_width, original_height = image.size

        print("Running Mask2Former scene segmentation...")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # Convert image tensor to the model's precision.
        inputs["pixel_values"] = inputs[
            "pixel_values"
        ].to(dtype=self.dtype)

        try:

            with torch.inference_mode():

                outputs = self.model(**inputs)

                predicted_map = (
                    self.processor.post_process_semantic_segmentation(
                        outputs,
                        target_sizes=[
                            (original_height, original_width)
                        ]
                    )[0]
                )

            class_map = (
                predicted_map.cpu().numpy().astype(np.int32)
            )

            print("Mask2Former inference completed.")
            print("Class map shape:", class_map.shape)

            return {
                "class_map": class_map,
                "id2label": self.id2label
            }

        except torch.cuda.OutOfMemoryError as e:

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            raise RuntimeError(
                "Mask2Former ran out of GPU memory. "
                "We may need to reduce its input resolution "
                "or use CPU inference."
            ) from e


if __name__ == "__main__":

    print("Testing Mask2Former scene segmentation...")

    image_path = (
        "uploads/nikolai-kolosov-l3XbWkzc-Ug-unsplash.jpg"
    )

    image = Image.open(image_path).convert("RGB")
    image.thumbnail((640, 640))

    model = SceneSegmentationModel()

    result = model.perform_inference(image)

    class_map = result["class_map"]
    id2label = result["id2label"]

    print("\nDetected scene classes:")

    unique_ids = np.unique(class_map)

    for class_id in unique_ids:

        print(
            f"Class ID: {class_id}, "
            f"Name: {id2label.get(int(class_id), 'Unknown')}"
        )

    print("\nMask2Former test completed.")
