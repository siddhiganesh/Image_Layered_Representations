
from typing import List, Dict, Any
import numpy as np
from PIL import Image


class DepthOrderer:
    """
    Calculates object depth using YOLO26x-depth
    and sorts layers from near to far.
    """

    def __init__(self):
        print("DepthOrderer initialized.")

    def order_layers(
        self,
        original_image: Image.Image,
        depth_map: np.ndarray,
        foreground_layers: List[Dict]
    ) -> List[Dict[str, Any]]:

        print("Starting depth ordering...")

        depth_map = np.asarray(depth_map, dtype=np.float32)

        if depth_map.ndim != 2:
            raise ValueError(
                f"Depth map must be 2D. Received shape: {depth_map.shape}"
            )

        W, H = original_image.size

        if depth_map.shape != (H, W):
            raise ValueError(
                f"Depth map shape {depth_map.shape} "
                f"does not match image dimensions {(H, W)}."
            )

        ordered_layers = []

        for layer in foreground_layers:

            mask_np = np.asarray(layer["mask"], dtype=bool)

            if mask_np.shape != (H, W):
                raise ValueError(
                    f"Mask shape {mask_np.shape} "
                    f"does not match image dimensions {(H, W)}."
                )

            # Select valid metric depth values inside the object mask.
            valid_mask = (
                mask_np
                & np.isfinite(depth_map)
                & (depth_map > 0)
            )

            depth_values = depth_map[valid_mask]

            if depth_values.size == 0:

                avg_depth = float("inf")

            else:

                # Median is robust against noisy depth predictions.
                avg_depth = float(np.median(depth_values))

            layer["estimated_depth"] = avg_depth
            layer["depth_value"] = avg_depth

            ordered_layers.append(layer)

        # YOLO26x-depth metric depth:
        # Smaller value = nearer.
        # Larger value = farther.
        # Therefore, sort in ascending order.
        ordered_layers.sort(
            key=lambda x: x["depth_value"]
        )

        # Record the final near-to-far position.
        for index, layer in enumerate(ordered_layers):
            layer["final_layer_index"] = index

        print(
            f"Depth ordering complete. "
            f"Sorted {len(ordered_layers)} layers (Near-to-Far)."
        )

        return ordered_layers


if __name__ == "__main__":

    print("Running depth ordering unit tests...")

    img = Image.new("RGB", (640, 480), color="white")

    # Simulated metric depth map.
    # Upper half: 2 metres (near).
    # Lower half: 10 metres (far).
    test_depth_map = np.zeros((480, 640), dtype=np.float32)

    test_depth_map[:240, :] = 2.0
    test_depth_map[240:, :] = 10.0

    # Far object: 10 metres.
    far_mask = np.zeros((480, 640), dtype=bool)
    far_mask[300:400, 100:200] = True

    # Near object: 2 metres.
    near_mask = np.zeros((480, 640), dtype=bool)
    near_mask[50:150, 100:200] = True

    mock_layers = [
        {
            "mask": far_mask,
            "class_name": "far_object",
            "confidence": 0.9
        },
        {
            "mask": near_mask,
            "class_name": "near_object",
            "confidence": 0.95
        }
    ]

    orderer = DepthOrderer()

    ordered = orderer.order_layers(
        img,
        test_depth_map,
        mock_layers
    )

    assert ordered[0]["class_name"] == "near_object"
    assert ordered[1]["class_name"] == "far_object"

    assert ordered[0]["final_layer_index"] == 0
    assert ordered[1]["final_layer_index"] == 1

    print("\nSorted layers:")

    for layer in ordered:
        print(
            f"{layer['class_name']}: "
            f"depth={layer['depth_value']:.2f} metres"
        )

    print("\nAll depth ordering tests passed.")
