
from typing import List, Dict, Any
import numpy as np


class SemanticGrouper:
    """
    Combines YOLO26 instance segmentation and
    Mask2Former semantic segmentation.

    YOLO has priority for detected object classes.
    Mask2Former supplies remaining scene categories.
    """

    def __init__(self):
        print("SemanticGrouper initialized.")

    def _create_layer(
        self,
        class_name: str,
        mask: np.ndarray,
        source: str,
        confidence=None,
        semantic_class_id=None
    ) -> Dict[str, Any]:

        y_coords, x_coords = np.where(mask)

        if len(x_coords) == 0:
            return None

        x_min = int(x_coords.min())
        y_min = int(y_coords.min())
        x_max = int(x_coords.max()) + 1
        y_max = int(y_coords.max()) + 1

        layer = {
            "instance_id": "",
            "class_name": class_name,
            "box": [x_min, y_min, x_max, y_max],
            "mask": mask,
            "confidence": confidence,
            "source": source
        }

        if semantic_class_id is not None:
            layer["semantic_class_id"] = semantic_class_id

        return layer

    def group_detections(
        self,
        inference_result: Dict,
        scene_result: Dict = None
    ) -> List[Dict[str, Any]]:

        grouped_by_class = {}

        raw_objects = (
            inference_result.get("objects", [])
            if inference_result else []
        )

        # --------------------------------------------------
        # 1. Process YOLO26 instance segmentation
        # --------------------------------------------------

        yolo_detected_classes = set()
        combined_yolo_mask = None

        for obj in raw_objects:

            class_name = (
                str(obj["class_name"])
                .lower()
                .replace(" ", "_")
            )

            mask = np.asarray(obj["mask"], dtype=bool)

            if mask.ndim != 2:
                raise ValueError(
                    "YOLO26 masks must be 2D arrays."
                )

            if combined_yolo_mask is None:

                combined_yolo_mask = np.zeros_like(
                    mask,
                    dtype=bool
                )

            if mask.shape != combined_yolo_mask.shape:

                raise ValueError(
                    "YOLO26 masks must have identical dimensions."
                )

            # Record the detected object class.
            yolo_detected_classes.add(class_name)

            # Combine YOLO masks for background/scene suppression.
            combined_yolo_mask |= mask

            if class_name not in grouped_by_class:
                grouped_by_class[class_name] = []

            layer = self._create_layer(
                class_name=class_name,
                mask=mask,
                source="yolo",
                confidence=obj.get("confidence")
            )

            if layer is not None:
                grouped_by_class[class_name].append(layer)

        print(
            "YOLO detected classes:",
            sorted(yolo_detected_classes)
        )

        # --------------------------------------------------
        # 2. Process Mask2Former semantic segmentation
        # --------------------------------------------------

        if scene_result is not None:

            class_map = np.asarray(
                scene_result["class_map"]
            )

            id2label = scene_result["id2label"]

            if class_map.ndim != 2:

                raise ValueError(
                    "Mask2Former class map must be 2D."
                )

            height, width = class_map.shape

            if combined_yolo_mask is None:

                combined_yolo_mask = np.zeros(
                    (height, width),
                    dtype=bool
                )

            if combined_yolo_mask.shape != class_map.shape:

                raise ValueError(
                    "YOLO26 masks and Mask2Former class map "
                    "must have identical dimensions."
                )

            unique_class_ids = np.unique(class_map)

            for class_id in unique_class_ids:

                class_name = (
                    str(
                        id2label.get(
                            int(class_id),
                            "unknown"
                        )
                    )
                    .lower()
                    .replace(" ", "_")
                )

                # ------------------------------------------
                # 2A. Suppress classes already detected by YOLO
                # ------------------------------------------

                if class_name in yolo_detected_classes:

                    print(
                        f"Skipping Mask2Former class "
                        f"'{class_name}': already detected by YOLO."
                    )

                    continue

                # ------------------------------------------
                # 2B. Keep remaining semantic scene regions
                # ------------------------------------------

                semantic_mask = (
                    class_map == class_id
                )

                # Remove pixels covered by YOLO objects.
                semantic_mask &= ~combined_yolo_mask

                if not np.any(semantic_mask):
                    continue

                layer = self._create_layer(
                    class_name=class_name,
                    mask=semantic_mask,
                    source="mask2former",
                    semantic_class_id=int(class_id)
                )

                if layer is None:
                    continue

                if class_name not in grouped_by_class:
                    grouped_by_class[class_name] = []

                grouped_by_class[class_name].append(layer)

        # --------------------------------------------------
        # 3. Create final ordered list of layers
        # --------------------------------------------------

        grouped_layers = []

        for class_name, instances in grouped_by_class.items():

            for instance_number, instance in enumerate(
                instances,
                start=1
            ):

                instance["instance_id"] = (
                    f"{class_name}_{instance_number}"
                )

                instance["final_layer_index"] = len(
                    grouped_layers
                )

                instance["detection_index"] = len(
                    grouped_layers
                )

                grouped_layers.append(instance)

        print(
            f"Semantic grouping complete. "
            f"Created {len(grouped_layers)} layers."
        )

        for layer in grouped_layers:

            print(
                layer["instance_id"],
                "| Source:", layer["source"]
            )

        return grouped_layers
