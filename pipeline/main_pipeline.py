
import json
import re
import math
import gc
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch

from config import get_output_dir

from models.segmentation import SegmentationModel
from models.scene_segmentation import SceneSegmentationModel

from pipeline.preprocessing import Preprocessor
from pipeline.semantic_grouping import SemanticGrouper
from pipeline.mask_refinement import MaskRefiner
from pipeline.depth_ordering import DepthOrderer
from pipeline.layer_generation import LayerGenerator
from pipeline.compositing import Compositor
from pipeline.evaluation import Evaluator

from utils import file_utils


def release_gpu_memory():
    """Releases unused GPU memory between model stages."""

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class MainPipeline:
    """
    Main orchestrator for the Layered Representations project.

    Models:
        YOLO26x-depth: Metric depth estimation.
        YOLO26x-seg: Instance segmentation.
        Mask2Former: Semantic scene segmentation.
    """

    def __init__(self, input_path: Path):

        self.input_path = Path(input_path)
        self.image_name = self.input_path.stem
        self.output_dir = get_output_dir(self.image_name)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("\n==================================================")
        print(
            f"Starting Layered Representation Pipeline: "
            f"{self.image_name}"
        )
        print("==================================================")

    def run(self):

        # --------------------------------------------------
        # STAGE 1: IMAGE PREPROCESSING
        # --------------------------------------------------

        print("\n--- Stage 1: Image Preprocessing ---")

        preprocessor = Preprocessor()

        try:

            rgb_image, dims = preprocessor.preprocess_image(
                self.input_path
            )

            width, height = rgb_image.size

            print(
                f"Processed image dimensions: "
                f"{width} x {height}"
            )

        except Exception as e:

            print(f"Pipeline stopped at preprocessing: {e}")
            return

        # --------------------------------------------------
        # STAGE 2: YOLO26x DEPTH ESTIMATION
        # --------------------------------------------------

        print("\n--- Stage 2: YOLO26x Depth Estimation ---")

        try:

            depth_map = preprocessor.process_depth_map(
                self.input_path,
                target_size=rgb_image.size
            )

            if depth_map is None:
                raise RuntimeError(
                    "YOLO26x-depth returned no depth map."
                )

            if depth_map.shape != (height, width):
                raise ValueError(
                    f"Depth map shape {depth_map.shape} "
                    f"does not match image dimensions "
                    f"{(height, width)}."
                )

            print("YOLO26x-depth estimation completed.")

            # Release the depth model before loading YOLO segmentation.
            preprocessor.depth_model = None
            release_gpu_memory()

        except Exception as e:

            print(
                f"Pipeline stopped at YOLO26x depth estimation: {e}"
            )
            return

        # --------------------------------------------------
        # STAGE 3: YOLO26x INSTANCE SEGMENTATION
        # --------------------------------------------------

        print("\n--- Stage 3: YOLO26x Instance Segmentation ---")

        try:

            seg_model = SegmentationModel()

            inference_result = seg_model.perform_inference(
                rgb_image
            )

            if inference_result is None:
                raise RuntimeError(
                    "YOLO26x-seg returned no inference result."
                )

            print("YOLO26x instance segmentation completed.")

            # Release the segmentation model before loading Mask2Former.
            del seg_model
            release_gpu_memory()

        except Exception as e:

            print(
                f"Pipeline stopped at YOLO26x segmentation: {e}"
            )
            return

        # --------------------------------------------------
        # STAGE 4: MASK2FORMER SCENE SEGMENTATION
        # --------------------------------------------------

        print("\n--- Stage 4: Mask2Former Scene Segmentation ---")

        try:

            scene_model = SceneSegmentationModel()

            scene_result = scene_model.perform_inference(
                rgb_image
            )

            if scene_result is None:
                raise RuntimeError(
                    "Mask2Former returned no scene segmentation."
                )

            print("Mask2Former scene segmentation completed.")

            del scene_model
            release_gpu_memory()

        except Exception as e:

            print(
                f"Pipeline stopped at Mask2Former segmentation: {e}"
            )
            return

        # --------------------------------------------------
        # STAGE 5: SEMANTIC GROUPING
        # --------------------------------------------------

        print("\n--- Stage 5: Semantic Grouping ---")

        try:

            grouper = SemanticGrouper()

            foreground_layers = grouper.group_detections(
                inference_result,
                scene_result
            )

            print(
                f"Total foreground layers created: "
                f"{len(foreground_layers)}"
            )

            for layer in foreground_layers:

                print(
                    f"  {layer['instance_id']} "
                    f"| Source: {layer['source']}"
                )

        except Exception as e:

            print(f"Pipeline stopped at semantic grouping: {e}")
            return

        # --------------------------------------------------
        # STAGE 6: MASK BOUNDARY REFINEMENT
        # --------------------------------------------------

        print("\n--- Stage 6: Mask Boundary Refinement ---")

        try:

            refiner = MaskRefiner(
                iterations=3,
                margin=12
            )

            foreground_layers = refiner.refine_layers(
                rgb_image,
                foreground_layers
            )

            print("Mask boundary refinement completed.")

        except Exception as e:

            print(f"Pipeline stopped at mask refinement: {e}")
            return
        # --------------------------------------------------
        # STAGE 7: DEPTH ORDERING
        # --------------------------------------------------

        print("\n--- Stage 7: Depth Ordering ---")

        try:

            orderer = DepthOrderer()

            ordered_layers = orderer.order_layers(
                rgb_image,
                depth_map,
                foreground_layers
            )

            print("Depth ordering completed.")

            for index, layer in enumerate(ordered_layers):

                print(
                    f"  Rank {index + 1}: "
                    f"{layer['instance_id']} "
                    f"| Depth: {layer['depth_value']}"
                )

        except Exception as e:

            print(f"Pipeline stopped at depth ordering: {e}")
            return

        # --------------------------------------------------
        # STAGE 8: RGBA LAYER GENERATION
        # --------------------------------------------------

        print("\n--- Stage 8: RGBA Layer Generation ---")

        try:

            layer_generator = LayerGenerator()

            generated_layers = []

            for index, layer_data in enumerate(ordered_layers):

                layer_img = layer_generator.generate_layer(
                    rgb_image,
                    layer_data["mask"]
                )

                safe_name = re.sub(
                    r"[^a-zA-Z0-9_-]",
                    "_",
                    str(layer_data["instance_id"])
                )

                filename = f"{index + 1:02d}_{safe_name}.png"

                layer_generator.save_layer(
                    layer_img,
                    self.output_dir,
                    filename
                )

                generated_layers.append({
                    "data": layer_data,
                    "image": layer_img,
                    "filename": filename
                })

                print(f"Saved layer: {filename}")

            print(
                f"Generated {len(generated_layers)} RGBA layers."
            )

        except Exception as e:

            print(f"Pipeline stopped at layer generation: {e}")
            return

        # --------------------------------------------------
        # STAGE 9: FINAL IMAGE COMPOSITING
        # --------------------------------------------------

        print("\n--- Stage 9: Image Compositing ---")

        try:

            compositor = Compositor()

            final_image = compositor.composite_final_image(
                base_image=rgb_image,
                foreground_layers=generated_layers,
                depth_order=ordered_layers,
                output_path=self.output_dir / "reconstructed.png"
            )

            print("Image reconstruction completed.")

        except Exception as e:

            print(f"Pipeline stopped at compositing: {e}")
            return

        # --------------------------------------------------
        # STAGE 10: EVALUATION
        # --------------------------------------------------

        print("\n--- Stage 10: Reconstruction Evaluation ---")

        try:

            evaluator = Evaluator()

            metrics = evaluator.calculate_metrics(
                rgb_image,
                final_image
            )

        except Exception as e:

            print(f"Pipeline stopped at evaluation: {e}")
            return

        # --------------------------------------------------
        # STAGE 11: MANIFEST AND METADATA
        # --------------------------------------------------

        print("\n--- Stage 11: Manifest Generation ---")

        try:

            manifest = self._create_manifest(
                ordered_layers,
                generated_layers,
                metrics,
                rgb_image.size
            )

            manifest_path = self.output_dir / "manifest.json"

            with open(manifest_path, "w", encoding="utf-8") as f:

                json.dump(
                    manifest,
                    f,
                    indent=4,
                    default=json_serializable,
                    allow_nan=False
                )

            metadata_dir = self.output_dir / "metadata"
            metadata_dir.mkdir(parents=True, exist_ok=True)

            metadata_path = (
                metadata_dir / "processing_info.json"
            )

            with open(metadata_path, "w", encoding="utf-8") as f:

                json.dump(
                    {"processing_info": manifest},
                    f,
                    indent=4,
                    default=json_serializable,
                    allow_nan=False
                )

            print("Manifest and metadata saved.")

        except Exception as e:

            print(f"Pipeline stopped at manifest generation: {e}")
            return

        # --------------------------------------------------
        # STAGE 12: ZIP GENERATION
        # --------------------------------------------------

        print("\n--- Stage 12: Creating ZIP Archive ---")

        zip_path = self.output_dir / (
            f"{self.image_name}_results.zip"
        )

        try:

            file_utils.zip_directory(
                self.output_dir,
                zip_path
            )

        except Exception as e:

            print(f"ZIP generation failed: {e}")
            return

        # --------------------------------------------------
        # FINAL SUMMARY
        # --------------------------------------------------

        print("\n==================================================")
        print("PIPELINE FINISHED SUCCESSFULLY")
        print("==================================================")

        print(
            f"Reconstructed image: "
            f"{self.output_dir / 'reconstructed.png'}"
        )

        print(f"Manifest: {manifest_path}")
        print(f"ZIP archive: {zip_path}")

        print(
            f"MAE: {metrics['MAE']:.4f} | "
            f"MSE: {metrics['MSE']:.4f}"
        )

        print(
            f"Foreground layers: {len(generated_layers)}"
        )

        print("==================================================\n")

    # ------------------------------------------------------
    # MANIFEST GENERATION
    # ------------------------------------------------------

    def _create_manifest(
        self,
        ordered_layers: List[Dict],
        generated_layers: List[Dict],
        metrics: Dict[str, float],
        image_size: tuple
    ) -> Dict[str, Any]:

        width, height = image_size

        manifest_data = {

            "image_dimensions": {
                "width": width,
                "height": height
            },

            "models": {
                "instance_segmentation": "YOLO26x-seg",
                "depth_estimation": "YOLO26x-depth",
                "scene_segmentation": "Mask2Former Swin-Large"
            },

            "processing_metrics": metrics,

            "depth_order": "near_to_far",

            "depth_unit": "metres",

            "layers": []
        }

        for index, layer in enumerate(ordered_layers):

            depth_value = layer.get("depth_value")

            if depth_value is not None:

                depth_value = float(depth_value)

                if not math.isfinite(depth_value):
                    depth_value = None

            manifest_data["layers"].append({

                "Layer_filename": generated_layers[index]["filename"],

                "Object_class": layer["class_name"],

                "Instance_ID": layer["instance_id"],

                "Source": layer.get("source"),

                "Confidence_score": layer.get("confidence"),

                "Estimated_depth": depth_value,

                "Depth_rank": index + 1,

                "Layer_type": "Foreground",

                "Processing_order": layer.get(
                    "final_layer_index",
                    index
                )
            })

        return manifest_data


# ----------------------------------------------------------
# JSON SERIALIZATION
# ----------------------------------------------------------

def json_serializable(obj):

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):

        value = float(obj)

        if not math.isfinite(value):
            return None

        return value

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, Path):
        return str(obj)

    raise TypeError(
        f"Object of type {type(obj).__name__} "
        f"is not JSON serializable"
    )


# ----------------------------------------------------------
# DIRECT EXECUTION TEST
# ----------------------------------------------------------

if __name__ == "__main__":

    print("Running main pipeline...")

    test_path = Path("test_input.jpg")

    if test_path.exists():

        pipeline = MainPipeline(test_path)
        pipeline.run()

    else:

        print(
            "Test skipped: test_input.jpg was not found. "
            "Run the pipeline through the Streamlit application."
        )
