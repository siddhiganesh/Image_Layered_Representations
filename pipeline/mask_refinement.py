
from typing import List, Dict
import numpy as np
import cv2


class MaskRefiner:
    """
    Refines existing segmentation masks using GrabCut.

    The original mask initializes GrabCut.
    Refinement is restricted to a small region around
    the existing mask boundary.
    """

    def __init__(
        self,
        iterations: int = 3,
        margin: int = 12
    ):

        self.iterations = iterations
        self.margin = margin

        print("MaskRefiner initialized.")

    def refine_mask(
        self,
        image: np.ndarray,
        original_mask: np.ndarray
    ) -> np.ndarray:

        mask = np.asarray(
            original_mask,
            dtype=bool
        )

        if mask.ndim != 2:
            raise ValueError("Mask must be a 2D array.")

        if image.shape[:2] != mask.shape:
            raise ValueError(
                "Image and mask dimensions must match."
            )

        if not np.any(mask):
            return mask

        # Small masks are not suitable for GrabCut refinement.
        if np.count_nonzero(mask) < 20:
            return mask

        height, width = mask.shape

        y_coords, x_coords = np.where(mask)

        x_min = max(
            0,
            int(x_coords.min()) - self.margin
        )

        y_min = max(
            0,
            int(y_coords.min()) - self.margin
        )

        x_max = min(
            width,
            int(x_coords.max()) + self.margin + 1
        )

        y_max = min(
            height,
            int(y_coords.max()) + self.margin + 1
        )

        image_crop = image[
            y_min:y_max,
            x_min:x_max
        ].copy()

        mask_crop = mask[
            y_min:y_max,
            x_min:x_max
        ].astype(np.uint8)

        # Create a narrow boundary region.
        kernel = np.ones(
            (5, 5),
            dtype=np.uint8
        )

        dilated = cv2.dilate(
            mask_crop,
            kernel,
            iterations=2
        )

        eroded = cv2.erode(
            mask_crop,
            kernel,
            iterations=1
        )

        # GrabCut labels:
        # 0 = definite background
        # 1 = definite foreground
        # 2 = probable background
        # 3 = probable foreground

        grabcut_mask = np.full(
            mask_crop.shape,
            cv2.GC_BGD,
            dtype=np.uint8
        )

        # Existing mask is probable foreground.
        grabcut_mask[mask_crop == 1] = cv2.GC_PR_FGD

        # Eroded interior is definite foreground.
        grabcut_mask[eroded == 1] = cv2.GC_FGD

        # Region just outside the mask is probable background.
        outside_region = (
            (dilated == 1) &
            (mask_crop == 0)
        )

        grabcut_mask[outside_region] = cv2.GC_PR_BGD

        # Convert RGB image to BGR for OpenCV.
        image_crop = cv2.cvtColor(
            image_crop,
            cv2.COLOR_RGB2BGR
        )

        background_model = np.zeros(
            (1, 65),
            dtype=np.float64
        )

        foreground_model = np.zeros(
            (1, 65),
            dtype=np.float64
        )

        try:

            cv2.grabCut(
                image_crop,
                grabcut_mask,
                None,
                background_model,
                foreground_model,
                self.iterations,
                cv2.GC_INIT_WITH_MASK
            )

            refined_crop = np.logical_or(
                grabcut_mask == cv2.GC_FGD,
                grabcut_mask == cv2.GC_PR_FGD
            )

            # Never allow refinement outside the local region.
            refined_crop &= (dilated == 1)

            refined_mask = mask.copy()

            refined_mask[
                y_min:y_max,
                x_min:x_max
            ] = refined_crop

            return refined_mask

        except cv2.error as error:

            print(
                f"GrabCut failed for a mask. "
                f"Keeping original mask. Error: {error}"
            )

            return mask

    def refine_layers(
        self,
        image,
        layers: List[Dict]
    ) -> List[Dict]:

        image_array = np.asarray(
            image.convert("RGB")
        )

        print(
            f"Refining boundaries of {len(layers)} masks..."
        )

        for layer in layers:

            original_mask = layer["mask"]

            refined_mask = self.refine_mask(
                image_array,
                original_mask
            )

            layer["mask"] = refined_mask

            # Update bounding box after refinement.
            y_coords, x_coords = np.where(refined_mask)

            if len(x_coords) > 0:

                layer["box"] = [
                    int(x_coords.min()),
                    int(y_coords.min()),
                    int(x_coords.max()) + 1,
                    int(y_coords.max()) + 1
                ]

        print("Mask boundary refinement completed.")

        return layers
