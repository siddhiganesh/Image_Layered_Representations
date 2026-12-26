import pathlib


class Config:
    """Global configuration settings for the application."""

    # YOLO26 instance segmentation
    YOLO_MODEL_PATH: str = "models_weights/yolo26x-seg.pt"

    # YOLO26 monocular depth estimation
    DEPTH_MODEL_PATH: str = "models_weights/yolo26x-depth.pt"

    # Mask2Former scene segmentation
    MASK2FORMER_MODEL_NAME: str = (
        "facebook/mask2former-swin-large-ade-semantic"
    )

    # Processing Parameters
    PROCESS_RESOLUTION: int = 640
    CONFIDENCE_THRESHOLD: float = 0.5
    IOU_THRESHOLD: float = 0.4

    # Output Directory
    OUTPUT_DIR_NAME: str = "outputs"

    # Image Processing
    MAX_IMAGE_SIZE: int = 1280

    # Layer Naming
    BACKGROUND_NAME: str = "background"

    # File Types
    SUPPORTED_EXTENSIONS: tuple = (
        ".jpg", ".jpeg", ".png", ".webp"
    )


def get_base_path() -> pathlib.Path:
    """Returns the absolute path to the project root directory."""
    return pathlib.Path(__file__).resolve().parent


def get_output_dir(image_name: str) -> pathlib.Path:
    """Constructs the specific output directory path."""
    base_path = get_base_path()
    output_root = base_path / Config.OUTPUT_DIR_NAME
    image_path = output_root / image_name
    image_path.mkdir(parents=True, exist_ok=True)
    return image_path


if __name__ == "__main__":
    print("Configuration loaded successfully.")
    print(f"Config Path: {get_base_path()}")
    print(f"YOLO Segmentation: {Config.YOLO_MODEL_PATH}")
    print(f"YOLO Depth: {Config.DEPTH_MODEL_PATH}")
    print(f"Mask2Former: {Config.MASK2FORMER_MODEL_NAME}")