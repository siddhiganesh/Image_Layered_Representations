
from PIL import Image
from models.scene_segmentation import SceneSegmentationModel
import numpy as np

# Load the input image
image = Image.open(
    "uploads/nikolai-kolosov-l3XbWkzc-Ug-unsplash.jpg"
).convert("RGB")

# Resize using the same project resolution
image.thumbnail((640, 640))

print("Input image size:", image.size)

# Load SegFormer
model = SceneSegmentationModel()

# Perform scene segmentation
result = model.perform_inference(image)

class_map = result["class_map"]
id2label = result["id2label"]

print("\nSegmentation completed.")
print("Class map shape:", class_map.shape)

# Display detected classes
unique_ids = np.unique(class_map)

print("\nDetected scene classes:")

for class_id in unique_ids:
    print(
        f"Class ID: {class_id}, "
        f"Name: {id2label[class_id]}"
    )
