from PIL import Image
import numpy as np
from pathlib import Path

folder = Path(
    "outputs/nikolai-kolosov-l3XbWkzc-Ug-unsplash/layers"
)

files = [
    "01_person_4.png",
    "03_person_1.png",
    "04_person_2.png",
    "11_person_3.png"
]

for filename in files:

    image = Image.open(folder / filename).convert("RGBA")
    image_array = np.array(image)

    alpha = image_array[:, :, 3]

    mask = alpha > 0

    y, x = np.where(mask)

    if len(x) == 0:
        print(filename, ": Empty mask")
        continue

    print("\n", filename)
    print("Pixel area:", len(x))
    print(
        "Bounding box:",
        (x.min(), y.min(), x.max() + 1, y.max() + 1)
    )
    print(
        "Width:", x.max() - x.min() + 1,
        "Height:", y.max() - y.min() + 1
    )