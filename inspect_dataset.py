from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_DIR = Path("roboflow_dataset/raw")

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}

print("\n========== TILE DATASET INSPECTION ==========\n")

total_images = 0

for grade_dir in sorted(DATASET_DIR.iterdir()):

    if not grade_dir.is_dir():
        continue

    images = [
        p for p in grade_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]

    print(f"GRADE: {grade_dir.name}")
    print(f"Images: {len(images)}")

    # Extensions
    extensions = Counter(
        image.suffix.lower()
        for image in images
    )

    print("Extensions:")
    for ext, count in extensions.items():
        print(f"  {ext}: {count}")

    # Resolution
    resolutions = Counter()
    corrupted = []

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                resolutions[img.size] += 1
        except Exception:
            corrupted.append(image_path)

    print("Top resolutions:")

    for resolution, count in resolutions.most_common(10):
        print(f"  {resolution}: {count}")

    print(f"Unique resolutions: {len(resolutions)}")
    print(f"Corrupted images: {len(corrupted)}")

    if corrupted:
        print("Examples:")
        for path in corrupted[:5]:
            print(f"  {path}")

    print("-" * 50)

    total_images += len(images)

print(f"\nTOTAL IMAGES: {total_images}")
print("\n=============================================\n")