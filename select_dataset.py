import os
import shutil
import random

# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = "roboflow_dataset/raw"

# Separate folder so your existing dataset/ is untouched
OUTPUT_DIR = "dataset_multiclass"

CATEGORIES = ["3A", "3B", "4", "5"]

# 64% train, 16% validation, 20% test
TRAIN_RATIO = 0.64
VAL_RATIO = 0.16
TEST_RATIO = 0.20

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

random.seed(RANDOM_SEED)


# ============================================================
# GET IMAGES
# ============================================================

def get_images(folder):

    images = []

    if not os.path.exists(folder):
        return images

    for filename in os.listdir(folder):

        filepath = os.path.join(folder, filename)

        if os.path.isfile(filepath):

            extension = os.path.splitext(filename)[1].lower()

            if extension in IMAGE_EXTENSIONS:
                images.append(filename)

    return images


# ============================================================
# SPLIT ONE CATEGORY
# ============================================================

def split_category(category):

    source_folder = os.path.join(
        SOURCE_DIR,
        category
    )

    images = get_images(source_folder)

    if len(images) == 0:

        print(f"\nWARNING: No images found for {category}")
        return

    # Shuffle consistently
    random.shuffle(images)

    total = len(images)

    # Calculate split sizes
    test_count = round(total * TEST_RATIO)
    val_count = round(total * VAL_RATIO)

    train_count = total - test_count - val_count

    # Split
    train_images = images[:train_count]

    val_images = images[
        train_count:
        train_count + val_count
    ]

    test_images = images[
        train_count + val_count:
    ]

    # Create directories
    train_folder = os.path.join(
        OUTPUT_DIR,
        "train",
        category
    )

    val_folder = os.path.join(
        OUTPUT_DIR,
        "val",
        category
    )

    test_folder = os.path.join(
        OUTPUT_DIR,
        "test",
        category
    )

    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    # Copy images
    for filename in train_images:

        shutil.copy2(
            os.path.join(source_folder, filename),
            os.path.join(train_folder, filename)
        )

    for filename in val_images:

        shutil.copy2(
            os.path.join(source_folder, filename),
            os.path.join(val_folder, filename)
        )

    for filename in test_images:

        shutil.copy2(
            os.path.join(source_folder, filename),
            os.path.join(test_folder, filename)
        )

    # Print information
    print(f"\nCategory: {category}")
    print(f"Total      : {total}")
    print(f"Train 64%  : {len(train_images)}")
    print(f"Val 16%    : {len(val_images)}")
    print(f"Test 20%   : {len(test_images)}")


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("TILE DATASET SPLITTING")
print("=" * 60)

print(f"\nSource: {SOURCE_DIR}")
print(f"Output: {OUTPUT_DIR}")

for category in CATEGORIES:

    split_category(category)


print("\n" + "=" * 60)
print("SPLITTING COMPLETE")
print("=" * 60)

print("\nFinal structure:")

print("""
dataset_multiclass/
│
├── train/
│   ├── 3A/
│   ├── 3B/
│   ├── 4/
│   └── 5/
│
├── val/
│   ├── 3A/
│   ├── 3B/
│   ├── 4/
│   └── 5/
│
└── test/
    ├── 3A/
    ├── 3B/
    ├── 4/
    └── 5/
""")