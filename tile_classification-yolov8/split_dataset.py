import os
import random
import shutil

# =========================
# SETTINGS
# =========================

SOURCE_IMAGES = "train/images"
SOURCE_LABELS = "train/labels"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

# =========================
# CHECK RATIOS
# =========================

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6

random.seed(RANDOM_SEED)

# =========================
# CREATE DIRECTORIES
# =========================

for split in ["valid", "test"]:
    os.makedirs(f"{split}/images", exist_ok=True)
    os.makedirs(f"{split}/labels", exist_ok=True)

# =========================
# FIND IMAGES
# =========================

valid_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

images = [
    f
    for f in os.listdir(SOURCE_IMAGES)
    if os.path.splitext(f)[1].lower() in valid_extensions
]

random.shuffle(images)

print(f"Total images found: {len(images)}")

# =========================
# SPLIT
# =========================

total = len(images)

train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

train_images = images[:train_end]
val_images = images[train_end:val_end]
test_images = images[val_end:]

print(f"Train: {len(train_images)}")
print(f"Validation: {len(val_images)}")
print(f"Test: {len(test_images)}")

# =========================
# MOVE FILES
# =========================

def move_split(image_list, split_name):

    for image_name in image_list:

        # -------------------------
        # Image
        # -------------------------

        image_src = os.path.join(
            SOURCE_IMAGES,
            image_name
        )

        image_dst = os.path.join(
            split_name,
            "images",
            image_name
        )

        shutil.move(
            image_src,
            image_dst
        )

        # -------------------------
        # Label
        # -------------------------

        base_name = os.path.splitext(image_name)[0]

        label_name = base_name + ".txt"

        label_src = os.path.join(
            SOURCE_LABELS,
            label_name
        )

        label_dst = os.path.join(
            split_name,
            "labels",
            label_name
        )

        if os.path.exists(label_src):

            shutil.move(
                label_src,
                label_dst
            )

        else:

            print(
                f"WARNING: Missing label for {image_name}"
            )


# Move validation images
move_split(
    val_images,
    "valid"
)

# Move test images
move_split(
    test_images,
    "test"
)

print("\nDataset split completed!")