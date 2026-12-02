import cv2
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

SOURCE_DIR = Path("dataset/test")
OUTPUT_DIR = Path("dataset_grayscale/test")


# ============================================================
# SUPPORTED IMAGE TYPES
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for category in ["defect", "plain"]:

    (OUTPUT_DIR / category).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# PROCESS IMAGES
# ============================================================

total = 0
successful = 0


for category in ["defect", "plain"]:

    source_category = SOURCE_DIR / category
    output_category = OUTPUT_DIR / category

    if not source_category.exists():

        print(
            f"WARNING: {source_category} does not exist"
        )

        continue


    print("\nProcessing:", category)


    for image_path in source_category.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue


        total += 1


        # ----------------------------------------------------
        # READ IMAGE
        # ----------------------------------------------------

        image = cv2.imread(
            str(image_path)
        )


        if image is None:

            print(
                f"Could not read: {image_path}"
            )

            continue


        # ----------------------------------------------------
        # CONVERT TO GRAYSCALE
        # ----------------------------------------------------

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )


        # ----------------------------------------------------
        # IMPORTANT
        #
        # Save as actual grayscale image.
        # This produces a single-channel image.
        # ----------------------------------------------------

        output_path = (
            output_category /
            image_path.name
        )


        cv2.imwrite(
            str(output_path),
            gray
        )


        successful += 1


        print(
            f"  ✓ {image_path.name}"
        )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)

print("GRAYSCALE TEST DATASET CREATED")

print("=" * 60)

print(
    f"Total images found : {total}"
)

print(
    f"Successfully saved  : {successful}"
)

print(
    f"Output directory    : {OUTPUT_DIR}"
)

print("=" * 60)