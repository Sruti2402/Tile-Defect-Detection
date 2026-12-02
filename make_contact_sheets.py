from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

RAW_DIR = Path("roboflow_dataset/raw")
OUTPUT_DIR = Path("contact_sheets")

OUTPUT_DIR.mkdir(exist_ok=True)

GRADES = ["3A", "3B", "4", "5"]

IMAGES_PER_SHEET = 20
THUMBNAIL_SIZE = 180
COLUMNS = 5
ROWS = 4

try:
    FONT = ImageFont.truetype("arial.ttf", 16)
except:
    FONT = ImageFont.load_default()


for grade in GRADES:

    grade_dir = RAW_DIR / grade

    images = sorted(grade_dir.glob("*.jpg"))

    print(f"{grade}: {len(images)} images")

    for sheet_number in range(
        (len(images) + IMAGES_PER_SHEET - 1) // IMAGES_PER_SHEET
    ):

        start = sheet_number * IMAGES_PER_SHEET
        end = start + IMAGES_PER_SHEET

        batch = images[start:end]

        sheet_width = COLUMNS * THUMBNAIL_SIZE
        sheet_height = ROWS * (THUMBNAIL_SIZE + 30)

        sheet = Image.new(
            "RGB",
            (sheet_width, sheet_height),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for i, image_path in enumerate(batch):

            try:

                img = Image.open(image_path).convert("RGB")

                img.thumbnail(
                    (THUMBNAIL_SIZE - 10, THUMBNAIL_SIZE - 10)
                )

                x = (i % COLUMNS) * THUMBNAIL_SIZE
                y = (i // COLUMNS) * (THUMBNAIL_SIZE + 30)

                image_x = x + (THUMBNAIL_SIZE - img.width) // 2
                image_y = y + 5

                sheet.paste(
                    img,
                    (image_x, image_y)
                )

                filename = image_path.stem

                draw.text(
                    (x + 5, y + THUMBNAIL_SIZE),
                    filename,
                    fill="black",
                    font=FONT
                )

            except Exception as e:

                print(
                    f"Could not process {image_path}: {e}"
                )

        output_path = (
            OUTPUT_DIR /
            f"{grade}_sheet_{sheet_number + 1}.jpg"
        )

        sheet.save(
            output_path,
            quality=95
        )

        print(f"Created: {output_path}")


print("\nContact sheets created successfully.")