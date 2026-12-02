from pathlib import Path
import shutil
import tkinter as tk
from PIL import Image, ImageTk


# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path("roboflow_dataset/raw")
OUTPUT_DIR = Path("binary_dataset")

PLAIN_DIR = OUTPUT_DIR / "plain"
DEFECT_DIR = OUTPUT_DIR / "defect"
REVIEW_DIR = OUTPUT_DIR / "review"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Maximum size of image displayed in GUI
DISPLAY_WIDTH = 800
DISPLAY_HEIGHT = 650


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

PLAIN_DIR.mkdir(parents=True, exist_ok=True)
DEFECT_DIR.mkdir(parents=True, exist_ok=True)
REVIEW_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIND ALL IMAGES
# ============================================================

images = []

for grade_dir in sorted(SOURCE_DIR.iterdir()):

    if not grade_dir.is_dir():
        continue

    grade = grade_dir.name

    for image_path in sorted(grade_dir.iterdir()):

        if image_path.suffix.lower() in IMAGE_EXTENSIONS:

            images.append({
                "path": image_path,
                "grade": grade
            })


if not images:
    print("ERROR: No images found.")
    print(f"Checked: {SOURCE_DIR.resolve()}")
    exit()


# ============================================================
# GUI
# ============================================================

root = tk.Tk()

root.title("Tile Defect Labeling Tool")

root.geometry("1000x850")

root.configure(bg="#111111")


# ============================================================
# STATE
# ============================================================

current_index = 0

labels = {}

image_tk = None


# ============================================================
# GUI ELEMENTS
# ============================================================

title_label = tk.Label(
    root,
    text="TILE DEFECT LABELING",
    font=("Arial", 22, "bold"),
    fg="white",
    bg="#111111"
)

title_label.pack(pady=(15, 5))


info_label = tk.Label(
    root,
    text="",
    font=("Arial", 13),
    fg="#cccccc",
    bg="#111111"
)

info_label.pack(pady=5)


image_label = tk.Label(
    root,
    bg="#111111"
)

image_label.pack(
    expand=True,
    padx=20,
    pady=10
)


instruction_label = tk.Label(
    root,
    text="P = Plain     D = Defect     U = Uncertain     B = Back     Q = Quit",
    font=("Arial", 14, "bold"),
    fg="white",
    bg="#111111"
)

instruction_label.pack(pady=10)


status_label = tk.Label(
    root,
    text="",
    font=("Arial", 12),
    fg="#aaaaaa",
    bg="#111111"
)

status_label.pack(pady=(0, 15))


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_counts():

    plain = sum(
        1 for value in labels.values()
        if value == "plain"
    )

    defect = sum(
        1 for value in labels.values()
        if value == "defect"
    )

    review = sum(
        1 for value in labels.values()
        if value == "review"
    )

    return plain, defect, review


def destination_for_label(label):

    if label == "plain":
        return PLAIN_DIR

    if label == "defect":
        return DEFECT_DIR

    if label == "review":
        return REVIEW_DIR

    return None


def remove_existing_copy(image_path):

    """
    If an image was previously labeled and the user
    changes the label, remove the old copy.
    """

    filename = image_path.name

    for directory in [
        PLAIN_DIR,
        DEFECT_DIR,
        REVIEW_DIR
    ]:

        destination = directory / filename

        if destination.exists():

            try:
                destination.unlink()

            except Exception as e:

                print(
                    f"Could not remove {destination}: {e}"
                )


def copy_image(image_path, label):

    destination_dir = destination_for_label(label)

    if destination_dir is None:
        return

    destination = destination_dir / image_path.name

    try:

        shutil.copy2(
            image_path,
            destination
        )

    except Exception as e:

        print(
            f"Error copying {image_path}: {e}"
        )


# ============================================================
# DISPLAY CURRENT IMAGE
# ============================================================

def display_image():

    global image_tk

    if current_index >= len(images):

        finish_labeling()

        return

    image_info = images[current_index]

    image_path = image_info["path"]

    grade = image_info["grade"]

    try:

        image = Image.open(image_path).convert("RGB")

        image.thumbnail(
            (DISPLAY_WIDTH, DISPLAY_HEIGHT)
        )

        image_tk = ImageTk.PhotoImage(image)

        image_label.config(
            image=image_tk
        )

    except Exception as e:

        image_label.config(
            image="",
            text=f"ERROR LOADING IMAGE\n{e}",
            fg="red",
            font=("Arial", 16)
        )

    update_info()


# ============================================================
# UPDATE INFORMATION
# ============================================================

def update_info():

    if current_index >= len(images):
        return

    image_info = images[current_index]

    image_path = image_info["path"]

    grade = image_info["grade"]

    plain, defect, review = get_counts()

    current_label = labels.get(
        image_path,
        "not labeled"
    )

    info_label.config(
        text=(
            f"Image {current_index + 1} / {len(images)}"
            f"     |     Original Grade: {grade}"
            f"\n{image_path.name}"
            f"\nCurrent label: {current_label}"
        )
    )

    status_label.config(
        text=(
            f"Plain: {plain}    "
            f"Defect: {defect}    "
            f"Review: {review}"
        )
    )


# ============================================================
# LABEL IMAGE
# ============================================================

def label_current(label):

    global current_index

    if current_index >= len(images):
        return

    image_info = images[current_index]

    image_path = image_info["path"]

    # Remove previous copy if this image was labeled before
    remove_existing_copy(image_path)

    # Store label
    labels[image_path] = label

    # Copy image to correct directory
    copy_image(
        image_path,
        label
    )

    print(
        f"[{current_index + 1}/{len(images)}] "
        f"{image_path.name} -> {label}"
    )

    # Move to next image
    current_index += 1

    display_image()


# ============================================================
# GO BACK
# ============================================================

def go_back():

    global current_index

    if current_index <= 0:
        return

    current_index -= 1

    display_image()


# ============================================================
# KEYBOARD HANDLER
# ============================================================

def key_pressed(event):

    key = event.keysym.lower()

    if key == "p":

        label_current("plain")

    elif key == "d":

        label_current("defect")

    elif key == "u":

        label_current("review")

    elif key == "b":

        go_back()

    elif key == "q":

        save_and_quit()


# ============================================================
# FINISH
# ============================================================

def finish_labeling():

    plain, defect, review = get_counts()

    image_label.config(
        image="",
        text="LABELING COMPLETE",
        fg="white",
        bg="#111111",
        font=("Arial", 28, "bold")
    )

    info_label.config(
        text=(
            f"Plain: {plain}\n"
            f"Defect: {defect}\n"
            f"Review: {review}"
        )
    )

    instruction_label.config(
        text="You can close this window."
    )

    status_label.config(
        text="Dataset labeling completed."
    )


# ============================================================
# SAVE AND QUIT
# ============================================================

def save_and_quit():

    plain, defect, review = get_counts()

    print("\n================================")
    print("LABELING PROGRESS SAVED")
    print("================================")
    print(f"Plain   : {plain}")
    print(f"Defect  : {defect}")
    print(f"Review  : {review}")
    print("================================")

    root.destroy()


# ============================================================
# KEYBOARD BINDING
# ============================================================

root.bind(
    "<Key>",
    key_pressed
)


# ============================================================
# START
# ============================================================

display_image()

root.mainloop()