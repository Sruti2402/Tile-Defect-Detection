from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path("roboflow_dataset/raw")

OUTPUT_DIR = Path("results")
HEATMAP_DIR = OUTPUT_DIR / "heatmaps"

# Grid
GRID_ROWS = 4
GRID_COLS = 4

# All images are resized to the same size.
IMAGE_SIZE = 256

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# ------------------------------------------------------------
# Feature weights
#
# These are NOT ML-learned weights.
# They are only our initial baseline.
# ------------------------------------------------------------

WEIGHT_INTENSITY = 1.0
WEIGHT_TEXTURE = 1.0
WEIGHT_EDGE = 1.5
WEIGHT_GRADIENT = 1.5
WEIGHT_LAPLACIAN = 1.0


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

HEATMAP_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FIND IMAGES
# ============================================================

def find_images():

    image_list = []

    if not SOURCE_DIR.exists():

        print(
            "\nERROR: Dataset directory not found:"
        )

        print(
            SOURCE_DIR.resolve()
        )

        return image_list

    for grade_dir in sorted(
        SOURCE_DIR.iterdir()
    ):

        if not grade_dir.is_dir():
            continue

        grade = grade_dir.name

        for image_path in sorted(
            grade_dir.iterdir()
        ):

            if (
                image_path.suffix.lower()
                in IMAGE_EXTENSIONS
            ):

                image_list.append(
                    {
                        "path": image_path,
                        "grade": grade
                    }
                )

    return image_list


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(image_path):

    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        return None

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # IMPORTANT:
    # We resize the ENTIRE image.
    #
    # We do NOT crop.
    # We do NOT remove borders.
    # Cracks near the boundary remain visible.
    # --------------------------------------------------------

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return image


# ============================================================
# SPLIT IMAGE INTO GRID
# ============================================================

def split_into_grid(image):

    h, w = image.shape[:2]

    cell_h = h // GRID_ROWS
    cell_w = w // GRID_COLS

    cells = []

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            y1 = row * cell_h

            y2 = (
                (row + 1) * cell_h
                if row < GRID_ROWS - 1
                else h
            )

            x1 = col * cell_w

            x2 = (
                (col + 1) * cell_w
                if col < GRID_COLS - 1
                else w
            )

            cell = image[
                y1:y2,
                x1:x2
            ]

            cells.append(
                cell
            )

    return cells


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(cell):

    # --------------------------------------------------------
    # Convert to grayscale
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        cell,
        cv2.COLOR_RGB2GRAY
    )

    gray_float = gray.astype(
        np.float32
    )

    # ========================================================
    # 1. INTENSITY
    # ========================================================

    mean_intensity = np.mean(
        gray_float
    )

    std_intensity = np.std(
        gray_float
    )

    # ========================================================
    # 2. HSV
    # ========================================================

    hsv = cv2.cvtColor(
        cell,
        cv2.COLOR_RGB2HSV
    )

    saturation = hsv[:, :, 1].astype(
        np.float32
    )

    value = hsv[:, :, 2].astype(
        np.float32
    )

    mean_saturation = np.mean(
        saturation
    )

    std_saturation = np.std(
        saturation
    )

    mean_value = np.mean(
        value
    )

    std_value = np.std(
        value
    )

    # ========================================================
    # 3. GRADIENT
    # ========================================================

    grad_x = cv2.Sobel(
        gray_float,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    grad_y = cv2.Sobel(
        gray_float,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    gradient_magnitude = np.sqrt(
        grad_x ** 2 +
        grad_y ** 2
    )

    mean_gradient = np.mean(
        gradient_magnitude
    )

    std_gradient = np.std(
        gradient_magnitude
    )

    # ========================================================
    # 4. CANNY EDGE DENSITY
    # ========================================================

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    edge_density = np.mean(
        edges > 0
    )

    # ========================================================
    # 5. LAPLACIAN VARIANCE
    #
    # Higher value = more high-frequency detail/texture.
    # ========================================================

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    laplacian_variance = np.var(
        laplacian
    )

    # ========================================================
    # RETURN FEATURES
    # ========================================================

    return np.array(
        [
            mean_intensity,
            std_intensity,

            mean_saturation,
            std_saturation,

            mean_value,
            std_value,

            mean_gradient,
            std_gradient,

            edge_density,

            laplacian_variance

        ],
        dtype=np.float32
    )


# ============================================================
# EXTRACT ALL GRID FEATURES FOR ONE IMAGE
# ============================================================

def extract_image_features(image):

    cells = split_into_grid(
        image
    )

    all_features = []

    for cell in cells:

        features = extract_features(
            cell
        )

        all_features.append(
            features
        )

    return np.array(
        all_features
    )


# ============================================================
# ROBUST Z-SCORE
# ============================================================

def robust_z_score(
    value,
    median,
    mad
):

    # MAD = Median Absolute Deviation

    denominator = (
        1.4826 * mad
    )

    if denominator < 1e-6:

        denominator = 1e-6

    return abs(
        value - median
    ) / denominator


# ============================================================
# BUILD POSITIONAL REFERENCE
# ============================================================

def build_reference(
    all_image_features
):

    """
    all_image_features shape:

        images × cells × features

    Example:

        376 × 16 × 10

    We calculate a reference distribution for each:

        grid position + feature

    So cell (row 2, col 3) is compared primarily
    with cell (row 2, col 3) from other images.
    """

    median = np.median(
        all_image_features,
        axis=0
    )

    mad = np.median(
        np.abs(
            all_image_features -
            median
        ),
        axis=0
    )

    return median, mad


# ============================================================
# CALCULATE CELL ANOMALY
# ============================================================

def calculate_cell_anomalies(
    image_features,
    reference_median,
    reference_mad
):

    cell_scores = []

    for cell_index in range(
        image_features.shape[0]
    ):

        current_features = (
            image_features[cell_index]
        )

        median_features = (
            reference_median[cell_index]
        )

        mad_features = (
            reference_mad[cell_index]
        )

        z_scores = []

        for feature_index in range(
            len(current_features)
        ):

            z = robust_z_score(
                current_features[
                    feature_index
                ],
                median_features[
                    feature_index
                ],
                mad_features[
                    feature_index
                ]
            )

            z_scores.append(z)

        z_scores = np.array(
            z_scores
        )

        # ----------------------------------------------------
        # Group features
        # ----------------------------------------------------

        # Intensity
        intensity_score = np.mean(
            z_scores[0:2]
        )

        # Texture / HSV
        texture_score = np.mean(
            z_scores[2:6]
        )

        # Gradient
        gradient_score = np.mean(
            z_scores[6:8]
        )

        # Edge
        edge_score = z_scores[8]

        # Laplacian
        laplacian_score = z_scores[9]

        # ----------------------------------------------------
        # Weighted score
        # ----------------------------------------------------

        total_weight = (
            WEIGHT_INTENSITY +
            WEIGHT_TEXTURE +
            WEIGHT_EDGE +
            WEIGHT_GRADIENT +
            WEIGHT_LAPLACIAN
        )

        score = (
            WEIGHT_INTENSITY *
            intensity_score +

            WEIGHT_TEXTURE *
            texture_score +

            WEIGHT_EDGE *
            edge_score +

            WEIGHT_GRADIENT *
            gradient_score +

            WEIGHT_LAPLACIAN *
            laplacian_score
        ) / total_weight

        cell_scores.append(
            score
        )

    return np.array(
        cell_scores
    )


# ============================================================
# SAVE HEATMAP
# ============================================================

def save_heatmap(
    image,
    cell_scores,
    output_path,
    title
):

    score_grid = np.array(
        cell_scores
    ).reshape(
        GRID_ROWS,
        GRID_COLS
    )

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    # --------------------------------------------------------
    # Original image
    # --------------------------------------------------------

    ax.imshow(
        image
    )

    # --------------------------------------------------------
    # Normalize ONLY for visualization
    # --------------------------------------------------------

    max_score = np.max(
        score_grid
    )

    if max_score > 0:

        visualization_scores = (
            score_grid /
            max_score
        )

    else:

        visualization_scores = (
            score_grid
        )

    # --------------------------------------------------------
    # Heatmap
    # --------------------------------------------------------

    ax.imshow(
        visualization_scores,
        cmap="hot",
        alpha=0.45,
        extent=[
            0,
            IMAGE_SIZE,
            IMAGE_SIZE,
            0
        ],
        interpolation="nearest"
    )

    # --------------------------------------------------------
    # Grid lines
    # --------------------------------------------------------

    cell_width = (
        IMAGE_SIZE /
        GRID_COLS
    )

    cell_height = (
        IMAGE_SIZE /
        GRID_ROWS
    )

    for col in range(
        1,
        GRID_COLS
    ):

        x = col * cell_width

        ax.axvline(
            x,
            linewidth=1
        )

    for row in range(
        1,
        GRID_ROWS
    ):

        y = row * cell_height

        ax.axhline(
            y,
            linewidth=1
        )

    # --------------------------------------------------------
    # Scores
    # --------------------------------------------------------

    for row in range(
        GRID_ROWS
    ):

        for col in range(
            GRID_COLS
        ):

            score = score_grid[
                row,
                col
            ]

            x = (
                col + 0.5
            ) * cell_width

            y = (
                row + 0.5
            ) * cell_height

            ax.text(
                x,
                y,
                f"{score:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(
                    facecolor="white",
                    alpha=0.65
                )
            )

    ax.set_title(
        title
    )

    ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 65)
    print("GRID-BASED TILE DEFECT BASELINE")
    print("=" * 65)

    print(
        f"\nDataset:"
    )

    print(
        SOURCE_DIR.resolve()
    )

    print(
        f"\nGrid: "
        f"{GRID_ROWS} x {GRID_COLS}"
    )

    print(
        f"Image size: "
        f"{IMAGE_SIZE} x {IMAGE_SIZE}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "Full image is preserved."
    )

    print(
        "No border is removed."
    )

    # ========================================================
    # FIND IMAGES
    # ========================================================

    images = find_images()

    if not images:

        print(
            "\nNo images found."
        )

        return

    print(
        f"\nFound {len(images)} images."
    )

    # ========================================================
    # EXTRACT FEATURES
    # ========================================================

    print(
        "\nExtracting grid features..."
    )

    all_features = []

    valid_images = []

    for index, image_info in enumerate(
        images,
        start=1
    ):

        image_path = image_info[
            "path"
        ]

        grade = image_info[
            "grade"
        ]

        print(
            f"[{index}/{len(images)}] "
            f"{grade} / "
            f"{image_path.name}"
        )

        image = load_image(
            image_path
        )

        if image is None:

            print(
                "    WARNING: "
                "Could not read image."
            )

            continue

        features = extract_image_features(
            image
        )

        all_features.append(
            features
        )

        valid_images.append(
            {
                "path": image_path,
                "grade": grade,
                "image": image
            }
        )

    # ========================================================
    # CONVERT TO ARRAY
    # ========================================================

    all_features = np.array(
        all_features
    )

    print()
    print(
        "Feature matrix shape:"
    )

    print(
        all_features.shape
    )

    # Expected:

    # images × 16 cells × 10 features

    # ========================================================
    # BUILD POSITIONAL REFERENCE
    # ========================================================

    print(
        "\nBuilding positional reference..."
    )

    reference_median, reference_mad = (
        build_reference(
            all_features
        )
    )

    # ========================================================
    # CALCULATE ANOMALIES
    # ========================================================

    print(
        "\nCalculating anomaly scores..."
    )

    results = []

    for index, image_info in enumerate(
        valid_images
    ):

        image = image_info[
            "image"
        ]

        image_path = image_info[
            "path"
        ]

        grade = image_info[
            "grade"
        ]

        image_features = (
            all_features[index]
        )

        cell_scores = (
            calculate_cell_anomalies(
                image_features,
                reference_median,
                reference_mad
            )
        )

        # ----------------------------------------------------
        # Tile-level scores
        # ----------------------------------------------------

        mean_anomaly = float(
            np.mean(
                cell_scores
            )
        )

        max_anomaly = float(
            np.max(
                cell_scores
            )
        )

        # Top suspicious cell
        max_cell_index = int(
            np.argmax(
                cell_scores
            )
        )

        suspicious_row = (
            max_cell_index //
            GRID_COLS
        ) + 1

        suspicious_col = (
            max_cell_index %
            GRID_COLS
        ) + 1

        # ----------------------------------------------------
        # Number of highly unusual cells
        #
        # Threshold is ONLY used for describing the image.
        # It is NOT our final defect threshold.
        # ----------------------------------------------------

        highly_anomalous_cells = int(
            np.sum(
                cell_scores > 3.0
            )
        )

        # ----------------------------------------------------
        # Heatmap
        # ----------------------------------------------------

        heatmap_name = (
            f"{grade}__"
            f"{image_path.stem}.png"
        )

        heatmap_path = (
            HEATMAP_DIR /
            heatmap_name
        )

        title = (
            f"{grade} | "
            f"{image_path.name}\n"
            f"Mean: {mean_anomaly:.2f} | "
            f"Max: {max_anomaly:.2f}"
        )

        save_heatmap(
            image,
            cell_scores,
            heatmap_path,
            title
        )

        # ----------------------------------------------------
        # Store result
        # ----------------------------------------------------

        results.append(
            {
                "filename":
                    image_path.name,

                "grade":
                    grade,

                "mean_anomaly":
                    mean_anomaly,

                "max_cell_anomaly":
                    max_anomaly,

                "std_cell_anomaly":
                    float(
                        np.std(
                            cell_scores
                        )
                    ),

                "high_anomaly_cells":
                    highly_anomalous_cells,

                "suspicious_row":
                    suspicious_row,

                "suspicious_col":
                    suspicious_col,

                "heatmap":
                    str(
                        heatmap_path
                    )
            }
        )

    # ========================================================
    # DATAFRAME
    # ========================================================

    df = pd.DataFrame(
        results
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    csv_path = (
        OUTPUT_DIR /
        "anomaly_scores.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    # --------------------------------------------------------
    # Ranking
    # --------------------------------------------------------

    ranked_df = df.sort_values(
        by="max_cell_anomaly",
        ascending=False
    )

    ranking_path = (
        OUTPUT_DIR /
        "anomaly_ranking.csv"
    )

    ranked_df.to_csv(
        ranking_path,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 65)
    print("PROCESSING COMPLETE")
    print("=" * 65)

    print(
        f"\nImages processed: "
        f"{len(df)}"
    )

    print(
        f"\nFeature matrix:"
        f" {all_features.shape}"
    )

    print(
        "\nResults:"
    )

    print(
        f"  {csv_path}"
    )

    print(
        f"  {ranking_path}"
    )

    print(
        f"\nHeatmaps:"
    )

    print(
        f"  {HEATMAP_DIR}"
    )

    # ========================================================
    # STATISTICS BY GRADE
    # ========================================================

    print()
    print("-" * 65)
    print("ANOMALY STATISTICS BY GRADE")
    print("-" * 65)

    grade_stats = (
        df
        .groupby("grade")[
            [
                "mean_anomaly",
                "max_cell_anomaly",
                "high_anomaly_cells"
            ]
        ]
        .agg(
            [
                "count",
                "mean",
                "median",
                "min",
                "max"
            ]
        )
        .round(3)
    )

    print(
        grade_stats
    )

    # ========================================================
    # TOP 20
    # ========================================================

    print()
    print("-" * 65)
    print("TOP 20 MOST ANOMALOUS TILES")
    print("-" * 65)

    top20 = ranked_df[
        [
            "filename",
            "grade",
            "mean_anomaly",
            "max_cell_anomaly",
            "high_anomaly_cells",
            "suspicious_row",
            "suspicious_col"
        ]
    ].head(20)

    print(
        top20.to_string(
            index=False
        )
    )

    print()
    print("=" * 65)
    print("DONE")
    print("=" * 65)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()