
from pathlib import Path
import cv2
import numpy as np
import re
import json
import math

# ============================================================
# PHOTOGRAMMETRY3D - ALL VIEW OBJECT MASK GENERATION
# Optical Flow + GrabCut
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "datasets" / "gso_cereal_box" / "cereal_box" / "rgb"
OLD_MASK_DIR = ROOT / "outputs" / "masks"

MASK_DIR = ROOT / "outputs" / "masks_all"
PREVIEW_DIR = ROOT / "outputs" / "mask_previews_all"
DIAGNOSTIC_DIR = ROOT / "outputs" / "diagnostics"

MASK_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

ANCHORS = [0, 10, 40, 55]


def get_index(path):
    match = re.search(r"cereal_box_(\d+)_rgb", path.name)
    return int(match.group(1)) if match else -1


def read_image(index):
    path = IMAGE_DIR / f"cereal_box_{index}_rgb.png"
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    return image


def read_anchor_mask(index, shape):
    path = OLD_MASK_DIR / f"mask_{index}.png"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing reference mask: {path}"
        )

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise ValueError(f"Cannot read mask: {path}")

    if mask.shape != shape[:2]:
        mask = cv2.resize(
            mask,
            (shape[1], shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    return np.where(mask > 127, 255, 0).astype(np.uint8)


def optical_flow_warp(source_mask, source_image, target_image):
    """
    Transfer source mask to target image.

    Calculate backward flow from target pixels
    to corresponding source pixels.
    """

    source_gray = cv2.cvtColor(
        source_image, cv2.COLOR_BGR2GRAY
    )

    target_gray = cv2.cvtColor(
        target_image, cv2.COLOR_BGR2GRAY
    )

    flow = cv2.calcOpticalFlowFarneback(
        target_gray,
        source_gray,
        None,
        pyr_scale=0.5,
        levels=4,
        winsize=25,
        iterations=5,
        poly_n=7,
        poly_sigma=1.5,
        flags=0
    )

    h, w = target_gray.shape

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32)
    )

    map_x = grid_x + flow[:, :, 0]
    map_y = grid_y + flow[:, :, 1]

    warped = cv2.remap(
        source_mask,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return warped


def refine_with_grabcut(image, initial_mask):
    """
    Refine the propagated mask using GrabCut.
    """

    binary = np.where(
        initial_mask > 127, 255, 0
    ).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (9, 9)
    )

    # Fill small gaps and smooth boundaries.
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )

    dilated = cv2.dilate(binary, kernel, iterations=2)
    eroded = cv2.erode(binary, kernel, iterations=1)

    # GrabCut labels:
    # 0 = definite background
    # 1 = probable background
    # 2 = probable foreground
    # 3 = definite foreground

    gc_mask = np.zeros(binary.shape, dtype=np.uint8)

    gc_mask[dilated > 0] = cv2.GC_PR_FGD
    gc_mask[eroded > 0] = cv2.GC_FGD

    # Keep a copy in case GrabCut fails.
    fallback = binary.copy()

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            image,
            gc_mask,
            None,
            bg_model,
            fg_model,
            5,
            cv2.GC_INIT_WITH_MASK
        )

        result = np.where(
            (gc_mask == cv2.GC_FGD) |
            (gc_mask == cv2.GC_PR_FGD),
            255,
            0
        ).astype(np.uint8)

        # Remove tiny isolated components.
        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                result, connectivity=8
            )
        )

        if count > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            result = np.where(
                labels == largest, 255, 0
            ).astype(np.uint8)

        if np.count_nonzero(result) < 100:
            return fallback

        return result

    except cv2.error as error:
        print("GrabCut warning:", error)
        return fallback


def circular_distance(a, b, total):
    difference = abs(a - b)
    return min(difference, total - difference)


def shortest_path(start, end, total):
    forward = (end - start) % total
    backward = (start - end) % total

    direction = 1 if forward <= backward else -1

    path = []
    current = start

    while current != end:
        current = (current + direction) % total
        path.append(current)

    return path


def propagate_from_anchor(anchor, target, images, total):
    """
    Propagate an anchor mask to a target view,
    using adjacent images along the shortest path.
    """

    current_mask = read_anchor_mask(
        anchor, images[anchor].shape
    )

    current_index = anchor

    path = shortest_path(anchor, target, total)

    for next_index in path:
        current_image = images[current_index]
        next_image = images[next_index]

        current_mask = optical_flow_warp(
            current_mask,
            current_image,
            next_image
        )

        current_index = next_index

    return current_mask


def create_preview(image, mask):
    overlay = image.copy()

    green = np.zeros_like(image)
    green[:, :, 1] = 255

    selected = mask > 0

    overlay[selected] = cv2.addWeighted(
        image[selected], 0.45,
        green[selected], 0.55, 0
    )

    return overlay


def main():
    print("=" * 65)
    print("PHOTOGRAMMETRY3D - 72 VIEW MASK GENERATION")
    print("=" * 65)

    paths = sorted(
        IMAGE_DIR.glob("cereal_box_*_rgb.png"),
        key=get_index
    )

    if not paths:
        raise RuntimeError("No dataset images found.")

    images = {
        get_index(path): cv2.imread(str(path))
        for path in paths
    }

    total = len(images)

    if total != 72:
        print(f"WARNING: Expected 72 images, found {total}")

    for index, image in images.items():
        if image is None:
            raise RuntimeError(f"Could not read image {index}")

    print(f"Images loaded: {total}")
    print(f"Reference views: {ANCHORS}")

    # Verify all reference masks.
    for anchor in ANCHORS:
        if anchor not in images:
            raise RuntimeError(f"Reference image {anchor} missing")

        read_anchor_mask(anchor, images[anchor].shape)

    results = {}
    metadata = {}

    for target in range(total):
        print(f"\nProcessing view {target:02d}/{total - 1:02d}")

        image = images[target]

        if target in ANCHORS:
            # Keep original manually created masks unchanged.
            mask = read_anchor_mask(target, image.shape)

            print("Using original manual reference mask.")

        else:
            # Select closest reference around the turntable.
            anchor = min(
                ANCHORS,
                key=lambda a: circular_distance(
                    a, target, total
                )
            )

            print(f"Propagating from reference view {anchor}")

            propagated = propagate_from_anchor(
                anchor, target, images, total
            )

            mask = refine_with_grabcut(
                image, propagated
            )

        foreground_pixels = int(
            np.count_nonzero(mask)
        )

        percentage = (
            foreground_pixels /
            (mask.shape[0] * mask.shape[1])
        ) * 100

        # Save the generated mask.
        mask_path = MASK_DIR / f"mask_{target}.png"

        cv2.imwrite(str(mask_path), mask)

        # Save visual overlay.
        preview = create_preview(image, mask)

        preview_path = (
            PREVIEW_DIR / f"preview_{target}.jpg"
        )

        cv2.imwrite(
            str(preview_path),
            preview,
            [cv2.IMWRITE_JPEG_QUALITY, 92]
        )

        results[target] = mask

        metadata[target] = {
            "view": target,
            "reference_view": (
                target if target in ANCHORS else anchor
            ),
            "foreground_pixels": foreground_pixels,
            "foreground_percentage": round(
                percentage, 3
            )
        }

        print(
            f"Foreground: {percentage:.2f}% | "
            f"Saved: {mask_path.name}"
        )

    # Generate contact sheet.
    print("\nGenerating contact sheet...")

    columns = 8
    cell_width = 300
    cell_height = 215
    rows = math.ceil(total / columns)

    sheet = np.full(
        (rows * cell_height, columns * cell_width, 3),
        245,
        dtype=np.uint8
    )

    for index in range(total):
        image = cv2.imread(
            str(PREVIEW_DIR / f"preview_{index}.jpg")
        )

        image = cv2.resize(
            image, (cell_width, cell_height - 25)
        )

        row = index // columns
        col = index % columns

        y = row * cell_height
        x = col * cell_width

        sheet[
            y:y + cell_height - 25,
            x:x + cell_width
        ] = image

        cv2.putText(
            sheet,
            f"View {index}",
            (x + 8, y + cell_height - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    contact_path = DIAGNOSTIC_DIR / "all_72_masks.jpg"

    cv2.imwrite(
        str(contact_path),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )

    # Save report.
    report_path = DIAGNOSTIC_DIR / "mask_generation_report.json"

    with open(report_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 65)
    print("MASK GENERATION COMPLETED")
    print("=" * 65)

    print(f"Total images: {total}")
    print(f"Masks saved: {len(list(MASK_DIR.glob('*.png')))}")
    print(f"Mask directory: {MASK_DIR}")
    print(f"Preview directory: {PREVIEW_DIR}")
    print(f"Contact sheet: {contact_path}")
    print(f"Report: {report_path}")

    print("\nIMPORTANT:")
    print("Inspect the contact sheet before reconstruction.")
    print("Optical flow can drift; generated masks are not")
    print("guaranteed to be accurate for every view.")


if __name__ == "__main__":
    main()
