
import cv2
import numpy as np
import os

# --------------------------------------------------
# PATHS
# --------------------------------------------------

IMAGE_DIR = "datasets/gso_cereal_box/cereal_box/rgb"

MASK_DIR = "outputs/masks"
PREVIEW_DIR = "outputs/mask_previews"

os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

# Test four different viewing angles first
TEST_VIEWS = [0, 10, 40, 55]

# Display width: reduce to 800 if necessary
DISPLAY_WIDTH = 1000

# Number of GrabCut iterations
GRABCUT_ITERATIONS = 8


# --------------------------------------------------
# MAIN PROCESSING
# --------------------------------------------------

for view in TEST_VIEWS:

    print("\n" + "=" * 50)
    print(f"PROCESSING VIEW {view}")
    print("=" * 50)

    filename = f"cereal_box_{view}_rgb.png"
    image_path = os.path.join(IMAGE_DIR, filename)

    # Load original image
    image = cv2.imread(image_path)

    if image is None:
        print(f"ERROR: Could not load {filename}")
        continue

    original_height, original_width = image.shape[:2]

    print(f"Original image: {original_width} x {original_height}")

    # --------------------------------------------------
    # 1. RESIZE IMAGE FOR DISPLAY
    # --------------------------------------------------

    scale = DISPLAY_WIDTH / original_width

    display_height = int(original_height * scale)

    display_image = cv2.resize(
        image,
        (DISPLAY_WIDTH, display_height),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------
    # 2. MANUAL ROI SELECTION
    # --------------------------------------------------

    print("\nSelect a tight rectangle around the cereal box.")
    print("Include the complete box.")
    print("Exclude the circular platform and shadow.")
    print("Press ENTER or SPACE to confirm.")
    print("Press ESC to skip this image.")

    window_name = f"Select Cereal Box - View {view}"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        window_name,
        DISPLAY_WIDTH,
        display_height
    )

    roi = cv2.selectROI(
        window_name,
        display_image,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    x_display, y_display, w_display, h_display = roi

    if w_display == 0 or h_display == 0:
        print("Selection cancelled. Skipping view.")
        continue

    # --------------------------------------------------
    # 3. CONVERT ROI TO ORIGINAL IMAGE COORDINATES
    # --------------------------------------------------

    x = int(x_display / scale)
    y = int(y_display / scale)

    w = int(w_display / scale)
    h = int(h_display / scale)

    # Keep rectangle inside original image
    x = max(0, min(x, original_width - 1))
    y = max(0, min(y, original_height - 1))

    w = min(w, original_width - x)
    h = min(h, original_height - y)

    rect = (x, y, w, h)

    print(f"Original resolution ROI: {rect}")

    # --------------------------------------------------
    # 4. GRABCUT SEGMENTATION
    # --------------------------------------------------

    mask = np.zeros(
        (original_height, original_width),
        dtype=np.uint8
    )

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    print("Running GrabCut...")

    cv2.grabCut(
        image,
        mask,
        rect,
        bg_model,
        fg_model,
        GRABCUT_ITERATIONS,
        cv2.GC_INIT_WITH_RECT
    )

    # --------------------------------------------------
    # 5. GENERATE BINARY MASK
    # --------------------------------------------------

    binary_mask = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    mask_path = os.path.join(
        MASK_DIR,
        f"mask_{view}.png"
    )

    cv2.imwrite(mask_path, binary_mask)

    # --------------------------------------------------
    # 6. CREATE GREEN OVERLAY
    # --------------------------------------------------

    overlay = image.copy()

    green = np.zeros_like(image)
    green[:] = (0, 255, 0)

    foreground = binary_mask > 0

    blended = cv2.addWeighted(
        image,
        0.5,
        green,
        0.5,
        0
    )

    overlay[foreground] = blended[foreground]

    # --------------------------------------------------
    # 7. CREATE SIDE-BY-SIDE PREVIEW
    # --------------------------------------------------

    # Resize both images for easier viewing
    original_preview = cv2.resize(
        image,
        (DISPLAY_WIDTH, display_height)
    )

    overlay_preview = cv2.resize(
        overlay,
        (DISPLAY_WIDTH, display_height)
    )

    preview = np.hstack(
        (original_preview, overlay_preview)
    )

    preview_path = os.path.join(
        PREVIEW_DIR,
        f"preview_{view}.jpg"
    )

    cv2.imwrite(preview_path, preview)

    # --------------------------------------------------
    # 8. DISPLAY RESULTS
    # --------------------------------------------------

    print(f"Mask saved: {mask_path}")
    print(f"Preview saved: {preview_path}")

    print(
        "Foreground pixels:",
        np.count_nonzero(binary_mask)
    )

    print(f"View {view} completed.")


# --------------------------------------------------
# FINISHED
# --------------------------------------------------

print("\n" + "=" * 50)
print("SEGMENTATION TEST COMPLETED")
print("=" * 50)

print(f"Masks: {MASK_DIR}")
print(f"Previews: {PREVIEW_DIR}")
