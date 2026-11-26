
import cv2
import numpy as np
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT_ROOT / "datasets" / "gso_cereal_box" / "cereal_box" / "rgb"
MASK_DIR = PROJECT_ROOT / "outputs" / "masks"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "masked_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Test only these four views first
VIEW_IDS = [0, 10, 40, 55]

# --------------------------------------------------
# INITIALIZE SIFT
# --------------------------------------------------

sift = cv2.SIFT_create(
    nfeatures=3000,
    contrastThreshold=0.02,
    edgeThreshold=10,
    sigma=1.6
)

# --------------------------------------------------
# PROCESS EACH VIEW
# --------------------------------------------------

print("\n========================================")
print(" MASKED SIFT FEATURE DETECTION")
print("========================================")

all_results = []

for view_id in VIEW_IDS:

    print(f"\nProcessing view {view_id}...")

    image_path = IMAGE_DIR / f"cereal_box_{view_id}_rgb.png"
    mask_path = MASK_DIR / f"mask_{view_id}.png"

    # Check files
    if not image_path.exists():
        print(f"ERROR: Image not found: {image_path}")
        continue

    if not mask_path.exists():
        print(f"ERROR: Mask not found: {mask_path}")
        continue

    # Load image and mask
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print("ERROR: Could not read image or mask.")
        continue

    # Ensure mask and image have identical dimensions
    if mask.shape != image.shape[:2]:
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    # Convert mask to binary: object = 255, background = 0
    _, binary_mask = cv2.threshold(
        mask, 127, 255, cv2.THRESH_BINARY
    )

    # Erode slightly to avoid uncertain boundary pixels
    kernel = np.ones((3, 3), np.uint8)
    clean_mask = cv2.erode(binary_mask, kernel, iterations=1)

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect features ONLY inside the object mask
    keypoints, descriptors = sift.detectAndCompute(
        gray,
        clean_mask
    )

    feature_count = len(keypoints)

    print(f"Image dimensions: {image.shape[1]} x {image.shape[0]}")
    print(f"Detected features: {feature_count}")

    if descriptors is not None:
        print(f"Descriptor shape: {descriptors.shape}")

        # Save keypoint coordinates and descriptors
        coordinates = np.array(
            [kp.pt for kp in keypoints],
            dtype=np.float32
        )

        sizes = np.array(
            [kp.size for kp in keypoints],
            dtype=np.float32
        )

        np.savez_compressed(
            OUTPUT_DIR / f"features_{view_id}.npz",
            coordinates=coordinates,
            descriptors=descriptors,
            sizes=sizes
        )

    # Draw detected keypoints
    visualization = cv2.drawKeypoints(
        image,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    # Save visualization
    output_path = OUTPUT_DIR / f"keypoints_{view_id}.jpg"

    cv2.imwrite(str(output_path), visualization)

    # Save mask alongside for inspection
    cv2.imwrite(
        str(OUTPUT_DIR / f"clean_mask_{view_id}.png"),
        clean_mask
    )

    all_results.append((view_id, feature_count))

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========================================")
print(" FEATURE DETECTION SUMMARY")
print("========================================")

for view_id, count in all_results:
    print(f"View {view_id:02d}: {count} features")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nProcessing completed.")
