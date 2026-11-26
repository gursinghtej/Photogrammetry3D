
from pathlib import Path
import cv2
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "datasets/gso_cereal_box/cereal_box/rgb"
MASK_DIR = ROOT / "outputs/masks_all"

OUT_DIR = ROOT / "outputs/all_view_features"
VIS_DIR = OUT_DIR / "visualizations"

OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

# SIFT detector
sift = cv2.SIFT_create(
    nfeatures=5000,
    contrastThreshold=0.025,
    edgeThreshold=12
)

report = []

print("=" * 60)
print("ALL-VIEW MASKED SIFT FEATURE EXTRACTION")
print("=" * 60)

for view in range(72):

    image_path = IMAGE_DIR / f"cereal_box_{view}_rgb.png"
    mask_path = MASK_DIR / f"mask_{view}.png"

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print(f"View {view}: missing image or mask")
        continue

    if image.shape[:2] != mask.shape:
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    mask = np.where(mask > 127, 255, 0).astype(np.uint8)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    keypoints, descriptors = sift.detectAndCompute(
        gray, mask
    )

    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)

    # Save features
    np.savez_compressed(
        OUT_DIR / f"features_{view}.npz",
        keypoints=np.array([
            [kp.pt[0], kp.pt[1], kp.size,
             kp.angle, kp.response, kp.octave]
            for kp in keypoints
        ], dtype=np.float32).reshape(-1, 6),
        descriptors=descriptors
    )

    # Save feature visualization for selected views
    if view % 10 == 0 or view == 71:

        visualization = cv2.drawKeypoints(
            image,
            keypoints,
            None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        cv2.imwrite(
            str(VIS_DIR / f"features_{view}.jpg"),
            visualization
        )

    report.append({
        "view": view,
        "keypoints": len(keypoints),
        "descriptors": len(descriptors)
    })

    print(
        f"View {view:02d}: "
        f"{len(keypoints)} features"
    )

# Save report
with open(OUT_DIR / "feature_report.json", "w") as f:
    json.dump(report, f, indent=4)

counts = [item["keypoints"] for item in report]

print("\n" + "=" * 60)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 60)

print("Processed views:", len(report))

if counts:
    print("Total features:", sum(counts))
    print("Average features:", round(np.mean(counts), 2))
    print("Minimum features:", min(counts))
    print("Maximum features:", max(counts))

print("Output:", OUT_DIR)
