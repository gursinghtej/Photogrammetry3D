
import cv2
import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "datasets/gso_cereal_box/cereal_box/rgb"
MASK_DIR = ROOT / "outputs/masks_all"
CALIBRATION = ROOT / "datasets/gso_cereal_box/calibration/render-3dlf-lens.json"
OUT = ROOT / "outputs/calibrated_poses"
OUT.mkdir(parents=True, exist_ok=True)

with open(CALIBRATION) as f:
    cal = json.load(f)

K = np.array([
    [cal["fx"], 0, cal["cx"]],
    [0, cal["fy"], cal["cy"]],
    [0, 0, 1]
], dtype=np.float64)

dist = np.array([
    cal["k1"], cal["k2"], 0, 0, cal["k3"]
], dtype=np.float64)

sift = cv2.SIFT_create(nfeatures=5000)
matcher = cv2.BFMatcher(cv2.NORM_L2)

pairs = [
    (0, 10), (0, 18), (0, 36),
    (0, 55), (18, 36), (36, 55)
]

report = []

def load_view(index):
    image_path = IMAGE_DIR / f"cereal_box_{index}_rgb.png"
    mask_path = MASK_DIR / f"mask_{index}.png"

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), 0)

    if image is None or mask is None:
        raise FileNotFoundError(
            f"Missing image or mask for view {index}"
        )

    if image.shape[:2] != mask.shape[:2]:
        mask = cv2.resize(
            mask, (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    image = cv2.undistort(image, K, dist)

    kp, des = sift.detectAndCompute(image, mask)

    if des is None:
        raise RuntimeError(f"No features in view {index}")

    return image, kp, des


cache = {}

for a, b in pairs:
    print(f"\nProcessing {a} -> {b}")

    if a not in cache:
        cache[a] = load_view(a)

    if b not in cache:
        cache[b] = load_view(b)

    img1, kp1, des1 = cache[a]
    img2, kp2, des2 = cache[b]

    knn = matcher.knnMatch(des1, des2, k=2)

    good = [
        m for m, n in knn
        if m.distance < 0.72 * n.distance
    ]

    print("Good matches:", len(good))

    result = {
        "view1": a,
        "view2": b,
        "matches": len(good),
        "status": "insufficient matches"
    }

    if len(good) < 15:
        report.append(result)
        continue

    pts1 = np.float64(
        [kp1[m.queryIdx].pt for m in good]
    )
    pts2 = np.float64(
        [kp2[m.trainIdx].pt for m in good]
    )

    E, inliers = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.5
    )

    if E is None or inliers is None:
        report.append(result)
        continue

    count, R, t, pose_mask = cv2.recoverPose(
        E, pts1, pts2, K, mask=inliers
    )

    ratio = count / len(good)

    print("Pose inliers:", count)
    print("Inlier ratio:", round(ratio * 100, 2), "%")
    print("Rotation:\n", R)
    print("Translation direction:\n", t.ravel())

    result.update({
        "pose_inliers": int(count),
        "inlier_ratio": float(ratio),
        "rotation": R.tolist(),
        "translation_direction": t.ravel().tolist(),
        "status": "estimated"
    })

    report.append(result)

    visualization = cv2.drawMatches(
        img1, kp1, img2, kp2,
        good, None,
        matchesMask=pose_mask.ravel().tolist(),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imwrite(
        str(OUT / f"pose_{a}_{b}.jpg"),
        visualization
    )

with open(OUT / "pose_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\n================================")
print("CALIBRATED POSE ESTIMATION DONE")
print("================================")
print("Results:", OUT)
