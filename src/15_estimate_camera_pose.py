
import cv2
import numpy as np
import json
from pathlib import Path

# ============================================
# PATHS
# ============================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "datasets" / "gso_cereal_box" / "cereal_box" / "rgb"
MASK_DIR = ROOT / "outputs" / "masks"
OUTPUT_DIR = ROOT / "outputs" / "camera_poses"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================
# CAMERA CALIBRATION
# From render-3dlf-lens.json
# ============================================

K = np.array([
    [2328.284729, 0, 874.159210],
    [0, 2329.872436, 555.740997],
    [0, 0, 1]
], dtype=np.float64)

# Radial distortion: k1, k2, p1, p2, k3
D = np.array([
    -0.1718071875,
    0.4123468116,
    0.0,
    0.0,
    -3.7169739384
], dtype=np.float64)

# ============================================
# FEATURE DETECTION
# ============================================

sift = cv2.SIFT_create(nfeatures=3000)

def load_features(view_id):

    image_path = IMAGE_DIR / f"cereal_box_{view_id}_rgb.png"
    mask_path = MASK_DIR / f"mask_{view_id}.png"

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(image_path)

    if mask is None:
        raise FileNotFoundError(mask_path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Keep only foreground pixels
    mask = cv2.threshold(
        mask, 127, 255, cv2.THRESH_BINARY
    )[1]

    keypoints, descriptors = sift.detectAndCompute(gray, mask)

    if descriptors is None:
        raise RuntimeError(f"No descriptors found for view {view_id}")

    points = np.array(
        [kp.pt for kp in keypoints],
        dtype=np.float64
    )

    return points, descriptors


# ============================================
# MATCHING
# ============================================

def match_features(desc1, desc2):

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    knn = matcher.knnMatch(desc1, desc2, k=2)

    good = []

    for pair in knn:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < 0.75 * n.distance:
            good.append(m)

    return good


# ============================================
# CAMERA POSE ESTIMATION
# ============================================

def estimate_pose(view1, view2):

    print("\n" + "=" * 45)
    print(f"POSE: VIEW {view1} -> VIEW {view2}")
    print("=" * 45)

    pts1, desc1 = load_features(view1)
    pts2, desc2 = load_features(view2)

    matches = match_features(desc1, desc2)

    print("Features in view 1:", len(pts1))
    print("Features in view 2:", len(pts2))
    print("Good matches:", len(matches))

    if len(matches) < 8:
        print("Not enough matches.")
        return None

    p1 = np.float64([pts1[m.queryIdx] for m in matches])
    p2 = np.float64([pts2[m.trainIdx] for m in matches])

    # Correct lens distortion and convert to normalized coordinates
    p1_norm = cv2.undistortPoints(
        p1.reshape(-1, 1, 2), K, D
    ).reshape(-1, 2)

    p2_norm = cv2.undistortPoints(
        p2.reshape(-1, 1, 2), K, D
    ).reshape(-1, 2)

    # Estimate Essential Matrix
    E, inlier_mask = cv2.findEssentialMat(
        p1_norm,
        p2_norm,
        np.eye(3),
        method=cv2.RANSAC,
        prob=0.999,
        threshold=0.001
    )

    if E is None:
        print("Essential matrix estimation failed.")
        return None

    # Recover relative rotation and translation direction
    inlier_count, R, t, pose_mask = cv2.recoverPose(
        E,
        p1_norm,
        p2_norm,
        np.eye(3),
        mask=inlier_mask
    )

    total_matches = len(matches)
    inlier_ratio = inlier_count / total_matches

    print("\nEssential Matrix:")
    print(E)

    print("\nRotation Matrix R:")
    print(R)

    print("\nTranslation Direction t:")
    print(t)

    print("\nPose inliers:", inlier_count)
    print("Pose inlier ratio: {:.2f}%".format(inlier_ratio * 100))

    result = {
        "view1": view1,
        "view2": view2,
        "matches": total_matches,
        "pose_inliers": int(inlier_count),
        "inlier_ratio": float(inlier_ratio),
        "rotation": R.tolist(),
        "translation_direction": t.flatten().tolist()
    }

    return result


# ============================================
# MAIN
# ============================================

pairs = [
    (0, 10),
    (0, 40),
    (0, 55),
    (10, 40),
    (10, 55),
    (40, 55)
]

results = []

for a, b in pairs:

    result = estimate_pose(a, b)

    if result is not None:
        results.append(result)

output_file = OUTPUT_DIR / "camera_poses.json"

with open(output_file, "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 45)
print("CAMERA POSE ESTIMATION COMPLETED")
print("=" * 45)

print("Results saved to:", output_file)
