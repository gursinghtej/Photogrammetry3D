
import cv2
import numpy as np
import json
import csv
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "datasets" / "gso_cereal_box" / "cereal_box" / "rgb"
MASK_DIR = ROOT / "outputs" / "masks"

OUTPUT_DIR = ROOT / "outputs" / "multiview"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIEWS = [0, 10, 40, 55]

WIDTH = 1749
HEIGHT = 1155

# Dataset calibration
K = np.array([
    [2328.284729, 0, 874.159210],
    [0, 2329.872436, 555.740997],
    [0, 0, 1]
], dtype=np.float64)

# Radial distortion from dataset calibration
DIST = np.array([
    -0.1718071875,
    0.4123468116,
    0,
    0,
    -3.7169739384
], dtype=np.float64)

SIFT = cv2.SIFT_create(nfeatures=5000)

FLANN = cv2.FlannBasedMatcher(
    dict(algorithm=1, trees=5),
    dict(checks=100)
)

RATIO_THRESHOLD = 0.75
MIN_MATCHES = 12
MIN_POSE_INLIERS = 10


# ==========================================
# LOAD IMAGE AND MASK
# ==========================================

def load_view(index):

    image_path = IMAGE_DIR / f"cereal_box_{index}_rgb.png"
    mask_path = MASK_DIR / f"mask_{index}.png"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not mask_path.exists():
        raise FileNotFoundError(
            f"Mask missing: {mask_path}\n"
            "Run src/11_interactive_segmentation.py first."
        )

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        raise RuntimeError(f"Could not read view {index}")

    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"Image/mask dimensions differ for view {index}")

    # Remove lens distortion
    undistorted = cv2.undistort(image, K, DIST)

    # Detect features only within segmented object
    keypoints, descriptors = SIFT.detectAndCompute(
        undistorted,
        mask
    )

    print(
        f"View {index}: "
        f"{len(keypoints)} masked features"
    )

    return undistorted, keypoints, descriptors


# ==========================================
# FEATURE MATCHING
# ==========================================

def match_features(desc1, desc2):

    if desc1 is None or desc2 is None:
        return []

    pairs = FLANN.knnMatch(desc1, desc2, k=2)

    good = []

    for pair in pairs:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < RATIO_THRESHOLD * n.distance:
            good.append(m)

    return good


# ==========================================
# ESTIMATE CAMERA POSE
# ==========================================

def estimate_pose(kp1, kp2, matches):

    if len(matches) < MIN_MATCHES:
        return None

    pts1 = np.float64([
        kp1[m.queryIdx].pt for m in matches
    ])

    pts2 = np.float64([
        kp2[m.trainIdx].pt for m in matches
    ])

    E, inlier_mask = cv2.findEssentialMat(
        pts1,
        pts2,
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.5
    )

    if E is None:
        return None

    # Essential matrix can occasionally contain stacked solutions.
    if E.shape[0] > 3:
        E = E[:3, :3]

    inlier_mask = inlier_mask.ravel().astype(bool)

    pts1_in = pts1[inlier_mask]
    pts2_in = pts2[inlier_mask]

    if len(pts1_in) < MIN_POSE_INLIERS:
        return None

    count, R, t, pose_mask = cv2.recoverPose(
        E,
        pts1_in,
        pts2_in,
        K
    )

    pose_mask = pose_mask.ravel().astype(bool)

    pts1_pose = pts1_in[pose_mask]
    pts2_pose = pts2_in[pose_mask]

    if count < MIN_POSE_INLIERS:
        return None

    return R, t, pts1_pose, pts2_pose, count


# ==========================================
# TRIANGULATION
# ==========================================

def triangulate(R, t, pts1, pts2):

    P1 = K @ np.hstack((
        np.eye(3),
        np.zeros((3, 1))
    ))

    P2 = K @ np.hstack((
        R,
        t
    ))

    pts1_t = pts1.T
    pts2_t = pts2.T

    points_h = cv2.triangulatePoints(
        P1,
        P2,
        pts1_t,
        pts2_t
    )

    points_h /= points_h[3]

    points_3d = points_h[:3].T

    # Positive depth in both camera coordinate systems
    points_cam2 = (R @ points_3d.T + t).T

    valid = (
        (points_3d[:, 2] > 0) &
        (points_cam2[:, 2] > 0) &
        np.isfinite(points_3d).all(axis=1)
    )

    points_3d = points_3d[valid]
    pts1 = pts1[valid]
    pts2 = pts2[valid]

    if len(points_3d) == 0:
        return np.empty((0, 3)), np.empty(0)

    # Reprojection error
    projected1 = (K @ points_3d.T).T
    projected1 = projected1[:, :2] / projected1[:, 2:3]

    projected2 = (K @ points_cam2[valid].T).T
    projected2 = projected2[:, :2] / projected2[:, 2:3]

    error1 = np.linalg.norm(projected1 - pts1, axis=1)
    error2 = np.linalg.norm(projected2 - pts2, axis=1)

    mean_error = (error1 + error2) / 2

    keep = (
        np.isfinite(mean_error) &
        (mean_error < 3.0)
    )

    return points_3d[keep], mean_error[keep]


# ==========================================
# MAIN PIPELINE
# ==========================================

def main():

    print("\nMULTI-VIEW SPARSE RECONSTRUCTION")
    print("=" * 45)

    views = {}

    for index in VIEWS:
        views[index] = load_view(index)

    reference_index = VIEWS[0]

    ref_image, ref_kp, ref_desc = views[reference_index]

    all_points = []
    all_errors = []

    pair_results = []

    for index in VIEWS[1:]:

        print("\n" + "=" * 45)
        print(
            f"REFERENCE {reference_index} "
            f"<-> VIEW {index}"
        )

        image, kp, desc = views[index]

        matches = match_features(ref_desc, desc)

        print(f"Good matches: {len(matches)}")

        if len(matches) < MIN_MATCHES:
            print("Skipping: insufficient matches")
            continue

        pose = estimate_pose(ref_kp, kp, matches)

        if pose is None:
            print("Skipping: camera pose could not be estimated")
            continue

        R, t, pts1, pts2, inliers = pose

        print(f"Pose inliers: {inliers}")
        print("Rotation:\n", R)
        print("Translation direction:\n", t.ravel())

        points, errors = triangulate(
            R, t, pts1, pts2
        )

        print(f"Valid 3D points: {len(points)}")

        if len(points) == 0:
            continue

        all_points.append(points)
        all_errors.append(errors)

        pair_results.append({
            "reference_view": reference_index,
            "other_view": index,
            "good_matches": len(matches),
            "pose_inliers": int(inliers),
            "triangulated_points": len(points),
            "mean_reprojection_error_px": float(np.mean(errors))
        })

    if not all_points:
        print("\nNo valid points reconstructed.")
        return

    combined_points = np.vstack(all_points)
    combined_errors = np.concatenate(all_errors)

    # Save CSV
    csv_path = OUTPUT_DIR / "multiview_points.csv"

    with open(csv_path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "X", "Y", "Z", "reprojection_error_px"
        ])

        for point, error in zip(
            combined_points,
            combined_errors
        ):
            writer.writerow([
                *point,
                error
            ])

    # Save point cloud
    ply_path = OUTPUT_DIR / "multiview_reconstruction.ply"

    cloud = cv2.viz if hasattr(cv2, "viz") else None

    with open(ply_path, "w") as f:

        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(combined_points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")

        for p in combined_points:
            f.write(
                f"{p[0]} {p[1]} {p[2]}\n"
            )

    # Save report
    report_path = OUTPUT_DIR / "reconstruction_report.json"

    with open(report_path, "w") as f:

        json.dump({
            "reference_view": reference_index,
            "views": VIEWS,
            "total_points": len(combined_points),
            "mean_reprojection_error_px": float(
                np.mean(combined_errors)
            ),
            "pairs": pair_results
        }, f, indent=4)

    print("\n" + "=" * 45)
    print("MULTI-VIEW RECONSTRUCTION COMPLETED")
    print("=" * 45)

    print(f"Total 3D points: {len(combined_points)}")
    print(
        "Mean reprojection error:",
        np.mean(combined_errors),
        "pixels"
    )

    print(f"\nPLY: {ply_path}")
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
