
import cv2
import numpy as np
import open3d as o3d
import csv

from pathlib import Path

# ============================================
# PATHS
# ============================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "datasets" / "gso_cereal_box" / "cereal_box" / "rgb"
MASK_DIR = ROOT / "outputs" / "masks"
OUTPUT_DIR = ROOT / "outputs" / "triangulation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIEW1 = 0
VIEW2 = 40

# ============================================
# CAMERA CALIBRATION
# ============================================

K = np.array([
    [2328.284729, 0, 874.159210],
    [0, 2329.872436, 555.740997],
    [0, 0, 1]
], dtype=np.float64)

D = np.array([
    -0.1718071875,
    0.4123468116,
    0.0,
    0.0,
    -3.7169739384
], dtype=np.float64)

# ============================================
# LOAD IMAGES AND MASKS
# ============================================

def load_view(view_id):

    image_path = IMAGE_DIR / f"cereal_box_{view_id}_rgb.png"
    mask_path = MASK_DIR / f"mask_{view_id}.png"

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(image_path)

    if mask is None:
        raise FileNotFoundError(mask_path)

    mask = cv2.threshold(
        mask, 127, 255, cv2.THRESH_BINARY
    )[1]

    return image, mask


img1, mask1 = load_view(VIEW1)
img2, mask2 = load_view(VIEW2)

# ============================================
# SIFT FEATURE DETECTION
# ============================================

sift = cv2.SIFT_create(nfeatures=3000)

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

kp1, des1 = sift.detectAndCompute(gray1, mask1)
kp2, des2 = sift.detectAndCompute(gray2, mask2)

print("Features in view 1:", len(kp1))
print("Features in view 2:", len(kp2))

if des1 is None or des2 is None:
    raise RuntimeError("Feature detection failed.")

# ============================================
# FEATURE MATCHING
# ============================================

matcher = cv2.BFMatcher(cv2.NORM_L2)

knn = matcher.knnMatch(des1, des2, k=2)

good_matches = []

for pair in knn:

    if len(pair) < 2:
        continue

    m, n = pair

    if m.distance < 0.75 * n.distance:
        good_matches.append(m)

print("Good matches:", len(good_matches))

if len(good_matches) < 8:
    raise RuntimeError("Not enough matches for pose estimation.")

points1 = np.float64([
    kp1[m.queryIdx].pt for m in good_matches
])

points2 = np.float64([
    kp2[m.trainIdx].pt for m in good_matches
])

# ============================================
# UNDISTORT IMAGE POINTS
# ============================================

points1_norm = cv2.undistortPoints(
    points1.reshape(-1, 1, 2), K, D
).reshape(-1, 2)

points2_norm = cv2.undistortPoints(
    points2.reshape(-1, 1, 2), K, D
).reshape(-1, 2)

# ============================================
# ESSENTIAL MATRIX
# ============================================

E, initial_mask = cv2.findEssentialMat(
    points1_norm,
    points2_norm,
    np.eye(3),
    method=cv2.RANSAC,
    prob=0.999,
    threshold=0.001
)

if E is None:
    raise RuntimeError("Essential matrix estimation failed.")

# ============================================
# RECOVER CAMERA POSE
# ============================================

inliers, R, t, pose_mask = cv2.recoverPose(
    E,
    points1_norm,
    points2_norm,
    np.eye(3),
    mask=initial_mask
)

print("\nPose inliers:", inliers)
print("Rotation:\n", R)
print("Translation direction:\n", t)

# ============================================
# TRIANGULATION
# ============================================

P1 = np.hstack((
    np.eye(3),
    np.zeros((3, 1))
))

P2 = np.hstack((
    R,
    t
))

# Keep only pose inliers
valid_pose = pose_mask.ravel() > 0

p1 = points1_norm[valid_pose]
p2 = points2_norm[valid_pose]

# Convert to homogeneous coordinates
points4D = cv2.triangulatePoints(
    P1,
    P2,
    p1.T,
    p2.T
)

# Convert homogeneous coordinates to 3D
points3D = (
    points4D[:3] / points4D[3]
).T

# ============================================
# CHEIRALITY FILTER
# ============================================

points3D_camera2 = (
    R @ points3D.T + t
).T

positive_depth = (
    (points3D[:, 2] > 0) &
    (points3D_camera2[:, 2] > 0)
)

points3D = points3D[positive_depth]

p1 = p1[positive_depth]
p2 = p2[positive_depth]

# Corresponding original feature indices
original_indices = np.where(valid_pose)[0]
original_indices = original_indices[positive_depth]

print("\nPoints after positive-depth filtering:", len(points3D))

# ============================================
# REPROJECTION ERROR
# ============================================

def project_points(points, R, t):

    projected = (
        R @ points.T + t
    ).T

    return projected[:, :2] / projected[:, 2:3]


reprojected1 = project_points(
    points3D,
    np.eye(3),
    np.zeros((3, 1))
)

reprojected2 = project_points(
    points3D,
    R,
    t
)

error1 = np.linalg.norm(
    reprojected1 - p1, axis=1
)

error2 = np.linalg.norm(
    reprojected2 - p2, axis=1
)

reprojection_error = (error1 + error2) / 2

# Normalized-coordinate threshold
good_3d = reprojection_error < 0.001

points3D = points3D[good_3d]
reprojection_error = reprojection_error[good_3d]
original_indices = original_indices[good_3d]

print("Points after reprojection filtering:", len(points3D))

# ============================================
# EXTRACT COLORS
# ============================================

colors = []

for idx in original_indices:

    x, y = points1[idx]

    x = int(round(x))
    y = int(round(y))

    x = np.clip(x, 0, img1.shape[1] - 1)
    y = np.clip(y, 0, img1.shape[0] - 1)

    color = img1[y, x][::-1] / 255.0

    colors.append(color)

colors = np.asarray(colors)

# ============================================
# SAVE CSV
# ============================================

csv_path = OUTPUT_DIR / "triangulated_points.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "X", "Y", "Z",
        "R", "G", "B",
        "reprojection_error"
    ])

    for point, color, error in zip(
        points3D, colors, reprojection_error
    ):

        writer.writerow([
            *point,
            *color,
            error
        ])

# ============================================
# SAVE POINT CLOUD
# ============================================

cloud = o3d.geometry.PointCloud()

cloud.points = o3d.utility.Vector3dVector(points3D)
cloud.colors = o3d.utility.Vector3dVector(colors)

ply_path = OUTPUT_DIR / "sparse_reconstruction.ply"

o3d.io.write_point_cloud(
    str(ply_path),
    cloud
)

# ============================================
# SUMMARY
# ============================================

print("\n" + "=" * 45)
print("TRIANGULATION COMPLETED")
print("=" * 45)

print("Final 3D points:", len(points3D))

if len(reprojection_error) > 0:
    print(
        "Mean reprojection error:",
        np.mean(reprojection_error)
    )

print("PLY:", ply_path)
print("CSV:", csv_path)

# ============================================
# VISUALIZE
# ============================================

if len(points3D) > 0:

    print("\nOpening 3D point cloud...")

    o3d.visualization.draw_geometries(
        [cloud],
        window_name="Sparse 3D Reconstruction"
    )

else:
    print("No valid 3D points. Check matching and masks.")
