
import cv2
import json
import numpy as np
import open3d as o3d

from pathlib import Path
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "datasets/gso_cereal_box/cereal_box/rgb"
MASK_DIR = ROOT / "outputs/masks_all"
CALIBRATION = ROOT / "datasets/gso_cereal_box/calibration/render-3dlf-lens.json"

OUT = ROOT / "outputs/visual_hull"
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------
# SETTINGS
# ----------------------------------------

VIEWS = 72

NX = 100
NY = 150
NZ = 50

SUPPORT_RATIO = 0.80

PRINT_HEIGHT_MM = 150.0

# ----------------------------------------
# CAMERA CALIBRATION
# ----------------------------------------

with open(CALIBRATION) as f:
    cal = json.load(f)

fx = cal["fx"]
fy = cal["fy"]
cx = cal["cx"]
cy = cal["cy"]

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=float)

dist = np.array([
    cal["k1"], cal["k2"], 0, 0, cal["k3"]
], dtype=float)

W = cal["calibration_width"]
H = cal["calibration_height"]

print("=" * 60)
print("PHOTOGRAMMETRY3D - VISUAL HULL RECONSTRUCTION")
print("=" * 60)

# ----------------------------------------
# LOAD AND ANALYSE SILHOUETTES
# ----------------------------------------

masks = []
widths = []
heights = []
centres_x = []
bottoms = []

for i in range(VIEWS):

    path = MASK_DIR / f"mask_{i}.png"

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"Missing mask: {path}")

    if mask.shape != (H, W):
        mask = cv2.resize(
            mask, (W, H),
            interpolation=cv2.INTER_NEAREST
        )

    binary = (mask > 127).astype(np.uint8)

    # Retain the largest connected foreground component.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    if count <= 1:
        raise RuntimeError(f"Empty mask at view {i}")

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    binary = (labels == largest).astype(np.uint8)

    ys, xs = np.where(binary > 0)

    if len(xs) < 100:
        raise RuntimeError(f"Invalid silhouette at view {i}")

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    widths.append(x1 - x0 + 1)
    heights.append(y1 - y0 + 1)
    centres_x.append((x0 + x1) / 2)
    bottoms.append(y1)

    masks.append(binary)

    if i % 12 == 0:
        print(f"Loaded silhouette {i:02d}")

# ----------------------------------------
# ESTIMATE BOX PROPORTIONS
# ----------------------------------------

median_height_px = float(np.median(heights))

min_width_px = float(np.percentile(widths, 10))
max_width_px = float(np.percentile(widths, 95))

small_side = min_width_px / median_height_px
diagonal = max_width_px / median_height_px

large_side = np.sqrt(
    max(diagonal**2 - small_side**2, small_side**2)
)

# Height is normalized to 1 world unit.
BOX_H = 1.0
BOX_X = float(large_side)
BOX_Z = float(small_side)

print("\nEstimated normalized dimensions:")
print(f"Width:  {BOX_X:.4f}")
print(f"Height: {BOX_H:.4f}")
print(f"Depth:  {BOX_Z:.4f}")

# ----------------------------------------
# APPROXIMATE CAMERA POSITION
# ----------------------------------------

distance = fy / median_height_px

center_x = float(np.median(centres_x))
bottom_y = float(np.median(bottoms))

# Vertical location of the object bottom
# relative to the camera's principal axis.
vertical_offset = (
    (bottom_y - cy) * distance / fy
)

print("\nApproximate camera distance:", round(distance, 3))

# ----------------------------------------
# GENERATE 3D VOXEL GRID
# ----------------------------------------

x_values = np.linspace(-BOX_X / 2, BOX_X / 2, NX)
y_values = np.linspace(0, BOX_H, NY)
z_values = np.linspace(-BOX_Z / 2, BOX_Z / 2, NZ)

X, Y, Z = np.meshgrid(
    x_values,
    y_values,
    z_values,
    indexing="ij"
)

# Flatten for vectorized projection.
points_x = X.ravel()
points_y = Y.ravel()
points_z = Z.ravel()

total = len(points_x)

votes = np.zeros(total, dtype=np.uint8)

# ----------------------------------------
# SILHOUETTE VOXEL CARVING
# ----------------------------------------

print("\nStarting 72-view voxel carving...")

for i, mask in enumerate(masks):

    # Object rotates; camera stays stationary.
    theta = 2.0 * np.pi * i / VIEWS

    c = np.cos(theta)
    s = np.sin(theta)

    rotated_x = c * points_x + s * points_z
    rotated_z = -s * points_x + c * points_z

    depth = distance - rotated_z

    valid_depth = depth > 0.05

    u = np.zeros(total, dtype=np.int32)
    v = np.zeros(total, dtype=np.int32)

    u[valid_depth] = np.rint(
        fx * rotated_x[valid_depth] /
        depth[valid_depth] + center_x
    ).astype(np.int32)

    v[valid_depth] = np.rint(
        cy - fy *
        (points_y[valid_depth] - vertical_offset) /
        depth[valid_depth]
    ).astype(np.int32)

    inside_image = (
        valid_depth &
        (u >= 0) & (u < W) &
        (v >= 0) & (v < H)
    )

    indices = np.where(inside_image)[0]

    foreground = mask[v[indices], u[indices]] > 0

    votes[indices[foreground]] += 1

    if (i + 1) % 12 == 0:
        print(f"Processed {i + 1}/{VIEWS} views")

# ----------------------------------------
# EXTRACT VISUAL HULL
# ----------------------------------------

required_votes = int(np.ceil(SUPPORT_RATIO * VIEWS))

print("\nRequired silhouette support:", required_votes)

occupied = votes.reshape(NX, NY, NZ) >= required_votes

occupied_count = int(occupied.sum())

print("Occupied voxels:", occupied_count)

if occupied_count < 100:
    raise RuntimeError(
        "Too few occupied voxels. Check mask polarity, "
        "camera calibration and turntable assumptions."
    )

# Marching cubes expects an array in axis order.
# Our volume axes are X, Y, Z.
dx = x_values[1] - x_values[0]
dy = y_values[1] - y_values[0]
dz = z_values[1] - z_values[0]

vertices, faces, normals, values = marching_cubes(
    occupied.astype(np.float32),
    level=0.5,
    spacing=(dx, dy, dz)
)

# Convert marching-cubes coordinates to world coordinates.
vertices[:, 0] += x_values[0]
vertices[:, 1] += y_values[0]
vertices[:, 2] += z_values[0]

# ----------------------------------------
# CREATE OPEN3D MESH
# ----------------------------------------

mesh = o3d.geometry.TriangleMesh()

mesh.vertices = o3d.utility.Vector3dVector(vertices)
mesh.triangles = o3d.utility.Vector3iVector(faces)

mesh.compute_vertex_normals()

# Scale normalized height to 150 mm.
mesh.scale(
    PRINT_HEIGHT_MM / BOX_H,
    center=(0, 0, 0)
)

# ----------------------------------------
# SAVE OUTPUTS
# ----------------------------------------

ply_path = OUT / "visual_hull_mesh.ply"
stl_path = OUT / "cereal_box_visual_hull.stl"
obj_path = OUT / "visual_hull_mesh.obj"

o3d.io.write_triangle_mesh(str(ply_path), mesh)
o3d.io.write_triangle_mesh(str(stl_path), mesh)
o3d.io.write_triangle_mesh(str(obj_path), mesh)

report = {
    "method": "Turntable silhouette visual hull",
    "views": VIEWS,
    "support_ratio": SUPPORT_RATIO,
    "required_votes": required_votes,
    "occupied_voxels": occupied_count,
    "normalized_dimensions": {
        "width": BOX_X,
        "height": BOX_H,
        "depth": BOX_Z
    },
    "print_height_mm": PRINT_HEIGHT_MM,
    "vertices": len(mesh.vertices),
    "triangles": len(mesh.triangles),
    "watertight": bool(mesh.is_watertight()),
    "volume_mm3": float(mesh.get_volume())
    if mesh.is_watertight() else None
}

with open(OUT / "reconstruction_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\n" + "=" * 60)
print("VISUAL HULL RECONSTRUCTION COMPLETED")
print("=" * 60)

print("Vertices:", len(mesh.vertices))
print("Triangles:", len(mesh.triangles))
print("Watertight:", mesh.is_watertight())

print("\nOUTPUT FILES:")
print(ply_path)
print(stl_path)
print(obj_path)
print(OUT / "reconstruction_report.json")

print("\nOpen3D visualization...")
o3d.visualization.draw_geometries(
    [mesh],
    window_name="Photogrammetry3D - Visual Hull",
    mesh_show_wireframe=True
)
