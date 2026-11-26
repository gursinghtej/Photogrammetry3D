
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

OUT = ROOT / "outputs/visual_hull_v2"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------- SETTINGS ----------------

VIEWS = 72
ELEVATION_DEG = 20.0
PHASE_DEG = 0.0

NX, NY, NZ = 100, 150, 60
SUPPORT_RATIO = 0.75

PRINT_HEIGHT_MM = 150.0

# ---------------- CALIBRATION ----------------

with open(CALIBRATION) as f:
    cal = json.load(f)

fx, fy = float(cal["fx"]), float(cal["fy"])
cx, cy = float(cal["cx"]), float(cal["cy"])

W = int(cal["calibration_width"])
H = int(cal["calibration_height"])

k1 = float(cal["k1"])
k2 = float(cal["k2"])
k3 = float(cal["k3"])

print("=" * 60)
print("PHOTOGRAMMETRY3D - CALIBRATED VISUAL HULL V2")
print("=" * 60)

print(f"Image: {W} x {H}")
print(f"Focal lengths: {fx:.2f}, {fy:.2f}")
print(f"Elevation: {ELEVATION_DEG} degrees")
print(f"Radial distortion: {k1:.4f}, {k2:.4f}, {k3:.4f}")

# ---------------- LOAD MASKS ----------------

masks = []
widths, heights = [], []

for i in range(VIEWS):
    path = MASK_DIR / f"mask_{i}.png"
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(path)

    if mask.shape != (H, W):
        mask = cv2.resize(
            mask, (W, H),
            interpolation=cv2.INTER_NEAREST
        )

    binary = (mask > 127).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, 8
    )

    if count <= 1:
        raise RuntimeError(f"Empty mask: {i}")

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    binary = (labels == largest).astype(np.uint8)

    ys, xs = np.where(binary > 0)

    if len(xs) < 100:
        raise RuntimeError(f"Invalid mask: {i}")

    widths.append(xs.max() - xs.min() + 1)
    heights.append(ys.max() - ys.min() + 1)

    masks.append(binary)

    if i % 12 == 0:
        print(f"Loaded mask {i:02d}")

median_height = float(np.median(heights))
min_width = float(np.percentile(widths, 10))
max_width = float(np.percentile(widths, 95))

# Approximate box dimensions from silhouette widths.
BOX_H = 1.0
BOX_Z = min_width / median_height
diagonal = max_width / median_height

BOX_X = np.sqrt(max(
    diagonal**2 - BOX_Z**2,
    BOX_Z**2
))

# Estimate camera radius from apparent object height.
elevation = np.deg2rad(ELEVATION_DEG)

projected_height = (
    BOX_H * np.cos(elevation)
    + BOX_Z * np.sin(elevation)
)

camera_radius = fy * projected_height / median_height

print("\nInitial geometric estimates")
print(f"Box width: {BOX_X:.4f}")
print(f"Box height: {BOX_H:.4f}")
print(f"Box depth: {BOX_Z:.4f}")
print(f"Camera radius: {camera_radius:.4f}")

# ---------------- VOXEL GRID ----------------

x_values = np.linspace(-BOX_X / 2, BOX_X / 2, NX)
y_values = np.linspace(0, BOX_H, NY)
z_values = np.linspace(-BOX_Z / 2, BOX_Z / 2, NZ)

X, Y, Z = np.meshgrid(
    x_values, y_values, z_values,
    indexing="ij"
)

points = np.column_stack((
    X.ravel(),
    Y.ravel(),
    Z.ravel()
)).astype(np.float32)

total = len(points)
votes = np.zeros(total, dtype=np.uint8)

target = np.array([0.0, BOX_H / 2, 0.0])

world_up = np.array([0.0, 1.0, 0.0])

# ---------------- CAMERA PROJECTION ----------------

print("\nStarting calibrated camera carving...")

for i, mask in enumerate(masks):

    theta = np.deg2rad(
        PHASE_DEG + i * 360.0 / VIEWS
    )

    # Camera position on a circular orbit.
    camera = target + camera_radius * np.array([
        np.cos(elevation) * np.cos(theta),
        np.sin(elevation),
        np.cos(elevation) * np.sin(theta)
    ])

    forward = target - camera
    forward /= np.linalg.norm(forward)

    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)

    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    relative = points - camera

    xc = relative @ right
    yc = relative @ up
    zc = relative @ forward

    valid = zc > 0.05

    xn = np.zeros(total, dtype=np.float32)
    yn = np.zeros(total, dtype=np.float32)

    xn[valid] = xc[valid] / zc[valid]
    yn[valid] = yc[valid] / zc[valid]

    # Apply radial lens distortion.
    r2 = xn * xn + yn * yn
    radial = 1 + k1*r2 + k2*r2**2 + k3*r2**3

    xd = xn * radial
    yd = yn * radial

    u = np.rint(fx * xd + cx).astype(np.int32)
    v = np.rint(cy - fy * yd).astype(np.int32)

    inside = (
        valid &
        (u >= 0) & (u < W) &
        (v >= 0) & (v < H)
    )

    indices = np.where(inside)[0]

    foreground = mask[v[indices], u[indices]] > 0

    votes[indices[foreground]] += 1

    if (i + 1) % 12 == 0:
        print(f"Processed {i + 1}/{VIEWS}")

# ---------------- VISUAL HULL ----------------

required_votes = int(np.ceil(SUPPORT_RATIO * VIEWS))

volume = votes.reshape(NX, NY, NZ)
occupied = volume >= required_votes

occupied_count = int(occupied.sum())

print("\nCarving results")
print("Required votes:", required_votes)
print("Occupied voxels:", occupied_count)

if occupied_count < 100:
    raise RuntimeError(
        "Insufficient voxels. Camera model or masks need inspection."
    )

# Save voxel support for diagnostics.
np.save(OUT / "voxel_votes.npy", volume)

# ---------------- MARCHING CUBES ----------------

spacing = (
    x_values[1] - x_values[0],
    y_values[1] - y_values[0],
    z_values[1] - z_values[0]
)

vertices, faces, normals, values = marching_cubes(
    occupied.astype(np.float32),
    level=0.5,
    spacing=spacing
)

vertices[:, 0] += x_values[0]
vertices[:, 1] += y_values[0]
vertices[:, 2] += z_values[0]

# ---------------- CREATE MESH ----------------

mesh = o3d.geometry.TriangleMesh()

mesh.vertices = o3d.utility.Vector3dVector(vertices)
mesh.triangles = o3d.utility.Vector3iVector(faces)

mesh.remove_degenerate_triangles()
mesh.remove_duplicated_triangles()
mesh.remove_duplicated_vertices()
mesh.remove_unreferenced_vertices()

mesh.compute_vertex_normals()

mesh.scale(
    PRINT_HEIGHT_MM / BOX_H,
    center=(0, 0, 0)
)

# ---------------- SAVE ----------------

ply_path = OUT / "cereal_box_v2.ply"
stl_path = OUT / "cereal_box_v2.stl"

o3d.io.write_triangle_mesh(str(ply_path), mesh)
o3d.io.write_triangle_mesh(str(stl_path), mesh)

report = {
    "method": "Circular camera orbit visual hull",
    "views": VIEWS,
    "elevation_degrees": ELEVATION_DEG,
    "phase_degrees": PHASE_DEG,
    "support_ratio": SUPPORT_RATIO,
    "required_votes": required_votes,
    "occupied_voxels": occupied_count,
    "camera_radius_estimate": float(camera_radius),
    "dimensions_normalized": {
        "width": float(BOX_X),
        "height": float(BOX_H),
        "depth": float(BOX_Z)
    },
    "print_height_mm": PRINT_HEIGHT_MM,
    "vertices": len(mesh.vertices),
    "triangles": len(mesh.triangles),
    "watertight": bool(mesh.is_watertight()),
    "components": len(mesh.cluster_connected_triangles()[0])
}

with open(OUT / "report_v2.json", "w") as f:
    json.dump(report, f, indent=2)

print("\n" + "=" * 60)
print("RECONSTRUCTION V2 COMPLETED")
print("=" * 60)
print("Vertices:", len(mesh.vertices))
print("Triangles:", len(mesh.triangles))
print("Watertight:", mesh.is_watertight())
print("Output:", stl_path)
print("Report:", OUT / "report_v2.json")

o3d.visualization.draw_geometries(
    [mesh],
    window_name="Photogrammetry3D - Reconstruction V2",
    mesh_show_wireframe=True
)
