
import numpy as np
import trimesh
import json

from pathlib import Path
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "outputs/visual_hull_v2/voxel_votes.npy"
REPORT = ROOT / "outputs/visual_hull_v2/report_v2.json"

OUT = ROOT / "outputs/support_analysis"
OUT.mkdir(parents=True, exist_ok=True)

votes = np.load(DATA)

with open(REPORT) as f:
    report = json.load(f)

BOX = report["dimensions_normalized"]
H = report["print_height_mm"]

NX, NY, NZ = votes.shape

x = np.linspace(-BOX["width"]/2, BOX["width"]/2, NX)
y = np.linspace(0, BOX["height"], NY)
z = np.linspace(-BOX["depth"]/2, BOX["depth"]/2, NZ)

spacing = (
    x[1]-x[0],
    y[1]-y[0],
    z[1]-z[0]
)

print("="*55)
print("SUPPORT RATIO ANALYSIS")
print("="*55)

for ratio in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:

    threshold = int(np.ceil(72 * ratio))
    occupied = votes >= threshold

    count = int(occupied.sum())

    if count < 100:
        continue

    # Add empty border around volume.
    padded = np.pad(
        occupied.astype(np.uint8),
        1,
        mode="constant"
    )

    vertices, faces, _, _ = marching_cubes(
        padded,
        level=0.5,
        spacing=spacing
    )

    vertices[:, 0] += x[0] - spacing[0]
    vertices[:, 1] += y[0] - spacing[1]
    vertices[:, 2] += z[0] - spacing[2]

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=True
    )

    components = mesh.split(
        only_watertight=False
    )

    name = f"support_{int(ratio*100)}"

    mesh.export(OUT / f"{name}.ply")
    mesh.export(OUT / f"{name}.stl")

    print(f"\nSupport: {ratio:.2f}")
    print("Threshold:", threshold)
    print("Occupied voxels:", count)
    print("Vertices:", len(mesh.vertices))
    print("Faces:", len(mesh.faces))
    print("Components:", len(components))
    print("Watertight:", mesh.is_watertight)
    print("Boundary edges:",
          len(mesh.edges_boundary)
          if hasattr(mesh, "edges_boundary")
          else "Inspect separately")

print("\nSaved candidate meshes in:", OUT)
