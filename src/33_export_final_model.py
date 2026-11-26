
import trimesh
import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "outputs/support_analysis/support_60.ply"
OUT = ROOT / "outputs/final_submission"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_HEIGHT_MM = 150.0

print("=" * 55)
print("PHOTOGRAMMETRY3D - FINAL MODEL EXPORT")
print("=" * 55)

# Load selected candidate
mesh = trimesh.load_mesh(SOURCE, force="mesh")

# Remove disconnected fragments, if any
components = mesh.split(only_watertight=False)
mesh = max(components, key=lambda m: len(m.faces)).copy()

# Cleanup
mesh.remove_unreferenced_vertices()
mesh.merge_vertices()

# Correct normals and winding
trimesh.repair.fix_winding(mesh)
trimesh.repair.fix_normals(mesh, multibody=True)

# Scale height to 150 mm
current_height = mesh.extents[1]
scale = TARGET_HEIGHT_MM / current_height

mesh.apply_scale(scale)

# Center X/Z and place bottom at Y = 0
bounds = mesh.bounds
center_x = (bounds[0, 0] + bounds[1, 0]) / 2
center_z = (bounds[0, 2] + bounds[1, 2]) / 2

mesh.apply_translation([
    -center_x,
    -bounds[0, 1],
    -center_z
])

# Final exports
stl_path = OUT / "Photogrammetry3D_Final.stl"
ply_path = OUT / "Photogrammetry3D_Final.ply"

mesh.export(stl_path)
mesh.export(ply_path)

# Verify
components = mesh.split(only_watertight=False)

report = {
    "source": str(SOURCE),
    "method": "Silhouette visual hull",
    "support_ratio": 0.60,
    "target_height_mm": TARGET_HEIGHT_MM,
    "dimensions_mm": mesh.extents.tolist(),
    "vertices": len(mesh.vertices),
    "faces": len(mesh.faces),
    "components": len(components),
    "watertight": bool(mesh.is_watertight),
    "winding_consistent": bool(mesh.is_winding_consistent),
    "volume_mm3": float(mesh.volume)
}

with open(OUT / "final_report.json", "w") as f:
    json.dump(report, f, indent=4)

print("\nFINAL MODEL")
print("Dimensions (mm):", mesh.extents)
print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))
print("Components:", len(components))
print("Watertight:", mesh.is_watertight)
print("Winding consistent:", mesh.is_winding_consistent)
print("Volume (mm3):", mesh.volume)

print("\nSaved:")
print(stl_path)
print(ply_path)
print(OUT / "final_report.json")

if mesh.is_watertight and len(components) == 1:
    print("\nSUCCESS: Single-component watertight model exported.")
else:
    print("\nWARNING: Final model requires inspection.")
