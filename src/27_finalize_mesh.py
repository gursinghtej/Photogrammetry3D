
import trimesh
from pathlib import Path

# Paths
INPUT = Path("outputs/mesh_repair/repaired_candidate.stl")
OUT_DIR = Path("outputs/final_mesh")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("FINAL MESH REPAIR")
print("=" * 55)

# Load mesh
mesh = trimesh.load_mesh(INPUT, force="mesh")

# Split into connected components
components = mesh.split(only_watertight=False)

print(f"\nComponents found: {len(components)}")

# Keep largest component by face count
mesh = max(components, key=lambda m: len(m.faces)).copy()

print("Removed smaller disconnected components.")

# Basic cleanup
mesh.remove_unreferenced_vertices()
mesh.merge_vertices()

# Repair face orientation and normals
trimesh.repair.fix_winding(mesh)
trimesh.repair.fix_normals(mesh, multibody=True)

# Try filling holes
print("\nAttempting to fill holes...")
trimesh.repair.fill_holes(mesh)

# Recalculate normals and orientation
trimesh.repair.fix_winding(mesh)
trimesh.repair.fix_normals(mesh, multibody=True)

# Export
stl_path = OUT_DIR / "cereal_box_final.stl"
ply_path = OUT_DIR / "cereal_box_final.ply"

mesh.export(stl_path)
mesh.export(ply_path)

# Final report
print("\n" + "=" * 55)
print("FINAL RESULTS")
print("=" * 55)

print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))
print("Watertight:", mesh.is_watertight)
print("Winding consistent:", mesh.is_winding_consistent)
print("Euler number:", mesh.euler_number)
print("Volume:", mesh.volume)
print("Dimensions:", mesh.bounding_box.extents)
print("STL saved:", stl_path)
print("PLY saved:", ply_path)

if mesh.is_watertight and mesh.volume > 0:
    print("\nSUCCESS: Mesh is watertight with positive volume.")
else:
    print("\nWARNING: Mesh still needs additional repair.")
