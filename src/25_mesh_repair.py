
from pathlib import Path
import trimesh
import numpy as np

INPUT = Path("outputs/visual_hull/cereal_box_visual_hull.stl")
OUT = Path("outputs/mesh_repair")
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("PHOTOGRAMMETRY3D - MESH REPAIR")
print("=" * 55)

# Load original mesh
mesh = trimesh.load_mesh(INPUT, force="mesh")

print("\nOriginal mesh:")
print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))

# 1. Remove invalid vertices
mesh.remove_infinite_values()

# 2. Remove degenerate faces
mesh.update_faces(mesh.nondegenerate_faces())

# 3. Remove duplicate faces
mesh.update_faces(mesh.unique_faces())

# 4. Remove unused vertices
mesh.remove_unreferenced_vertices()

# 5. Merge duplicated vertices
mesh.merge_vertices()

# Repeat cleanup after merging
mesh.update_faces(mesh.nondegenerate_faces())
mesh.update_faces(mesh.unique_faces())
mesh.remove_unreferenced_vertices()

print("\nBasic cleanup completed.")

# 6. Find connected components
components = mesh.split(only_watertight=False)

print("Connected components:", len(components))

# Keep all components initially.
# Do not accidentally discard valid geometry.
mesh = trimesh.util.concatenate(components)

# 7. Repair winding and normals
trimesh.repair.fix_winding(mesh)
trimesh.repair.fix_normals(mesh)

# 8. Attempt to fill small boundary holes
trimesh.repair.fill_holes(mesh)

# 9. Final cleanup
mesh.remove_unreferenced_vertices()

# Export candidate separately
output = OUT / "repaired_candidate.stl"
mesh.export(output)

print("\n" + "=" * 55)
print("MESH REPAIR RESULTS")
print("=" * 55)

print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))
print("Watertight:", mesh.is_watertight)
print("Winding consistent:", mesh.is_winding_consistent)
print("Euler number:", mesh.euler_number)
print("Dimensions:", mesh.extents)
print("Volume:", mesh.volume)
print("Components:", len(mesh.split()))

print("\nSaved:", output)
print("\nOriginal STL preserved.")
print("Repair candidate requires further validation.")
