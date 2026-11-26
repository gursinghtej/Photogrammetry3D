
import trimesh
import numpy as np
from pathlib import Path

mesh = trimesh.load_mesh(
    "outputs/final_mesh/cereal_box_final.stl",
    force="mesh"
)
mesh.merge_vertices()

edges = mesh.edges_sorted
unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
boundary_edges = unique_edges[counts == 1]

# Create a scene with the original mesh
scene = trimesh.Scene()
scene.add_geometry(mesh, geom_name="main_mesh")

# Add boundary edges as red line segments
segments = mesh.vertices[boundary_edges]

boundary_path = trimesh.load_path(segments)
scene.add_geometry(boundary_path, geom_name="boundary_edges")

# Export a viewable GLB
output = Path("outputs/final_mesh/boundary_visualization.glb")
scene.export(output)

print("Boundary visualization saved:", output)
print("Open this GLB in Windows 3D Viewer, Blender, or another GLB viewer.")
