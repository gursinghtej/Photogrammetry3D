
import trimesh
import numpy as np
from pathlib import Path

path = Path("outputs/mesh_repair/repaired_candidate.stl")

mesh = trimesh.load_mesh(path, force="mesh")

print("=" * 55)
print("DETAILED MESH DIAGNOSTICS")
print("=" * 55)

print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))
print("Watertight:", mesh.is_watertight)
print("Winding consistent:", mesh.is_winding_consistent)
print("Euler number:", mesh.euler_number)
print("Volume:", mesh.volume)

# Connected components
components = mesh.split(only_watertight=False)

print("\nCONNECTED COMPONENTS:", len(components))

for i, component in enumerate(components):
    print(f"\nComponent {i + 1}")
    print("Vertices:", len(component.vertices))
    print("Faces:", len(component.faces))
    print("Watertight:", component.is_watertight)
    print("Dimensions:", component.extents)
    print("Volume:", component.volume)

# Boundary edge diagnostics
edges = mesh.edges_sorted
unique_edges, counts = np.unique(
    edges, axis=0, return_counts=True
)

boundary_edges = unique_edges[counts == 1]
nonmanifold_edges = unique_edges[counts > 2]

print("\nBOUNDARY EDGES:", len(boundary_edges))
print("NON-MANIFOLD EDGES:", len(nonmanifold_edges))

# Save diagnostics
report = {
    "vertices": len(mesh.vertices),
    "faces": len(mesh.faces),
    "watertight": bool(mesh.is_watertight),
    "components": len(components),
    "boundary_edges": len(boundary_edges),
    "nonmanifold_edges": len(nonmanifold_edges),
    "euler_number": int(mesh.euler_number),
    "volume": float(mesh.volume)
}

import json

output = Path("outputs/mesh_repair/diagnostics.json")
output.write_text(json.dumps(report, indent=2))

print("\nReport saved:", output)

# Display model
mesh.show()
