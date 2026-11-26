
import trimesh
import numpy as np
import json
from pathlib import Path
from collections import defaultdict, deque

INPUT = Path("outputs/final_mesh/cereal_box_final.stl")
OUT = Path("outputs/final_mesh/boundary_report.json")

mesh = trimesh.load_mesh(INPUT, force="mesh")
mesh.merge_vertices()

# Find edges that belong to only one triangle
edges = mesh.edges_sorted
unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
boundary_edges = unique_edges[counts == 1]

# Build boundary vertex graph
graph = defaultdict(set)

for a, b in boundary_edges:
    graph[int(a)].add(int(b))
    graph[int(b)].add(int(a))

# Find connected boundary regions
visited = set()
regions = []

for start in graph:
    if start in visited:
        continue

    queue = deque([start])
    visited.add(start)
    vertices = []

    while queue:
        current = queue.popleft()
        vertices.append(current)

        for neighbor in graph[current]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    regions.append(vertices)

print("=" * 55)
print("BOUNDARY ANALYSIS")
print("=" * 55)

print("Total boundary edges:", len(boundary_edges))
print("Boundary regions:", len(regions))

report = {
    "boundary_edges": int(len(boundary_edges)),
    "boundary_regions": []
}

for i, region in enumerate(regions, start=1):
    region_edges = sum(len(graph[v]) for v in region) // 2

    endpoints = [v for v in region if len(graph[v]) == 1]
    branches = [v for v in region if len(graph[v]) > 2]
    coordinates = mesh.vertices[region]
    dimensions = np.ptp(coordinates, axis=0)

    closed_loop = all(len(graph[v]) == 2 for v in region)

    print(f"\nRegion {i}")
    print("Boundary vertices:", len(region))
    print("Boundary edges:", region_edges)
    print("Closed loop:", closed_loop)
    print("Open endpoints:", len(endpoints))
    print("Branch vertices:", len(branches))
    print("Bounding dimensions:", dimensions)

    report["boundary_regions"].append({
        "region": i,
        "vertices": len(region),
        "edges": region_edges,
        "closed_loop": closed_loop,
        "open_endpoints": len(endpoints),
        "branch_vertices": len(branches),
        "dimensions": dimensions.tolist()
    })

OUT.write_text(json.dumps(report, indent=4))

print("\nReport saved:", OUT)
