
import numpy as np
import open3d as o3d
from pathlib import Path

ply_path = Path(
    "outputs/multiview/multiview_reconstruction.ply"
)

pcd = o3d.io.read_point_cloud(str(ply_path))
points = np.asarray(pcd.points)

print("\n========== RECONSTRUCTION ANALYSIS ==========")

print("Number of points:", len(points))

if len(points) == 0:
    raise RuntimeError("Point cloud is empty!")

minimum = points.min(axis=0)
maximum = points.max(axis=0)
center = points.mean(axis=0)
std = points.std(axis=0)

print("\nBounding box:")
print("X:", minimum[0], "to", maximum[0])
print("Y:", minimum[1], "to", maximum[1])
print("Z:", minimum[2], "to", maximum[2])

print("\nCenter:", center)
print("Standard deviation:", std)

print("\nAxis extent:")
extent = maximum - minimum
print("X extent:", extent[0])
print("Y extent:", extent[1])
print("Z extent:", extent[2])

print("\nLargest / smallest extent ratio:")
print(extent.max() / max(extent.min(), 1e-10))

print("\n============================================")