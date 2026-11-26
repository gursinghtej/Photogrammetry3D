import json
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "gso_cereal_box"
IMAGE_DIR = DATASET / "cereal_box" / "rgb"
MASK_DIR = ROOT / "outputs" / "masks"
OUT_DIR = ROOT / "outputs" / "diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 68)
print("PHOTOGRAMMETRY3D — DATASET & CALIBRATION DIAGNOSTICS")
print("=" * 68)

# 1. Calibration: inspect the complete file, not just selected fields.
calibration_files = list((DATASET / "calibration").glob("*.json"))
if not calibration_files:
    print("ERROR: No calibration JSON found.")
else:
    calibration_path = calibration_files[0]
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    print(f"\n[1] Calibration file: {calibration_path}")
    print(json.dumps(calibration, indent=2))
    (OUT_DIR / "calibration_full.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )

# 2. Image and mask inventory.
images = sorted(IMAGE_DIR.glob("*.png"), key=lambda p: int(p.stem.split("_")[2]))
print(f"\n[2] Images found: {len(images)}")
if not images:
    raise SystemExit("No dataset images found.")

mask_files = sorted(MASK_DIR.glob("mask_*.png"))
print(f"[3] Existing masks found: {len(mask_files)}")

# 3. Make a contact sheet of the four existing masked views.
selected = [0, 10, 40, 55]
tiles = []
for idx in selected:
    if idx >= len(images):
        continue
    image = cv2.imread(str(images[idx]))
    if image is None:
        continue

    mask_path = MASK_DIR / f"mask_{idx}.png"
    tile = image.copy()
    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            foreground = mask > 0
            overlay = tile.copy()
            overlay[foreground] = (
                0.55 * overlay[foreground] + 0.45 * np.array([0, 255, 0])
            ).astype(np.uint8)
            tile = overlay
            ratio = float(np.count_nonzero(foreground)) / foreground.size
            print(f"    View {idx}: mask foreground = {ratio:.1%}")
    else:
        print(f"    View {idx}: MASK MISSING")

    tile = cv2.resize(tile, (700, 462))
    cv2.putText(tile, f"VIEW {idx}", (18, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    tiles.append(tile)

if tiles:
    rows = []
    for i in range(0, len(tiles), 2):
        row = tiles[i:i+2]
        if len(row) == 1:
            row.append(np.full_like(row[0], 245))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    sheet_path = OUT_DIR / "existing_mask_diagnostic.jpg"
    cv2.imwrite(str(sheet_path), sheet)
    print(f"\n[4] Mask diagnostic image saved: {sheet_path}")

# 4. Summarize existing point clouds.
print("\n[5] Existing point-cloud statistics")
import open3d as o3d
for path in sorted((ROOT / "outputs").rglob("*.ply")):
    try:
        pcd = o3d.io.read_point_cloud(str(path))
        points = np.asarray(pcd.points)
        if len(points):
            extent = points.max(axis=0) - points.min(axis=0)
            print(f"  {path.relative_to(ROOT)}")
            print(f"    points={len(points)}, extent={np.round(extent, 5)}")
        else:
            print(f"  {path.relative_to(ROOT)}: EMPTY")
    except Exception as exc:
        print(f"  {path.name}: could not read ({exc})")

print("\nDIAGNOSTICS COMPLETE.")
print("Upload outputs/diagnostics/existing_mask_diagnostic.jpg")
print("and paste the full calibration JSON printed above.")
