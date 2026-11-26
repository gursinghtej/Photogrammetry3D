
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MASK_DIR = ROOT / "outputs/masks_all"
IMAGE_DIR = ROOT / "datasets/gso_cereal_box/cereal_box/rgb"
OUT = ROOT / "outputs/mask_audit"
OUT.mkdir(parents=True, exist_ok=True)

thumb_w, thumb_h = 180, 120
columns = 6
rows = 12

sheet = np.zeros(
    (rows * (thumb_h + 25), columns * thumb_w, 3),
    dtype=np.uint8
)

print("MASK QUALITY AUDIT")
print("=" * 55)

areas = []

for i in range(72):
    mask_path = MASK_DIR / f"mask_{i}.png"
    image_path = IMAGE_DIR / f"{i}.png"

    mask = cv2.imread(str(mask_path), 0)

    if mask is None:
        print("Missing mask:", i)
        continue

    binary = mask > 127
    area = np.mean(binary) * 100
    areas.append(area)

    image = cv2.imread(str(image_path))

    if image is None:
        image = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    else:
        image = cv2.resize(
            image, (mask.shape[1], mask.shape[0])
        )

        overlay = image.copy()
        overlay[binary] = (
            0.5 * overlay[binary] +
            0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        image = overlay

    thumb = cv2.resize(image, (thumb_w, thumb_h))

    r = i // columns
    c = i % columns

    y = r * (thumb_h + 25)
    x = c * thumb_w

    sheet[y:y+thumb_h, x:x+thumb_w] = thumb

    cv2.putText(
        sheet, f"View {i:02d} ({area:.1f}%)",
        (x + 3, y + thumb_h + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42, (255, 255, 255), 1
    )

print("Views:", len(areas))
print("Mean foreground:", round(np.mean(areas), 2), "%")
print("Minimum:", round(np.min(areas), 2), "%")
print("Maximum:", round(np.max(areas), 2), "%")
print("Standard deviation:", round(np.std(areas), 2), "%")

output = OUT / "all_72_mask_overlays.jpg"
cv2.imwrite(str(output), sheet)

print("\nSaved:", output)
