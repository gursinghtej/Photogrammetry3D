
import cv2
import numpy as np
from pathlib import Path
from itertools import combinations

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "outputs" / "masked_features"
OUTPUT_DIR = ROOT / "outputs" / "feature_matches"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIEW_IDS = [0, 10, 40, 55]

# Lowe's ratio test threshold
RATIO_THRESHOLD = 0.75

# --------------------------------------------------
# LOAD FEATURES
# --------------------------------------------------

features = {}

for view_id in VIEW_IDS:

    file_path = FEATURE_DIR / f"features_{view_id}.npz"

    data = np.load(file_path)

    features[view_id] = {
        "coordinates": data["coordinates"],
        "descriptors": data["descriptors"]
    }

    print(
        f"Loaded View {view_id}: "
        f"{len(features[view_id]['coordinates'])} features"
    )

# --------------------------------------------------
# INITIALIZE MATCHER
# --------------------------------------------------

matcher = cv2.BFMatcher(cv2.NORM_L2)

# --------------------------------------------------
# MATCH EVERY PAIR
# --------------------------------------------------

print("\n========================================")
print(" FEATURE MATCHING RESULTS")
print("========================================")

results = []

for view_a, view_b in combinations(VIEW_IDS, 2):

    desc_a = features[view_a]["descriptors"]
    desc_b = features[view_b]["descriptors"]

    # KNN matching: find two nearest candidates
    knn_matches = matcher.knnMatch(
        desc_a,
        desc_b,
        k=2
    )

    # Lowe's ratio test
    good_matches = []

    for pair in knn_matches:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < RATIO_THRESHOLD * n.distance:
            good_matches.append(m)

    print(
        f"\nView {view_a} <-> View {view_b}"
    )

    print(f"KNN candidates: {len(knn_matches)}")
    print(f"Good matches:   {len(good_matches)}")

    results.append(
        (view_a, view_b, len(good_matches))
    )

    # Load original images for visualization
    image_a = cv2.imread(
        str(ROOT / "datasets" / "gso_cereal_box" /
            "cereal_box" / "rgb" /
            f"cereal_box_{view_a}_rgb.png")
    )

    image_b = cv2.imread(
        str(ROOT / "datasets" / "gso_cereal_box" /
            "cereal_box" / "rgb" /
            f"cereal_box_{view_b}_rgb.png")
    )

    # Reconstruct keypoints from saved coordinates
    keypoints_a = [
        cv2.KeyPoint(float(x), float(y), 10)
        for x, y in features[view_a]["coordinates"]
    ]

    keypoints_b = [
        cv2.KeyPoint(float(x), float(y), 10)
        for x, y in features[view_b]["coordinates"]
    ]

    # Draw matches
    match_image = cv2.drawMatches(
        image_a,
        keypoints_a,
        image_b,
        keypoints_b,
        good_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    output_path = (
        OUTPUT_DIR /
        f"matches_{view_a}_{view_b}.jpg"
    )

    cv2.imwrite(str(output_path), match_image)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========================================")
print(" MATCHING SUMMARY")
print("========================================")

for a, b, count in results:

    print(f"{a:02d} <-> {b:02d}: {count} good matches")

print("\nVisualizations saved in:")
print(OUTPUT_DIR)

print("\nFeature matching completed.")
