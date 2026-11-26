
import cv2
import numpy as np
from pathlib import Path
from itertools import combinations

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "outputs" / "masked_features"
IMAGE_DIR = ROOT / "datasets" / "gso_cereal_box" / "cereal_box" / "rgb"

OUTPUT_DIR = ROOT / "outputs" / "geometric_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIEW_IDS = [0, 10, 40, 55]

RATIO_THRESHOLD = 0.75
RANSAC_THRESHOLD = 1.5
CONFIDENCE = 0.999
MAX_ITERATIONS = 5000

# --------------------------------------------------
# INITIALIZE MATCHER
# --------------------------------------------------

matcher = cv2.BFMatcher(cv2.NORM_L2)

results = []

print("\n========================================")
print(" GEOMETRIC VERIFICATION USING RANSAC")
print("========================================")

# --------------------------------------------------
# PROCESS ALL IMAGE PAIRS
# --------------------------------------------------

for view_a, view_b in combinations(VIEW_IDS, 2):

    print(f"\nProcessing pair: {view_a} <-> {view_b}")

    # Load saved features
    data_a = np.load(FEATURE_DIR / f"features_{view_a}.npz")
    data_b = np.load(FEATURE_DIR / f"features_{view_b}.npz")

    coords_a = data_a["coordinates"]
    coords_b = data_b["coordinates"]

    desc_a = data_a["descriptors"]
    desc_b = data_b["descriptors"]

    # KNN matching
    knn_matches = matcher.knnMatch(desc_a, desc_b, k=2)

    good_matches = []

    for pair in knn_matches:
        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < RATIO_THRESHOLD * n.distance:
            good_matches.append(m)

    print(f"Good matches: {len(good_matches)}")

    if len(good_matches) < 8:
        print("Not enough matches for Fundamental Matrix.")
        continue

    # Extract corresponding coordinates
    points_a = np.float32([
        coords_a[m.queryIdx] for m in good_matches
    ])

    points_b = np.float32([
        coords_b[m.trainIdx] for m in good_matches
    ])

    # Estimate Fundamental Matrix using RANSAC
    F, inlier_mask = cv2.findFundamentalMat(
        points_a,
        points_b,
        cv2.FM_RANSAC,
        RANSAC_THRESHOLD,
        CONFIDENCE,
        MAX_ITERATIONS
    )

    if F is None or inlier_mask is None:
        print("Fundamental Matrix estimation failed.")
        continue

    inlier_mask = inlier_mask.ravel().astype(bool)

    inlier_count = int(np.sum(inlier_mask))
    outlier_count = len(good_matches) - inlier_count

    inlier_ratio = (
        inlier_count / len(good_matches)
        if good_matches else 0
    )

    print(f"Inliers:      {inlier_count}")
    print(f"Outliers:     {outlier_count}")
    print(f"Inlier ratio: {inlier_ratio:.2%}")

    print("\nFundamental Matrix:")
    print(F)

    # Load original images
    image_a = cv2.imread(
        str(IMAGE_DIR / f"cereal_box_{view_a}_rgb.png")
    )

    image_b = cv2.imread(
        str(IMAGE_DIR / f"cereal_box_{view_b}_rgb.png")
    )

    # Recreate keypoints
    keypoints_a = [
        cv2.KeyPoint(float(x), float(y), 10)
        for x, y in coords_a
    ]

    keypoints_b = [
        cv2.KeyPoint(float(x), float(y), 10)
        for x, y in coords_b
    ]

    # Draw only geometrically verified matches
    visualization = cv2.drawMatches(
        image_a,
        keypoints_a,
        image_b,
        keypoints_b,
        good_matches,
        None,
        matchesMask=inlier_mask.astype(np.uint8).tolist(),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    output_path = (
        OUTPUT_DIR / f"inliers_{view_a}_{view_b}.jpg"
    )

    cv2.imwrite(str(output_path), visualization)

    # Save numerical results
    np.savez_compressed(
        OUTPUT_DIR / f"geometry_{view_a}_{view_b}.npz",
        fundamental_matrix=F,
        points_a=points_a,
        points_b=points_b,
        inlier_mask=inlier_mask
    )

    results.append({
        "pair": f"{view_a}-{view_b}",
        "matches": len(good_matches),
        "inliers": inlier_count,
        "ratio": inlier_ratio
    })

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========================================")
print(" GEOMETRIC VERIFICATION SUMMARY")
print("========================================")

for result in results:
    print(
        f"{result['pair']:>5} | "
        f"Matches: {result['matches']:3d} | "
        f"Inliers: {result['inliers']:3d} | "
        f"Ratio: {result['ratio']:.2%}"
    )

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nGeometric verification completed.")
