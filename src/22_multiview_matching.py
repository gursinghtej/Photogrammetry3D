
from pathlib import Path
import cv2
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "outputs" / "all_view_features"
IMAGE_DIR = ROOT / "datasets" / "gso_cereal_box" / "cereal_box" / "rgb"

OUT_DIR = ROOT / "outputs" / "multiview_matching"
VIS_DIR = OUT_DIR / "visualizations"

OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

RATIO_THRESHOLD = 0.75
FUNDAMENTAL_THRESHOLD = 1.5

matcher = cv2.BFMatcher(cv2.NORM_L2)


def load_features(view):
    path = FEATURE_DIR / f"features_{view}.npz"

    data = np.load(path)

    keypoints = data["keypoints"]
    descriptors = data["descriptors"]

    return keypoints, descriptors


def ratio_matches(desc1, desc2):
    if len(desc1) < 2 or len(desc2) < 2:
        return []

    forward = matcher.knnMatch(desc1, desc2, k=2)
    reverse = matcher.knnMatch(desc2, desc1, k=2)

    good_forward = {}

    for candidates in forward:
        if len(candidates) < 2:
            continue

        first, second = candidates

        if first.distance < RATIO_THRESHOLD * second.distance:
            good_forward[first.queryIdx] = first.trainIdx

    good_reverse = {}

    for candidates in reverse:
        if len(candidates) < 2:
            continue

        first, second = candidates

        if first.distance < RATIO_THRESHOLD * second.distance:
            good_reverse[first.queryIdx] = first.trainIdx

    mutual = []

    for query_idx, train_idx in good_forward.items():

        if good_reverse.get(train_idx) == query_idx:

            mutual.append(
                cv2.DMatch(
                    _queryIdx=query_idx,
                    _trainIdx=train_idx,
                    _imgIdx=0,
                    _distance=float(
                        np.linalg.norm(
                            desc1[query_idx] - desc2[train_idx]
                        )
                    )
                )
            )

    return mutual


def verify_geometry(kp1, kp2, matches):

    if len(matches) < 8:
        return None, None, 0, 0, None, None

    points1 = np.float32(
        [kp1[m.queryIdx, :2] for m in matches]
    )

    points2 = np.float32(
        [kp2[m.trainIdx, :2] for m in matches]
    )

    F, f_mask = cv2.findFundamentalMat(
        points1,
        points2,
        cv2.FM_RANSAC,
        FUNDAMENTAL_THRESHOLD,
        0.999
    )

    H, h_mask = cv2.findHomography(
        points1,
        points2,
        cv2.RANSAC,
        3.0
    )

    if F is None or f_mask is None:
        f_inliers = 0
        f_mask = None
    else:
        f_inliers = int(np.count_nonzero(f_mask))

    if H is None or h_mask is None:
        h_inliers = 0
        h_mask = None
    else:
        h_inliers = int(np.count_nonzero(h_mask))

    return (
        F, H,
        f_inliers,
        h_inliers,
        f_mask,
        h_mask
    )


def save_visualization(view1, view2, matches, mask):

    image1 = cv2.imread(
        str(IMAGE_DIR / f"cereal_box_{view1}_rgb.png")
    )

    image2 = cv2.imread(
        str(IMAGE_DIR / f"cereal_box_{view2}_rgb.png")
    )

    if image1 is None or image2 is None:
        return

    kp1, _ = load_features(view1)
    kp2, _ = load_features(view2)

    cv_kp1 = [
        cv2.KeyPoint(
            float(kp[0]),
            float(kp[1]),
            float(kp[2])
        )
        for kp in kp1
    ]

    cv_kp2 = [
        cv2.KeyPoint(
            float(kp[0]),
            float(kp[1]),
            float(kp[2])
        )
        for kp in kp2
    ]

    if mask is not None:
        selected = [
            match
            for match, keep in zip(matches, mask.ravel())
            if keep
        ]
    else:
        selected = matches

    # Limit drawing to keep visualizations readable.
    selected = selected[:100]

    output = cv2.drawMatches(
        image1,
        cv_kp1,
        image2,
        cv_kp2,
        selected,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imwrite(
        str(VIS_DIR / f"pair_{view1:02d}_{view2:02d}.jpg"),
        output,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )


def main():

    print("=" * 65)
    print("PHOTOGRAMMETRY3D - ADJACENT MULTI-VIEW MATCHING")
    print("=" * 65)

    results = []

    for view in range(71):

        next_view = view + 1

        kp1, desc1 = load_features(view)
        kp2, desc2 = load_features(next_view)

        matches = ratio_matches(desc1, desc2)

        F, H, f_count, h_count, f_mask, h_mask = (
            verify_geometry(kp1, kp2, matches)
        )

        ratio = (
            f_count / len(matches) * 100
            if matches else 0
        )

        planar_warning = (
            h_count >= f_count * 0.90
            and h_count >= 10
        )

        result = {
            "view1": view,
            "view2": next_view,
            "features1": len(kp1),
            "features2": len(kp2),
            "mutual_matches": len(matches),
            "fundamental_inliers": f_count,
            "homography_inliers": h_count,
            "fundamental_inlier_ratio": round(ratio, 2),
            "possible_planar_degeneracy": bool(planar_warning)
        }

        results.append(result)

        print(
            f"{view:02d} -> {next_view:02d} | "
            f"Matches: {len(matches):4d} | "
            f"F inliers: {f_count:4d} | "
            f"H inliers: {h_count:4d} | "
            f"Ratio: {ratio:6.2f}%"
        )

        # Save F-inlier visualization.
        if len(matches) >= 8:
            save_visualization(
                view,
                next_view,
                matches,
                f_mask
            )

        # Save raw correspondences.
        np.savez_compressed(
            OUT_DIR / f"matches_{view:02d}_{next_view:02d}.npz",
            query_indices=np.array(
                [m.queryIdx for m in matches],
                dtype=np.int32
            ),
            train_indices=np.array(
                [m.trainIdx for m in matches],
                dtype=np.int32
            ),
            fundamental_mask=(
                f_mask.ravel()
                if f_mask is not None
                else np.zeros(len(matches), dtype=np.uint8)
            )
        )

    # Summary
    total_matches = sum(
        r["mutual_matches"] for r in results
    )

    total_inliers = sum(
        r["fundamental_inliers"] for r in results
    )

    valid_pairs = sum(
        r["fundamental_inliers"] >= 8 for r in results
    )

    report = {
        "dataset_views": 72,
        "adjacent_pairs": len(results),
        "total_mutual_matches": total_matches,
        "total_fundamental_inliers": total_inliers,
        "pairs_with_at_least_8_inliers": valid_pairs,
        "possible_planar_pairs": sum(
            r["possible_planar_degeneracy"] for r in results
        ),
        "pairs": results
    }

    report_path = OUT_DIR / "matching_report.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 65)
    print("MULTI-VIEW MATCHING COMPLETED")
    print("=" * 65)

    print("Adjacent pairs:", len(results))
    print("Total mutual matches:", total_matches)
    print("Total F inliers:", total_inliers)
    print("Valid pairs:", valid_pairs)
    print(
        "Possible planar pairs:",
        report["possible_planar_pairs"]
    )

    print("\nOutputs:", OUT_DIR)


if __name__ == "__main__":
    main()
