
import cv2
import numpy as np
import os

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_DIR = "datasets/gso_cereal_box/cereal_box/rgb"
MASK_DIR = "outputs/masks"
PREVIEW_DIR = "outputs/mask_previews"

TEST_VIEWS = [0, 10, 40, 55]

DISPLAY_WIDTH = 1000
INITIAL_BRUSH_SIZE = 8
GRABCUT_ITERATIONS = 5

os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)


# --------------------------------------------------
# GLOBAL INTERACTION STATE
# --------------------------------------------------

state = {
    "drawing": False,
    "mode": "foreground",
    "brush_size": INITIAL_BRUSH_SIZE,
    "strokes": [],
    "current_stroke": [],
    "mask": None,
    "result": None,
    "grabcut_done": False
}


# --------------------------------------------------
# DRAWING FUNCTIONS
# --------------------------------------------------

def redraw_labels(shape):
    """Rebuild the GrabCut labels from saved strokes."""

    labels = np.full(
        shape,
        cv2.GC_PR_BGD,
        dtype=np.uint8
    )

    for stroke in state["strokes"]:
        label = stroke["label"]
        points = stroke["points"]
        radius = stroke["radius"]

        for point in points:
            cv2.circle(
                labels,
                point,
                radius,
                label,
                -1
            )

    state["mask"] = labels


def mouse_callback(event, x, y, flags, param):
    """Handle mouse drawing."""

    if event == cv2.EVENT_LBUTTONDOWN:
        state["drawing"] = True
        state["current_stroke"] = [(x, y)]

    elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
        state["current_stroke"].append((x, y))

    elif event == cv2.EVENT_LBUTTONUP and state["drawing"]:
        state["drawing"] = False
        state["current_stroke"].append((x, y))

        label = (
            cv2.GC_FGD
            if state["mode"] == "foreground"
            else cv2.GC_BGD
        )

        state["strokes"].append({
            "label": label,
            "points": state["current_stroke"].copy(),
            "radius": state["brush_size"]
        })

        state["current_stroke"] = []

        # Rebuild mask after adding stroke
        redraw_labels(param["shape"])

        # New markings require GrabCut again
        state["grabcut_done"] = False
        state["result"] = None


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def make_display(image, labels, result):
    display = image.copy()

    # Show definite foreground strokes in green
    if labels is not None:
        foreground = labels == cv2.GC_FGD
        background = labels == cv2.GC_BGD

        display[foreground] = (
            0.45 * display[foreground] +
            0.55 * np.array([0, 255, 0])
        ).astype(np.uint8)

        display[background] = (
            0.45 * display[background] +
            0.55 * np.array([0, 0, 255])
        ).astype(np.uint8)

    # Show GrabCut result with a green overlay
    if result is not None:
        foreground = result > 0

        green = np.zeros_like(image)
        green[:] = (0, 255, 0)

        blended = cv2.addWeighted(
            image, 0.55,
            green, 0.45,
            0
        )

        display[foreground] = blended[foreground]

    return display


def draw_instructions(display):
    lines = [
        "F: Foreground brush | B: Background brush",
        "G: Run GrabCut | U: Undo | C: Clear strokes",
        "+/-: Brush size | S: Save | N: Next | Q: Quit"
    ]

    y = 25

    for line in lines:
        cv2.putText(
            display,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3
        )

        cv2.putText(
            display,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        y += 25

    mode_text = (
        f"MODE: {state['mode'].upper()} | "
        f"BRUSH: {state['brush_size']}"
    )

    cv2.putText(
        display,
        mode_text,
        (10, y + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    return display


# --------------------------------------------------
# PROCESS EACH VIEW
# --------------------------------------------------

for view in TEST_VIEWS:

    print(f"\nProcessing view {view}")

    filename = f"cereal_box_{view}_rgb.png"
    image_path = os.path.join(IMAGE_DIR, filename)

    original = cv2.imread(image_path)

    if original is None:
        print("Could not load:", filename)
        continue

    original_h, original_w = original.shape[:2]

    # Resize for interactive display and segmentation
    scale = DISPLAY_WIDTH / original_w
    display_h = int(original_h * scale)

    image = cv2.resize(
        original,
        (DISPLAY_WIDTH, display_h),
        interpolation=cv2.INTER_AREA
    )

    # Reset state for each image
    state["drawing"] = False
    state["mode"] = "foreground"
    state["brush_size"] = INITIAL_BRUSH_SIZE
    state["strokes"] = []
    state["current_stroke"] = []
    state["result"] = None
    state["grabcut_done"] = False

    state["mask"] = np.full(
        image.shape[:2],
        cv2.GC_PR_BGD,
        dtype=np.uint8
    )

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    window = f"Interactive Segmentation - View {view}"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, DISPLAY_WIDTH, display_h)

    callback_data = {"shape": image.shape[:2]}

    cv2.setMouseCallback(
        window,
        mouse_callback,
        callback_data
    )

    print("\nCONTROLS")
    print("F = foreground (paint the cereal box)")
    print("B = background (paint platform/background)")
    print("G = run GrabCut")
    print("U = undo last stroke")
    print("C = clear strokes")
    print("+/- = change brush size")
    print("S = save mask and preview")
    print("N = next image")
    print("Q = quit")

    while True:

        # Build visualization
        display = make_display(
            image,
            state["mask"],
            state["result"]
        )

        # Show currently drawn stroke
        if state["drawing"]:
            color = (
                (0, 255, 0)
                if state["mode"] == "foreground"
                else (0, 0, 255)
            )

            for point in state["current_stroke"]:
                cv2.circle(
                    display,
                    point,
                    state["brush_size"],
                    color,
                    -1
                )

        display = draw_instructions(display)

        cv2.imshow(window, display)

        key = cv2.waitKey(20) & 0xFF

        # Switch to foreground
        if key == ord("f"):
            state["mode"] = "foreground"

        # Switch to background
        elif key == ord("b"):
            state["mode"] = "background"

        # Run GrabCut
        elif key == ord("g"):

            foreground_pixels = np.count_nonzero(
                state["mask"] == cv2.GC_FGD
            )

            background_pixels = np.count_nonzero(
                state["mask"] == cv2.GC_BGD
            )

            if foreground_pixels == 0 or background_pixels == 0:
                print(
                    "Mark both foreground and background "
                    "before running GrabCut."
                )
                continue

            print("Running GrabCut...")

            mode = (
                cv2.GC_INIT_WITH_MASK
                if state["grabcut_done"]
                else cv2.GC_INIT_WITH_MASK
            )

            cv2.grabCut(
                image,
                state["mask"],
                None,
                bg_model,
                fg_model,
                GRABCUT_ITERATIONS,
                mode
            )

            state["grabcut_done"] = True

            state["result"] = np.where(
                (state["mask"] == cv2.GC_FGD) |
                (state["mask"] == cv2.GC_PR_FGD),
                255,
                0
            ).astype(np.uint8)

            print("GrabCut completed.")

        # Undo last stroke
        elif key == ord("u"):

            if state["strokes"]:
                state["strokes"].pop()

                redraw_labels(image.shape[:2])

                state["result"] = None
                state["grabcut_done"] = False

                print("Last stroke undone.")

        # Clear all strokes
        elif key == ord("c"):

            state["strokes"] = []

            state["mask"] = np.full(
                image.shape[:2],
                cv2.GC_PR_BGD,
                dtype=np.uint8
            )

            state["result"] = None
            state["grabcut_done"] = False

            print("All strokes cleared.")

        # Increase brush size
        elif key in (ord("+"), ord("=")):

            state["brush_size"] = min(
                40,
                state["brush_size"] + 2
            )

        # Decrease brush size
        elif key in (ord("-"), ord("_")):

            state["brush_size"] = max(
                2,
                state["brush_size"] - 2
            )

        # Save result
        elif key == ord("s"):

            if state["result"] is None:
                print("Run GrabCut first by pressing G.")
                continue

            # Convert mask to original resolution
            final_mask = cv2.resize(
                state["result"],
                (original_w, original_h),
                interpolation=cv2.INTER_NEAREST
            )

            mask_path = os.path.join(
                MASK_DIR,
                f"mask_{view}.png"
            )

            cv2.imwrite(mask_path, final_mask)

            # Create overlay on original image
            green = np.zeros_like(original)
            green[:] = (0, 255, 0)

            blended = cv2.addWeighted(
                original, 0.55,
                green, 0.45,
                0
            )

            overlay = original.copy()

            foreground = final_mask > 0
            overlay[foreground] = blended[foreground]

            preview = np.hstack((original, overlay))

            preview_path = os.path.join(
                PREVIEW_DIR,
                f"preview_{view}.jpg"
            )

            cv2.imwrite(preview_path, preview)

            print("Saved:", mask_path)
            print("Saved:", preview_path)

        # Next image
        elif key == ord("n"):
            print("Moving to next view.")
            break

        # Quit
        elif key == ord("q") or key == 27:
            print("Exiting.")
            cv2.destroyAllWindows()
            raise SystemExit

    cv2.destroyAllWindows()


print("\nInteractive segmentation session completed.")
