"""Emergency audit for Photogrammetry3D submission.
Run from the project root: python src/18_project_audit.py
This script only inspects files; it does not modify or delete anything.
"""
from pathlib import Path
import json
import importlib.util

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR_CANDIDATES = [
    ROOT / 'datasets' / 'gso_cereal_box' / 'cereal_box' / 'rgb',
    ROOT / 'dataset' / 'images',
    ROOT / 'datasets' / 'images',
]
MASK_DIR_CANDIDATES = [
    ROOT / 'outputs' / 'masks',
    ROOT / 'outputs' / 'segmentation' / 'masks',
    ROOT / 'masks',
]
CALIBRATION_CANDIDATES = [
    ROOT / 'datasets' / 'gso_cereal_box' / 'calibration' / 'render-3dlf-lens.json',
    ROOT / 'calibration' / 'render-3dlf-lens.json',
]
OUTPUT_DIRS = [ROOT / 'outputs']


def files_in(folder, suffixes):
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in suffixes)


def module_status(name):
    return 'OK' if importlib.util.find_spec(name) else 'MISSING'


def main():
    print('\n' + '=' * 64)
    print(' PHOTOGRAMMETRY3D — EMERGENCY SUBMISSION AUDIT')
    print('=' * 64)
    print('Project root:', ROOT)

    print('\n[1] PYTHON PACKAGES')
    for name in ['cv2', 'numpy', 'open3d', 'scipy', 'matplotlib', 'PIL']:
        print(f'{name:14s}: {module_status(name)}')
    try:
        import cv2
        print('OpenCV version:', cv2.__version__)
    except Exception as e:
        print('OpenCV import error:', e)

    print('\n[2] IMAGE DATASET')
    image_dirs = [p for p in IMAGE_DIR_CANDIDATES if p.exists()]
    if not image_dirs:
        print('NO KNOWN IMAGE DIRECTORY FOUND. Top-level folders:')
        for p in ROOT.iterdir():
            if p.is_dir(): print(' -', p.relative_to(ROOT))
    for folder in image_dirs:
        imgs = files_in(folder, {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
        print(f'{folder.relative_to(ROOT)}: {len(imgs)} images')
        if imgs: print('  first:', imgs[0].name, '| last:', imgs[-1].name)

    print('\n[3] SEGMENTATION MASKS')
    for folder in MASK_DIR_CANDIDATES:
        if folder.exists():
            masks = files_in(folder, {'.png', '.jpg', '.jpeg'})
            print(f'{folder.relative_to(ROOT)}: {len(masks)} image masks/previews')
            for p in masks[:8]: print('  -', p.name)

    print('\n[4] CAMERA CALIBRATION')
    found_cal = False
    for path in CALIBRATION_CANDIDATES:
        if path.exists():
            found_cal = True
            print('Found:', path.relative_to(ROOT))
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                for k in ['calibration_width','calibration_height','fx','fy','cx','cy','k1','k2','k3','model']:
                    if k in data: print(f'  {k}: {data[k]}')
            except Exception as e:
                print('  Could not parse:', e)
    if not found_cal:
        print('Calibration JSON not found in standard locations.')

    print('\n[5] EXISTING OUTPUTS')
    for base in OUTPUT_DIRS:
        if base.exists():
            for ext in ['.ply', '.pcd', '.obj', '.stl', '.csv', '.json', '.jpg', '.png']:
                found = list(base.rglob('*' + ext))
                if found:
                    print(f'{ext}: {len(found)}')
                    for p in found[:12]:
                        try: size = p.stat().st_size
                        except OSError: size = -1
                        print(f'  {p.relative_to(ROOT)} ({size:,} bytes)')

    print('\n[6] SOURCE SCRIPTS')
    src = ROOT / 'src'
    if src.exists():
        for p in sorted(src.glob('*.py')):
            print(' -', p.name)
    else:
        print('src/ folder not found')

    print('\n' + '=' * 64)
    print('AUDIT COMPLETE — no project files were changed.')
    print('=' * 64)

if __name__ == '__main__':
    main()
