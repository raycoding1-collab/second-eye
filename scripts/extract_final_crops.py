"""Extract 100% pixel inspection crops (iris, pupil, limbus, tear line, lash roots, skin) from any rendered frame."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_utils import crop_box, make_side_by_side


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    # 6 key macro inspection boxes (top-down normalized PIL coords!)
    boxes = [
        ("iris_fibres", (0.31, 0.30, 0.48, 0.62)),
        ("pupil_edge",  (0.41, 0.34, 0.59, 0.66)),
        ("limbus",      (0.56, 0.32, 0.74, 0.64)),
        ("tear_line",   (0.38, 0.64, 0.62, 0.94)),
        ("lash_roots",  (0.46, 0.08, 0.72, 0.38)),
        ("skin_pores",  (0.66, 0.56, 0.96, 0.94)),
    ]
    pairs = []
    for name, box in boxes:
        out_p = os.path.join(args.out_dir, f"crop_{name}.png")
        crop_box(args.image, box, out_p)
        pairs.append((out_p, name))
    sheet = os.path.join(args.out_dir, "all_6_crops_100pct_sheet.png")
    make_side_by_side(pairs, sheet, max_height=512)
    print(f"Extracted 6 inspection crops + sheet -> {sheet}")


if __name__ == "__main__":
    main()
