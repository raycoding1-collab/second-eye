"""Step 7 Review Loop & Blind Test helper:
  1. Extracts standardized 100% macro inspection crops from our rendered frame
     (iris fibres, pupil edge/ruff, limbus transition, lower tear meniscus, lash roots, macro skin).
  2. Extracts matched real-photo control crops (iris, limbus, tear line) from real macro reference photos.
  3. Shuffles CG + real crops into neutral metadata-free PNGs (sample_01.png..sample_06.png) for fresh vision judges.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_utils import crop_box, make_side_by_side, prepare_blind_test_batch

REF_DIR = "/home/antigravity/raycoding1-collab/second-eye/references"


def extract_real_control_crops(out_dir):
    """Extract sharp real-photo iris, limbus, and tear-line control crops from real Pexels macro photos."""
    os.makedirs(out_dir, exist_ok=True)
    # Manually verified anatomical regions on the real macro eye photos we inspected in Step 2:
    # ref_03_pexels_4127849.jpg (1600x1067): crisp blue iris fibers + lower tear meniscus + limbus
    # ref_pexels_3939256.jpg    (1600x1063): dramatic macro blue eye + limbus + lash shadows + lower tear line
    specs = [
        ("real_iris.png",    os.path.join(REF_DIR, "ref_03_pexels_4127849.jpg"), (0.08, 0.42, 0.36, 0.84)),
        ("real_limbus.png",  os.path.join(REF_DIR, "ref_pexels_3939256.jpg"),    (0.46, 0.32, 0.72, 0.71)),
        ("real_tear.png",    os.path.join(REF_DIR, "ref_03_pexels_4127849.jpg"), (0.14, 0.68, 0.48, 0.99)),
    ]
    paths = []
    for fname, src, box in specs:
        dst = os.path.join(out_dir, fname)
        crop_box(src, box, dst)
        paths.append(dst)
    return paths


def extract_cg_review_crops(render_path, out_dir):
    """Extract 6 standardized 100% review crops from our 16:9 macro eye render."""
    os.makedirs(out_dir, exist_ok=True)
    # On our 16:9 macro eye framing (iris centered, fills ~2/3 height):
    boxes = {
        "cg_iris":       (0.32, 0.25, 0.49, 0.56),   # Left lit glacial caustic iris fibres + collarette
        "cg_pupil":      (0.41, 0.34, 0.58, 0.65),   # Pupil edge + crenulated ruff + inner crypts
        "cg_limbus":     (0.55, 0.30, 0.72, 0.61),   # Right soft limbus + sclera capillaries
        "cg_tear_line":  (0.38, 0.64, 0.62, 0.94),   # Lower tear meniscus + wet waterline + micro tear bead
        "cg_lash_roots": (0.48, 0.08, 0.72, 0.38),   # Upper lid margin + staggered lash roots + lash shadows
        "cg_skin":       (0.68, 0.58, 0.96, 0.96),   # Lower-right macro skin pores, creases, oily highlights, vellus hair
    }
    out = {}
    for k, box in boxes.items():
        dst = os.path.join(out_dir, f"{k}.png")
        crop_box(render_path, box, dst)
        out[k] = dst
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", required=True)
    parser.add_argument("--round", required=True, help="e.g. round1, round2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rev_dir = f"/home/antigravity/raycoding1-collab/second-eye/reviews/{args.round}"
    cg_crops = extract_cg_review_crops(args.render, os.path.join(rev_dir, "cg_crops"))
    real_crops = extract_real_control_crops(os.path.join(rev_dir, "real_controls"))

    # Make a review contact sheet of all 6 CG crops
    make_side_by_side(
        [(cg_crops[k], k.replace("cg_", "")) for k in ["cg_iris", "cg_pupil", "cg_limbus", "cg_tear_line", "cg_lash_roots", "cg_skin"]],
        os.path.join(rev_dir, f"{args.round}_6crops_sheet.png"),
        max_height=420,
    )

    # Prepare neutral shuffled blind-test batch (3 CG: iris, limbus, tear_line + 3 REAL: iris, limbus, tear_line)
    blind_dir = os.path.join(rev_dir, "blind_batch")
    key = prepare_blind_test_batch(
        cg_crops=[cg_crops["cg_iris"], cg_crops["cg_limbus"], cg_crops["cg_tear_line"]],
        real_crops=real_crops,
        out_dir=blind_dir,
        target_size=(384, 384),
        seed=args.seed,
    )
    key_path = os.path.join(rev_dir, "blind_answer_key.json")
    with open(key_path, "w") as f:
        json.dump(key, f, indent=2)
    print(f"Prepared review crops & blind batch in {rev_dir}")
    for fname, kind, src in key:
        print(f"  {fname} -> {kind} ({os.path.basename(src)})")


if __name__ == "__main__":
    main()
