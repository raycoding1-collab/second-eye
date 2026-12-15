"""Prepare a neutral, metadata-free 6-image Blind Test batch comparing native-4K CG crops
(iris, limbus, tear line) against matched real macro human eye photographs.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_utils import apply_fine_grain, prepare_blind_test_batch
from prepare_review_and_blind import extract_real_control_crops


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--crops-dir", required=True, help="Directory with crop4k_iris_collarette.png, crop4k_limbus_sclera.png, crop4k_tear_meniscus.png")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--grain", type=float, default=0.010)
    args = p.parse_args()

    real_dir = os.path.join(args.out_dir, "_real_controls")
    real_crops = extract_real_control_crops(real_dir)
    raw_cg = [
        os.path.join(args.crops_dir, "crop4k_iris_collarette.png"),
        os.path.join(args.crops_dir, "crop4k_limbus_sclera.png"),
        os.path.join(args.crops_dir, "crop4k_tear_meniscus.png"),
    ]
    cg_crops = []
    if args.grain > 0.0:
        g_dir = os.path.join(args.out_dir, "_cg_grained")
        for idx, src in enumerate(raw_cg):
            dst = os.path.join(g_dir, os.path.basename(src))
            apply_fine_grain(src, dst, strength=args.grain, seed=args.seed + idx)
            cg_crops.append(dst)
    else:
        cg_crops = raw_cg

    batch_dir = os.path.join(args.out_dir, "batch")
    key = prepare_blind_test_batch(cg_crops, real_crops, batch_dir, target_size=(384, 384), seed=args.seed)
    key_path = os.path.join(args.out_dir, "_answer_key.json")
    with open(key_path, "w") as f:
        json.dump(key, f, indent=2)
    print(f"Blind batch ready in {batch_dir} (key saved to {key_path})")
    for fname, kind, src in key:
        print(f"  {fname} -> {kind} ({os.path.basename(src)})")


if __name__ == "__main__":
    main()
