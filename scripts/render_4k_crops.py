"""Render true native-4K (3840x2160) 100% pixel crops via Cycles render borders for Step 7 inspection,
OIDN smearing checks, Blind Test batches, and exact 4K render time calibration.
"""
import argparse
import os
import sys
import time
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble_eye import build_full_eye_scene

# Exact normalized render borders (min_x, min_y, max_x, max_y) in Blender bottom-up coordinates
# Each box is 512x512 native pixels on a 3840x2160 4K canvas (dx = 512/3840 = 0.1333, dy = 512/2160 = 0.2370)
CROPS_4K = {
    "iris_collarette": (0.335, 0.370, 0.4683, 0.6070),  # Left blazing glacial caustic iris fibres + collarette + pupil edge
    "limbus_sclera":   (0.575, 0.380, 0.7083, 0.6170),  # Soft feathered limbus + multi-depth sclera capillaries + corneal edge
    "tear_meniscus":   (0.420, 0.125, 0.5533, 0.3620),  # Lower tear meniscus + wet waterline + micro tear bead + lower lash roots
    "skin_lashes":     (0.560, 0.640, 0.6933, 0.8770),  # Upper lid margin + staggered lash roots + macro skin creases & pores
}


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--concept", default="concept_a_threshold")
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--thresh", type=float, default=0.015)
    p.add_argument("--exposure", type=float, default=-0.25)
    p.add_argument("--crops", nargs="+", default=list(CROPS_4K.keys()))
    p.add_argument("--no-denoise", action="store_true")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    total_t = 0.0
    total_mp = 0.0

    for cname in args.crops:
        if cname not in CROPS_4K:
            raise ValueError(f"Unknown crop {cname}")
        border = CROPS_4K[cname]
        parts = build_full_eye_scene(
            concept=args.concept,
            width=3840,
            height=2160,
            samples=args.samples,
            adaptive_threshold=args.thresh,
            min_samples=24,
            use_denoising=(not args.no_denoise),
            exposure=args.exposure,
            border=border,
        )
        scene = parts["scene"]
        suffix = "_raw" if args.no_denoise else ""
        out_path = os.path.join(args.out_dir, f"crop4k_{cname}{suffix}.png")
        scene.render.filepath = out_path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        dt = time.time() - t0
        mp = (512 * 512) / 1e6
        total_t += dt
        total_mp += mp
        print(f"CROP4K | {cname}{suffix}: 512x512 native-4K @s={args.samples} -> {dt:.1f}s ({dt/mp:.0f}s/MP)", flush=True)

    if total_mp > 0:
        est_4k_sec = (total_t / total_mp) * ((3840 * 2160) / 1e6)
        print(f"EST_FULL_4K | avg {total_t/total_mp:.0f}s/MP -> full 3840x2160 @s={args.samples}, thresh={args.thresh}: ~{est_4k_sec/60:.1f} min ({est_4k_sec/3600:.2f} h)", flush=True)


if __name__ == "__main__":
    main()
