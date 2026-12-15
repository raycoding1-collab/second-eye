"""Step 9: Final 4K (3840x2160) master render pipeline for Second Eye.

Renders full 3840x2160 Cycles CPU (AgX, OIDN RGB_ALBEDO_NORMAL ACCURATE, adaptive sampling, restrained optical halation),
saves both clean denoised 4K master PNG + final fine-grained 4K deliverable PNG + final .blend scene archive.
"""
import argparse
import os
import sys
import time
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble_eye import build_full_eye_scene
from apply_final_grain import apply_4k_fine_grain


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--concept", default="concept_a_threshold")
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--height", type=int, default=2160)
    p.add_argument("--samples", type=int, default=160)
    p.add_argument("--thresh", type=float, default=0.015)
    p.add_argument("--min-samples", type=int, default=28)
    p.add_argument("--exposure", type=float, default=-0.25)
    p.add_argument("--fstop", type=float, default=11.0)
    p.add_argument("--grain", type=float, default=0.009)
    p.add_argument("--out-dir", default="/home/antigravity/raycoding1-collab/second-eye/renders/final_4k")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    parts = build_full_eye_scene(
        concept=args.concept,
        width=args.width,
        height=args.height,
        samples=args.samples,
        adaptive_threshold=args.thresh,
        min_samples=args.min_samples,
        use_denoising=True,
        use_compositor=True,
        exposure=args.exposure,
        fstop=args.fstop,
        color_depth="8",
    )
    scene = parts["scene"]

    blend_path = os.path.join(args.out_dir, "second_eye_final_4k.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"FINAL4K | saved blend -> {blend_path}", flush=True)

    clean_path = os.path.join(args.out_dir, "second_eye_4k_clean.png")
    final_path = os.path.join(args.out_dir, "second_eye_4k_final.png")
    scene.render.filepath = clean_path

    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t0
    print(f"FINAL4K | rendered {args.width}x{args.height} @s={args.samples}, thresh={args.thresh} in {dt/60:.1f} min -> {clean_path}", flush=True)

    if args.grain > 0.0:
        apply_4k_fine_grain(clean_path, final_path, strength=args.grain, seed=20261215)
    else:
        import shutil
        shutil.copy2(clean_path, final_path)
    print(f"FINAL4K | deliverable ready -> {final_path}", flush=True)


if __name__ == "__main__":
    main()
