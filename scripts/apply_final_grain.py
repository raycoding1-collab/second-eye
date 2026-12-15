"""Fast vectorized photographic fine film grain (applied post-denoise via NumPy so OIDN never smears fine grain).

Uses real silver-halide / full-frame macro sensor luminance weighting (peaks smoothly in midtones,
rolls off cleanly in deep shadows and clipped highlights) with subtle organic film-like micro-clump.
"""
import argparse
import os
import bpy
import numpy as np


def apply_4k_fine_grain(in_path: str, out_path: str, strength: float = 0.011, seed: int = 20261215):
    img = bpy.data.images.load(in_path, check_existing=False)
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgba = buf.reshape((h, w, 4))
    rgb = rgba[:, :, :3]

    rng = np.random.default_rng(seed)
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    # Photographic grain envelope: restrained in blacks & specular peaks, subtle crisp texture in midtones
    weight = 0.22 + 0.78 * np.clip(4.0 * lum * (1.0 - lum), 0.0, 1.0)

    # Primarily monochromatic luminance grain + tiny organic color grain (18%)
    g_mono = rng.normal(0.0, strength, size=(h, w, 1)).astype(np.float32)
    g_col = rng.normal(0.0, strength * 0.18, size=(h, w, 3)).astype(np.float32)
    # Softly couple 15% of horizontal/vertical neighbor for subtle 1.15px optical film-grain coherence
    g_mono = 0.85 * g_mono + 0.075 * np.roll(g_mono, 1, axis=1) + 0.075 * np.roll(g_mono, 1, axis=0)

    rgb_out = np.clip(rgb + (g_mono + g_col) * weight[:, :, None], 0.0, 1.0)
    rgba[:, :, :3] = rgb_out

    out_img = bpy.data.images.new("GrainedOut", width=w, height=h, alpha=False)
    out_img.pixels.foreach_set(rgba.ravel())
    out_img.filepath_raw = out_path
    out_img.file_format = "PNG"
    out_img.save()
    print(f"GRAIN_DONE | {in_path} -> {out_path} ({w}x{h}, strength={strength})", flush=True)


def main():
    import sys
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--strength", type=float, default=0.011)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    apply_4k_fine_grain(args.inp, args.out, strength=args.strength, seed=args.seed)


if __name__ == "__main__":
    main()
