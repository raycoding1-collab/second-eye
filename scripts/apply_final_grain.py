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

    # 1. Microscopic 0.35 px lateral lens chromatic dispersion
    r_shift = 0.65 * rgb[:, :, 0] + 0.35 * np.roll(rgb[:, :, 0], 1, axis=1)
    b_shift = 0.65 * rgb[:, :, 2] + 0.35 * np.roll(rgb[:, :, 2], -1, axis=1)
    rgb = np.stack([r_shift, rgb[:, :, 1], b_shift], axis=-1)

    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    w_luma = (0.58 + 0.58 * (1.0 - lum)) * (1.0 - 0.55 * (lum ** 2))
    sig = strength * w_luma

    g_mono = rng.normal(0.0, 0.82, size=(h, w, 1)).astype(np.float32) * sig[:, :, None]
    g_mono = 0.86 * g_mono + 0.07 * np.roll(g_mono, 1, axis=1) + 0.07 * np.roll(g_mono, 1, axis=0)

    # 2x2 Bayer-demosaiced shadow chroma read noise
    ch_h, ch_w = max(1, (h + 1) // 2), max(1, (w + 1) // 2)
    c_coarse = rng.normal(0.0, 1.0, size=(ch_h, ch_w, 3)).astype(np.float32)
    c_coarse = np.repeat(np.repeat(c_coarse, 2, axis=0), 2, axis=1)[:h, :w, :]
    c_coarse = 0.60 * c_coarse + 0.20 * np.roll(c_coarse, 1, axis=1) + 0.20 * np.roll(c_coarse, 1, axis=0)
    c_fine = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32)

    shadow_chroma = (0.30 + 0.42 * ((1.0 - lum) ** 1.6))[:, :, None] * sig[:, :, None]
    c_scale = np.array([1.05, 0.55, 1.25], dtype=np.float32)[None, None, :]
    g_col = (0.55 * c_coarse + 0.45 * c_fine) * shadow_chroma * c_scale

    rgb_out = np.clip(rgb + g_mono + g_col, 0.0, 1.0)
    rgba[:, :, :3] = rgb_out

    out_img = bpy.data.images.new("GrainedOut", width=w, height=h, alpha=False, is_data=True)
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
