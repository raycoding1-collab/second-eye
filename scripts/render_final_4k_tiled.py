"""Crash-resilient, zero-seam 4K (3840x2160) master render pipeline.

Renders the full 3840x2160 linear EXR in 4 horizontal strips with 32 px OIDN overlap margins
(automatically skipping already-completed strips for instant resume), stitches them cleanly in linear float32,
then applies unified full-frame AgX + restrained optical halation + vectorized post-denoise fine film grain.
"""
import argparse
import os
import sys
import time
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble_eye import build_full_eye_scene
from apply_final_grain import apply_4k_fine_grain


def render_strip_exr(
    strip_idx: int,
    n_strips: int,
    width: int,
    height: int,
    overlap_px: int,
    concept: str,
    samples: int,
    thresh: float,
    min_samples: int,
    exposure: float,
    fstop: float,
    out_exr: str,
):
    if os.path.exists(out_exr) and os.path.getsize(out_exr) > 100_000:
        print(f"TILE4K | strip {strip_idx}/{n_strips} already exists -> skipping ({out_exr})", flush=True)
        return

    strip_h = height // n_strips
    y0_px = strip_idx * strip_h
    y1_px = height if strip_idx == n_strips - 1 else (strip_idx + 1) * strip_h

    pad_y0 = max(0, y0_px - overlap_px)
    pad_y1 = min(height, y1_px + overlap_px)

    border = (0.0, pad_y0 / height, 1.0, pad_y1 / height)
    parts = build_full_eye_scene(
        concept=concept,
        width=width,
        height=height,
        samples=samples,
        adaptive_threshold=thresh,
        min_samples=min_samples,
        use_denoising=True,
        use_compositor=False,  # Apply unified halation on the full stitched 4K linear EXR!
        exposure=exposure,
        fstop=fstop,
        border=border,
    )
    scene = parts["scene"]
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "ZIP"

    if strip_idx == 0:
        blend_path = os.path.join(os.path.dirname(out_exr), "second_eye_final_4k.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print(f"TILE4K | saved final .blend -> {blend_path}", flush=True)

    scene.render.filepath = out_exr
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t0
    print(f"TILE4K | strip {strip_idx}/{n_strips} (y={pad_y0}..{pad_y1}) done in {dt/60:.1f}m -> {out_exr}", flush=True)


def stitch_and_grade_4k(
    strip_paths,
    n_strips: int,
    width: int,
    height: int,
    overlap_px: int,
    exposure: float,
    agx_look: str,
    grain_strength: float,
    out_dir: str,
):
    """Stitch linear 32-bit float EXR strips with smooth overlap blending (zero seams), then run unified full-frame halation + AgX + fine grain."""
    accum = np.zeros((height, width, 4), dtype=np.float32)
    weight_sum = np.zeros((height, 1, 1), dtype=np.float32)
    strip_h = height // n_strips
    blend_px = max(4, overlap_px // 2)

    for idx, p in enumerate(strip_paths):
        y0_px = idx * strip_h
        y1_px = height if idx == n_strips - 1 else (idx + 1) * strip_h
        pad_y0 = max(0, y0_px - overlap_px)
        pad_y1 = min(height, y1_px + overlap_px)

        img = bpy.data.images.load(p, check_existing=False)
        sw, sh = img.size[0], img.size[1]
        buf = np.empty(sw * sh * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((sh, sw, 4))

        # Keep central band + half-overlap feather zone on interior edges (discarding outer OIDN boundary pixels)
        keep_y0 = y0_px if idx == 0 else max(pad_y0, y0_px - blend_px)
        keep_y1 = y1_px if idx == n_strips - 1 else min(pad_y1, y1_px + blend_px)
        src_start = keep_y0 - pad_y0
        actual_h = min(keep_y1 - keep_y0, sh - src_start)
        actual_w = min(width, sw)

        w = np.ones((actual_h, 1, 1), dtype=np.float32)
        if idx > 0:
            ramp_len = min(2 * blend_px, actual_h)
            t = np.linspace(0.0, 1.0, ramp_len, dtype=np.float32)
            w[:ramp_len, 0, 0] *= 0.5 - 0.5 * np.cos(np.pi * t)
        if idx < n_strips - 1:
            ramp_len = min(2 * blend_px, actual_h)
            t = np.linspace(1.0, 0.0, ramp_len, dtype=np.float32)
            w[actual_h - ramp_len :, 0, 0] *= 0.5 - 0.5 * np.cos(np.pi * t)

        accum[keep_y0 : keep_y0 + actual_h, :actual_w, :] += arr[src_start : src_start + actual_h, :actual_w, :] * w
        weight_sum[keep_y0 : keep_y0 + actual_h] += w
        bpy.data.images.remove(img)

    full_linear = accum / np.maximum(weight_sum, 1e-6)
    full_linear[:, :, 3] = 1.0

    stitched_exr = os.path.join(out_dir, "second_eye_4k_linear_stitched.exr")
    exr_img = bpy.data.images.new("Stitched4KLinear", width=width, height=height, alpha=False, float_buffer=True, is_data=True)
    exr_img.pixels.foreach_set(full_linear.ravel())
    exr_img.filepath_raw = stitched_exr
    exr_img.file_format = "OPEN_EXR"
    exr_img.save()
    print(f"TILE4K | stitched seamless 4K linear EXR -> {stitched_exr}", flush=True)

    # Now run unified full-frame restrained optical halation + AgX display transform in Blender compositor!
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("CompCam")
    cam_obj = bpy.data.objects.new("CompCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = agx_look
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.0

    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    img_node = nt.nodes.new("CompositorNodeImage")
    loaded = bpy.data.images.load(stitched_exr, check_existing=False)
    loaded.colorspace_settings.name = "Linear Rec.709"
    img_node.image = loaded

    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.inputs["Threshold"].default_value = 1.9
    glare.inputs["Smoothness"].default_value = 0.4
    glare.inputs["Strength"].default_value = 0.032
    glare.inputs["Size"].default_value = 0.50
    glare.inputs["Saturation"].default_value = 0.85
    glare.inputs["Tint"].default_value = (1.0, 0.92, 0.86, 1.0)

    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(img_node.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], comp.inputs["Image"])

    clean_png = os.path.join(out_dir, "second_eye_4k_clean.png")
    final_png = os.path.join(out_dir, "second_eye_4k_final.png")
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.filepath = clean_png

    # Single-sample dummy render triggers full-res compositor pass from Image node in ~3 seconds!
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    bpy.ops.render.render(write_still=True)
    print(f"TILE4K | graded AgX + restrained halation -> {clean_png}", flush=True)

    if grain_strength > 0.0:
        apply_4k_fine_grain(clean_png, final_png, strength=grain_strength, seed=20261215)
    else:
        import shutil
        shutil.copy2(clean_png, final_png)
    print(f"TILE4K | FINAL 4K READY -> {final_png}", flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--concept", default="concept_a_threshold")
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--height", type=int, default=2160)
    p.add_argument("--strips", type=int, default=24)
    p.add_argument("--only-strip", type=int, default=None, help="Render only this single 0-indexed strip and exit")
    p.add_argument("--stitch-only", action="store_true", help="Skip rendering and stitch/grade existing strips")
    p.add_argument("--overlap", type=int, default=32)
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--thresh", type=float, default=0.017)
    p.add_argument("--min-samples", type=int, default=20)
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--fstop", type=float, default=12.5)
    p.add_argument("--grain", type=float, default=0.011)
    p.add_argument("--out-dir", default="/home/antigravity/raycoding1-collab/second-eye/renders/final_4k")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    strip_paths = [os.path.join(args.out_dir, f"strip_{i}_of_{args.strips}.exr") for i in range(args.strips)]

    if not args.stitch_only:
        indices = [args.only_strip] if args.only_strip is not None else list(range(args.strips))
        for i in indices:
            render_strip_exr(
                strip_idx=i,
                n_strips=args.strips,
                width=args.width,
                height=args.height,
                overlap_px=args.overlap,
                concept=args.concept,
                samples=args.samples,
                thresh=args.thresh,
                min_samples=args.min_samples,
                exposure=args.exposure,
                fstop=args.fstop,
                out_exr=strip_paths[i],
            )
        if args.only_strip is not None:
            return

    stitch_and_grade_4k(
        strip_paths=strip_paths,
        n_strips=args.strips,
        width=args.width,
        height=args.height,
        overlap_px=args.overlap,
        exposure=args.exposure,
        agx_look="AgX - Medium High Contrast",
        grain_strength=args.grain,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
