"""Step 6: Assemble complete eye -> render Clay form check first, then upgraded Concept A ('The Threshold') lighting test."""
import os
import sys
import time
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble_eye import build_full_eye_scene

OUT_DIR = "/home/antigravity/raycoding1-collab/second-eye/renders/step6_assembly"
os.makedirs(OUT_DIR, exist_ok=True)


def render_clay():
    parts = build_full_eye_scene(
        concept="concept_a_threshold",
        width=768,
        height=432,
        samples=40,
        adaptive_threshold=0.025,
        min_samples=12,
        clay=True,
    )
    scene = parts["scene"]
    out = os.path.join(OUT_DIR, "step6_clay_form_768x432.png")
    scene.render.filepath = out
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"STEP6 | clay rendered in {time.time() - t0:.1f}s -> {out}", flush=True)


def render_lighting_hero(width=960, height=540, samples=96, thresh=0.018, tag="v1"):
    parts = build_full_eye_scene(
        concept="concept_a_threshold",
        width=width,
        height=height,
        samples=samples,
        adaptive_threshold=thresh,
        min_samples=20,
        clay=False,
        exposure=-0.25,
    )
    scene = parts["scene"]
    # Save .blend checkpoint so any crop or 4K render can inspect/verify exact scene
    blend_path = os.path.join(OUT_DIR, f"second_eye_hero_{tag}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    out = os.path.join(OUT_DIR, f"step6_hero_{tag}_{width}x{height}.png")
    scene.render.filepath = out
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"STEP6 | hero_{tag} rendered in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    render_clay()
    render_lighting_hero(width=960, height=540, samples=96, thresh=0.018, tag="v1")
