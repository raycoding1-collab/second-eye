"""Step 4: Render all three distinct lighting & corneal-reflection concepts at low-res and compose a side-by-side comparison."""
import os
import sys
import time
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble_eye import build_full_eye_scene

OUT_DIR = "/home/antigravity/raycoding1-collab/second-eye/renders/step4_concepts"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    concepts = [
        ("concept_a_threshold", "A: The Threshold (Storm Doorway + Caustic + Tear Bead)"),
        ("concept_b_inverted_crown", "B: Inverted Crown (Low Hearth + Upper Caustic)"),
        ("concept_c_north_aperture", "C: North Aperture (Roof Skylight + Double Crescent)"),
    ]
    for cid, label in concepts:
        parts = build_full_eye_scene(
            concept=cid,
            width=512,
            height=288,
            samples=56,
            adaptive_threshold=0.024,
            min_samples=14,
            use_compositor=True,
        )
        scene = parts["scene"]
        out_path = os.path.join(OUT_DIR, f"{cid}_512x288.png")
        scene.render.filepath = out_path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"STEP4 | {cid} rendered in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
