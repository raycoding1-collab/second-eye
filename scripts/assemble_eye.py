"""Master modular scene assembler for Second Eye.

Assembles all anatomical modules (Iris, Cornea, Sclera, Lids & Macro Skin, Tear Meniscus, Caruncle, Lashes & Vellus Hair),
applies a chosen Step 4 lighting/reflection concept, optional clay override, 100 mm macro camera, AgX + OIDN + restrained halation,
and supports full-frame renders, native-4K-pixel border crops, and .blend checkpoint saving.
"""
import argparse
import os
import sys
import time
import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from constants import CAMERA_DEFAULT_DISTANCE, IRIS_BASE_Z, MASTER_SEED
from render_utils import (
    configure_cycles_render,
    create_macro_camera,
    setup_restrained_compositor,
)
from build_iris import build_iris
from build_cornea import build_cornea
from build_sclera import build_sclera
from build_lids_and_skin import build_lids_and_skin
from build_lashes import build_lashes_and_vellus
from build_lighting_concepts import (
    setup_concept_a_threshold,
    setup_concept_b_inverted_crown,
    setup_concept_c_north_aperture,
)


CONCEPT_BUILDERS = {
    "concept_a_threshold": setup_concept_a_threshold,
    "concept_b_inverted_crown": setup_concept_b_inverted_crown,
    "concept_c_north_aperture": setup_concept_c_north_aperture,
}


def apply_clay_override(scene):
    """Apply matte neutral clay shader across all non-light geometry (hiding refractive cornea/tear shells so form reads clearly)."""
    clay_mat = bpy.data.materials.new("ClayFormMat")
    clay_mat.use_nodes = True
    bsdf = clay_mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.42, 0.42, 0.44, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.65
    bsdf.inputs["Specular IOR Level"].default_value = 0.25

    for obj in scene.objects:
        if obj.name in ("CorneaDome", "LimbusVeil", "TearMeniscus", "MicroTearBead"):
            obj.hide_render = True
        elif obj.type in ("MESH", "CURVES"):
            obj.data.materials.clear()
            obj.data.materials.append(clay_mat)


def build_full_eye_scene(
    concept: str = "concept_a_threshold",
    width: int = 960,
    height: int = 540,
    samples: int = 128,
    adaptive_threshold: float = 0.015,
    min_samples: int = 24,
    use_denoising: bool = True,
    use_compositor: bool = True,
    clay: bool = False,
    cam_distance: float = CAMERA_DEFAULT_DISTANCE,
    cam_offset=(0.0, -0.0003),
    fstop: float = 15.0,
    exposure: float = 0.0,
    agx_look: str = "AgX - Medium High Contrast",
    color_depth: str = "8",
    seed: int = MASTER_SEED,
    border=None,
):
    """Build complete assembled human eye scene and configure Cycles render."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    configure_cycles_render(
        scene,
        width=width,
        height=height,
        samples=samples,
        adaptive_threshold=adaptive_threshold,
        min_samples=min_samples,
        use_denoising=use_denoising,
        seed=seed,
        agx_look=agx_look,
        exposure=exposure,
        color_depth=color_depth,
    )

    # Build all anatomical modules in order
    iris_parts = build_iris(scene, seed=seed)
    cornea_parts = build_cornea(scene)
    sclera_parts = build_sclera(scene, seed=seed + 101)
    lids_parts = build_lids_and_skin(scene, seed=seed + 202)
    lashes_parts = build_lashes_and_vellus(scene, skin_obj=lids_parts["lids_skin"], seed=seed + 303)

    # Apply lighting & corneal reflection concept
    if concept not in CONCEPT_BUILDERS:
        raise ValueError(f"Unknown concept {concept!r}; choose from {list(CONCEPT_BUILDERS)}")
    light_parts = CONCEPT_BUILDERS[concept](scene)

    # 100 mm macro camera on full frame:
    # Extreme macro framing: iris fills ~68-70% (~2/3) of frame height so pinched outer corner drops cleanly off-edge,
    # keeping lids/lashes/skin softly framing the edges while the viewer feels locked in an intimate, unblinking gaze!
    dist_hero = min(cam_distance, 0.0685)
    cam_loc = (cam_offset[0] - 0.0112, cam_offset[1] + 0.0016, dist_hero)
    cam_tgt = (cam_offset[0] + 0.0005, cam_offset[1] - 0.0004, IRIS_BASE_Z + 0.00020)
    # Focus distance locked cleanly on virtual iris image plane (~0.35 mm ahead of physical iris due to 1.376 refraction!)
    focus_d = (Vector(cam_tgt) - Vector(cam_loc)).length - 0.00035
    cam = create_macro_camera(
        scene,
        location=cam_loc,
        target=cam_tgt,
        use_dof=(not clay),
        focus_distance=focus_d,
        fstop=fstop,
    )

    if use_compositor and not clay:
        setup_restrained_compositor(scene, halation_strength=0.035, halation_threshold=1.9, halation_size=0.50)

    if clay:
        apply_clay_override(scene)
        # Boost key slightly for clean neutral clay form reading
        scene.view_settings.exposure = 0.6

    # Optional native-resolution render border crop (e.g., 512x512 native 4K crop!)
    if border is not None:
        bx0, by0, bx1, by1 = border
        scene.render.use_border = True
        scene.render.use_crop_to_border = True
        scene.render.border_min_x = bx0
        scene.render.border_min_y = by0
        scene.render.border_max_x = bx1
        scene.render.border_max_y = by1

    return {
        "scene": scene,
        "camera": cam,
        "iris": iris_parts,
        "cornea": cornea_parts,
        "sclera": sclera_parts,
        "lids": lids_parts,
        "lashes": lashes_parts,
        "lighting": light_parts,
    }


def main():
    # Parse args after '--'
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--concept", default="concept_a_threshold")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--thresh", type=float, default=0.018)
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument("--exposure", type=float, default=0.0)
    parser.add_argument("--fstop", type=float, default=11.0)
    parser.add_argument("--color-depth", default="8")
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--clay", action="store_true")
    parser.add_argument("--border", nargs=4, type=float, default=None, help="min_x min_y max_x max_y in [0,1]")
    parser.add_argument("--out", required=True)
    parser.add_argument("--save-blend", default=None)
    args = parser.parse_args(argv)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    parts = build_full_eye_scene(
        concept=args.concept,
        width=args.width,
        height=args.height,
        samples=args.samples,
        adaptive_threshold=args.thresh,
        min_samples=args.min_samples,
        use_denoising=(not args.no_denoise),
        clay=args.clay,
        exposure=args.exposure,
        fstop=args.fstop,
        color_depth=args.color_depth,
        border=tuple(args.border) if args.border else None,
    )
    scene = parts["scene"]
    if args.save_blend:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_blend)), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=args.save_blend)
        print(f"SAVED_BLEND | {args.save_blend}", flush=True)

    scene.render.filepath = args.out
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t0
    print(f"RENDER_DONE | {args.out} ({args.width}x{args.height}, s={args.samples}, clay={args.clay}) in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
