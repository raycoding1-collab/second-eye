"""Step 5 isolated component verification: test Sclera (multi-depth capillaries + SSS) and Lids+TearLine+Lashes+Skin independently."""
import math
import os
import sys
import time
import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from constants import CAMERA_DEFAULT_DISTANCE, IRIS_BASE_Z, MASTER_SEED
from render_utils import configure_cycles_render, create_macro_camera
from build_sclera import build_sclera
from build_lids_and_skin import build_lids_and_skin
from build_lashes import build_lashes_and_vellus

OUT_DIR = "/home/antigravity/raycoding1-collab/second-eye/renders/step5_components"
os.makedirs(OUT_DIR, exist_ok=True)


def _add_test_key(scene, loc=(0.14, 0.04, 0.075), energy=22.0):
    world = bpy.data.worlds.new("Step5World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.02, 0.025, 0.035, 1.0)
    bg.inputs["Strength"].default_value = 0.6

    ld = bpy.data.lights.new("TestKey", type="SPOT")
    ld.energy = energy
    ld.color = (1.0, 0.88, 0.74)
    ld.shadow_soft_size = 0.018
    ld.spot_size = math.radians(42)
    ld.spot_blend = 0.4
    obj = bpy.data.objects.new("TestKey", ld)
    scene.collection.objects.link(obj)
    obj.location = Vector(loc)
    obj.rotation_euler = (Vector((0, 0, 0)) - obj.location).to_track_quat("-Z", "Y").to_euler()


def test_sclera_alone():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles_render(scene, width=640, height=360, samples=48, adaptive_threshold=0.025, min_samples=12)
    _add_test_key(scene, loc=(0.12, 0.03, 0.08), energy=14.0)
    build_sclera(scene, seed=MASTER_SEED + 101)
    # Slightly rotated side-on macro view to inspect horizontal capillaries, warm corner flush, and wet coat!
    create_macro_camera(scene, location=(0.012, -0.002, 0.068), target=(0.004, 0.0, -0.001), use_dof=False)
    out = os.path.join(OUT_DIR, "step5_sclera_alone_640x360.png")
    scene.render.filepath = out
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"STEP5 | sclera_alone rendered in {time.time() - t0:.1f}s -> {out}", flush=True)


def test_lids_lashes_skin_alone():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles_render(scene, width=640, height=360, samples=56, adaptive_threshold=0.022, min_samples=16)
    _add_test_key(scene, loc=(0.14, 0.04, 0.068), energy=22.0)
    # Add dark matte eyeball proxy solely so tear meniscus and lid margins sit against a clean dark backdrop
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.012, location=(0.0, 0.0, -0.010478))
    proxy = bpy.context.active_object
    pmat = bpy.data.materials.new("DarkEyeballProxy")
    pmat.use_nodes = True
    pmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.04, 0.05, 0.06, 1.0)
    pmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.05
    proxy.data.materials.append(pmat)

    lids = build_lids_and_skin(scene, seed=MASTER_SEED + 202)
    build_lashes_and_vellus(scene, skin_obj=lids["lids_skin"], seed=MASTER_SEED + 303)
    create_macro_camera(
        scene,
        location=(-0.002, -0.001, CAMERA_DEFAULT_DISTANCE),
        target=(0.0, -0.0005, 0.0),
        use_dof=True,
        focus_distance=CAMERA_DEFAULT_DISTANCE - 0.001,
        fstop=11.0,
    )
    out = os.path.join(OUT_DIR, "step5_lids_lashes_skin_640x360.png")
    scene.render.filepath = out
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"STEP5 | lids_lashes_skin rendered in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    test_sclera_alone()
    test_lids_lashes_skin_alone()
