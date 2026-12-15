"""Step 3 isolated verification: test Iris alone, Cornea alone, and Iris + Cornea with MNEE refractive caustics."""
import math
import os
import sys
import time
import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from constants import CORNEA_APEX_Z, IRIS_BASE_Z, MASTER_SEED
from render_utils import configure_cycles_render, create_macro_camera
from build_iris import build_iris
from build_cornea import build_cornea

OUT_DIR = "/home/antigravity/raycoding1-collab/second-eye/renders/step3_iris_cornea"
os.makedirs(OUT_DIR, exist_ok=True)


def _setup_dark_world(scene):
    world = bpy.data.worlds.new("Step3World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.004, 0.006, 0.010, 1.0)
    bg.inputs["Strength"].default_value = 0.4


def _add_raking_key_light(scene, energy=30.0, loc=(0.13, 0.035, 0.052), size=0.018):
    ld = bpy.data.lights.new("RakingKey", type="SPOT")
    ld.energy = energy
    ld.color = (1.0, 0.93, 0.84)
    ld.shadow_soft_size = size
    ld.spot_size = math.radians(38)
    ld.spot_blend = 0.35
    ld.cycles.is_caustics_light = True
    obj = bpy.data.objects.new("RakingKey", ld)
    scene.collection.objects.link(obj)
    obj.location = Vector(loc)
    obj.rotation_euler = (Vector((0, 0, 0)) - obj.location).to_track_quat("-Z", "Y").to_euler()
    return obj


def _add_reflection_window(scene):
    """Believable structured window mullion geometry for corneal reflection testing (never a plain softbox)."""
    # Positioned where corneal reflection catches it on the upper-right quadrant
    win_mat = bpy.data.materials.new("WindowLightMat")
    win_mat.use_nodes = True
    nt = win_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.88, 0.94, 1.0, 1.0)
    em.inputs["Strength"].default_value = 6.5
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    # Four tall panes separated by dark mullions (reads like a real cold northern window)
    pane_offsets = [(-0.045, 0.042), (0.045, 0.042), (-0.045, -0.042), (0.045, -0.042)]
    win_parent = bpy.data.objects.new("ReflectionWindow", None)
    scene.collection.objects.link(win_parent)
    win_parent.location = Vector((0.065, 0.055, 0.095))
    win_parent.rotation_euler = (Vector((0, 0, 0)) - win_parent.location).to_track_quat("-Z", "Y").to_euler()

    for idx, (ox, oy) in enumerate(pane_offsets):
        bpy.ops.mesh.primitive_plane_add(size=1.0)
        p = bpy.context.active_object
        p.name = f"WinPane_{idx}"
        p.scale = (0.072, 0.068, 1.0)
        p.location = (ox, oy, 0.0)
        p.parent = win_parent
        p.data.materials.append(win_mat)
        # Only visible in glossy reflections so the raking spot remains the sole physical light driver
        p.visible_camera = False
        p.visible_diffuse = False
        p.visible_transmission = False
        p.visible_shadow = False


def render_iris_alone():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles_render(scene, width=640, height=640, samples=64, adaptive_threshold=0.02, min_samples=16)
    _setup_dark_world(scene)
    build_iris(scene, seed=MASTER_SEED)
    # Calibrated raking side light (reveals 3D fibre relief & deep blue crypts without clipping highlights)
    _add_raking_key_light(scene, energy=6.0, loc=(0.11, 0.035, 0.055), size=0.018)
    create_macro_camera(scene, location=(0.0, 0.0, 0.042), target=(0.0, 0.0, IRIS_BASE_Z), use_dof=False)
    out = os.path.join(OUT_DIR, "step3_iris_alone_v2_640x640.png")
    scene.render.filepath = out
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"STEP3 | iris_alone_v2 rendered in {time.time() - t0:.1f}s -> {out}", flush=True)


def render_iris_plus_cornea():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles_render(scene, width=512, height=512, samples=64, adaptive_threshold=0.02, min_samples=16)
    _setup_dark_world(scene)
    build_iris(scene, seed=MASTER_SEED)
    build_cornea(scene)
    # Raking side key light casting blazing physical MNEE caustic crescent across opposite left iris (zero emission!)
    _add_raking_key_light(scene, energy=42.0, loc=(0.135, 0.025, 0.056), size=0.015)
    create_macro_camera(
        scene,
        location=(0.0, 0.0, 0.044),
        target=(0.0, 0.0, IRIS_BASE_Z + 0.0004),
        use_dof=True,
        focus_distance=0.0438,
        fstop=11.0,
    )
    out = os.path.join(OUT_DIR, "step3_iris_plus_cornea_v4_512x512.png")
    scene.render.filepath = out
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"STEP3 | iris_plus_cornea_v4 rendered in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    render_iris_plus_cornea()
