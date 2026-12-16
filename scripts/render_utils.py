"""Shared Cycles, AgX color management, OIDN denoising, macro camera, and compositor utilities (Blender 4.5.18 LTS)."""
import math
import bpy
from mathutils import Vector

from constants import CAMERA_DEFAULT_DISTANCE, CAMERA_LENS_MM, CAMERA_SENSOR_WIDTH_MM


def configure_cycles_render(
    scene,
    width: int = 960,
    height: int = 540,
    samples: int = 128,
    adaptive_threshold: float = 0.015,
    min_samples: int = 24,
    use_denoising: bool = True,
    denoising_passes: str = "RGB_ALBEDO_NORMAL",
    use_guiding: bool = False,
    seed: int = 20261215,
    agx_look: str = "AgX - Medium High Contrast",
    exposure: float = 0.0,
    color_depth: str = "8",
    file_format: str = "PNG",
):
    """Configure Cycles CPU with verified Blender 4.5.18 settings (AgX, OIDN, MNEE caustics)."""
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "AUTO"

    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100

    c = scene.cycles
    c.seed = seed
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = adaptive_threshold
    c.adaptive_min_samples = min_samples

    c.use_denoising = use_denoising
    if use_denoising:
        c.denoiser = "OPENIMAGEDENOISE"
        c.denoising_input_passes = denoising_passes
        c.denoising_prefilter = "ACCURATE"

    c.use_guiding = use_guiding
    if use_guiding:
        c.guiding_distribution_type = "PARALLAX_AWARE_VMM"

    c.caustics_reflective = True
    c.caustics_refractive = True
    c.blur_glossy = 0.5  # Keep caustics and micro-speculars crisp

    c.max_bounces = 8
    c.diffuse_bounces = 3
    c.glossy_bounces = 4
    c.transmission_bounces = 6
    c.volume_bounces = 0
    c.transparent_max_bounces = 8
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 180.0

    # AgX color management
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = agx_look
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.0

    scene.render.image_settings.file_format = file_format
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = color_depth


def create_macro_camera(
    scene,
    name: str = "MacroCam",
    location=(0.0, 0.0, CAMERA_DEFAULT_DISTANCE),
    target=(0.0, 0.0, 0.0),
    lens_mm: float = CAMERA_LENS_MM,
    sensor_width_mm: float = CAMERA_SENSOR_WIDTH_MM,
    use_dof: bool = True,
    focus_distance: float = None,
    fstop: float = 11.0,
    aperture_blades: int = 9,
):
    """Create a full-frame 100 mm macro camera with 1 mm clip_start so macro subjects are never clipped."""
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens_mm
    cam_data.sensor_width = sensor_width_mm
    cam_data.clip_start = 0.001
    cam_data.clip_end = 10.0

    loc = Vector(location)
    tgt = Vector(target)
    dist = (tgt - loc).length

    cam_data.dof.use_dof = use_dof
    cam_data.dof.focus_distance = focus_distance if focus_distance is not None else dist
    cam_data.dof.aperture_fstop = fstop
    cam_data.dof.aperture_blades = aperture_blades

    from mathutils import Matrix

    cam_obj = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = loc
    orient_toward(cam_obj, tgt)
    scene.camera = cam_obj
    return cam_obj


def orient_toward(obj, target, world_up=(0.0, 1.0, 0.0)):
    """Point object's -Z axis strictly toward target with local +Y aligned to world_up (zero roll)."""
    from mathutils import Matrix

    fwd = (Vector(target) - obj.location).normalized()
    w_up = Vector(world_up).normalized()
    if abs(fwd.dot(w_up)) > 0.999:
        w_up = Vector((0.0, 0.0, 1.0))
    right = fwd.cross(w_up).normalized()
    up = right.cross(fwd).normalized()
    rot_mat = Matrix((
        (right.x, up.x, -fwd.x),
        (right.y, up.y, -fwd.y),
        (right.z, up.z, -fwd.z),
    ))
    obj.rotation_euler = rot_mat.to_euler()


def setup_restrained_compositor(
    scene,
    halation_strength: float = 0.04,
    halation_threshold: float = 1.8,
    halation_size: float = 0.55,
):
    """Restrained optical halation only (no fake bloom/glow hiding weak detail). Uses Blender 4.5 socket API."""
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.inputs["Threshold"].default_value = halation_threshold
    glare.inputs["Smoothness"].default_value = 0.4
    glare.inputs["Strength"].default_value = halation_strength
    glare.inputs["Size"].default_value = halation_size
    glare.inputs["Saturation"].default_value = 0.85
    # Subtle warm optical halation tint (realistic film/sensor scatter)
    glare.inputs["Tint"].default_value = (1.0, 0.92, 0.86, 1.0)

    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], comp.inputs["Image"])


def orient_faces_outward(bm, center: Vector):
    """Guarantee every face normal points away from center (safe for open shells)."""
    bm.normal_update()
    for f in bm.faces:
        if f.normal.dot(f.calc_center_median() - center) < 0.0:
            f.normal_flip()
    bm.normal_update()
