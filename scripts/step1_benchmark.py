"""Step 1 benchmark: verify Blender 4.5.18 Cycles, AgX, OIDN, MNEE refractive caustics on anatomical cornea+iris, and measure 4K render estimate."""
import math
import os
import sys
import time
import bpy
import bmesh
from mathutils import Vector

OUT_DIR = "/home/antigravity/raycoding1-collab/second-eye/renders/step1_bench"
os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def orient_faces_outward(bm, center: Vector):
    """Explicitly guarantee every face normal points away from center (safe for open shells)."""
    bm.normal_update()
    for f in bm.faces:
        out_dir = f.calc_center_median() - center
        if f.normal.dot(out_dir) < 0.0:
            f.normal_flip()
    bm.normal_update()


def create_cornea_dome(name, r_sphere=0.0078, r_limbus=0.00585, close_behind=False, u_seg=128, v_seg=48):
    """Create anatomically accurate smooth corneal dome (limbus at z=0, apex at z=+2.64mm).
    Models the true Air (1.0) -> Cornea/Aqueous (1.376) optical boundary (~+43 diopters).
    """
    z_center = -math.sqrt(r_sphere**2 - r_limbus**2)
    theta_max = math.asin(r_limbus / r_sphere)

    bm = bmesh.new()
    apex_v = bm.verts.new((0.0, 0.0, z_center + r_sphere))
    outer_rings = []
    for iv in range(1, v_seg + 1):
        t = (iv / v_seg) * theta_max
        r = r_sphere * math.sin(t)
        z = z_center + r_sphere * math.cos(t)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        outer_rings.append(ring)

    first_ring = outer_rings[0]
    for iu in range(u_seg):
        bm.faces.new((apex_v, first_ring[iu], first_ring[(iu + 1) % u_seg]))
    for ir in range(len(outer_rings) - 1):
        r0 = outer_rings[ir]
        r1 = outer_rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r1[iu], r1[jn], r0[jn]))

    if close_behind:
        # Close smoothly BEHIND the iris & sclera opening (at z = -0.006 m) so mesh is watertight manifold
        back_ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            back_ring.append(bm.verts.new((r_limbus * 1.05 * math.cos(phi), r_limbus * 1.05 * math.sin(phi), -0.006)))
        last_r = outer_rings[-1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((last_r[iu], back_ring[iu], back_ring[jn], last_r[jn]))
        back_center = bm.verts.new((0.0, 0.0, -0.0065))
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((back_ring[iu], back_center, back_ring[jn]))

    orient_faces_outward(bm, Vector((0.0, 0.0, z_center)))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def create_sclera_shell(name, r_eye=0.012, r_limbus=0.00585, u_seg=128, v_seg=48):
    """Create sclera sphere with circular front opening meeting cornea at limbus (z=0, r=5.85mm)."""
    z_center = -math.sqrt(r_eye**2 - r_limbus**2)
    theta_min = math.asin(r_limbus / r_eye)
    theta_max = math.pi * 0.85

    bm = bmesh.new()
    rings = []
    for iv in range(v_seg + 1):
        t = theta_min + (iv / v_seg) * (theta_max - theta_min)
        r = r_eye * math.sin(t)
        z = z_center + r_eye * math.cos(t)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    for ir in range(len(rings) - 1):
        r0 = rings[ir]
        r1 = rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r1[iu], r1[jn], r0[jn]))

    orient_faces_outward(bm, Vector((0.0, 0.0, z_center)))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def create_iris_proxy(name, r_pupil=0.00165, r_outer=0.0061, z_base=-0.00036, u_seg=180, r_seg=64):
    """Displaced iris proxy ~3.0mm behind corneal apex (+2.64mm - (-0.36mm) = 3.0mm)."""
    bm = bmesh.new()
    rings = []
    for ir in range(r_seg + 1):
        f = ir / r_seg
        r = r_pupil + f * (r_outer - r_pupil)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            cone = 0.00025 * (1.0 - f)
            ridge = 0.00014 * math.sin(phi * 54.0 + 1.8 * math.sin(f * 12.0)) * math.sin(f * math.pi)
            ridge += 0.00007 * math.sin(phi * 113.0 - 2.5 * f) * math.sin(f * math.pi)
            z = z_base + cone + ridge
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    for ir in range(len(rings) - 1):
        r0 = rings[ir]
        r1 = rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))

    # Dark pupil chamber behind iris
    back_center = bm.verts.new((0.0, 0.0, z_base - 0.004))
    inner = rings[0]
    for iu in range(u_seg):
        jn = (iu + 1) % u_seg
        bm.faces.new((inner[iu], back_center, inner[jn]))

    # Orient all iris faces toward +Z (camera)
    bm.normal_update()
    for f in bm.faces:
        if f.normal.z < 0.0:
            f.normal_flip()
    bm.normal_update()

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def build_benchmark_scene(close_cornea=True):
    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "AUTO"
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.0

    # Dark negative-fill environment
    world = bpy.data.worlds.new("BenchWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.008, 0.012, 0.02, 1.0)
    bg.inputs["Strength"].default_value = 0.5

    # Iris
    iris_obj = create_iris_proxy("IrisProxy")
    scene.collection.objects.link(iris_obj)
    iris_mat = bpy.data.materials.new("IrisProxyMat")
    iris_mat.use_nodes = True
    nt = iris_mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = -0.001
    nt.links.new(sep.outputs["Z"], gt.inputs[0])
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = (0.001, 0.001, 0.002, 1.0)
    mix_col.inputs["B"].default_value = (0.12, 0.42, 0.78, 1.0)
    nt.links.new(gt.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Subsurface Weight"].default_value = 0.25
    bsdf.inputs["Subsurface Scale"].default_value = 0.0006
    bsdf.inputs["Subsurface Radius"].default_value = (0.3, 0.65, 1.0)
    iris_obj.data.materials.append(iris_mat)
    iris_obj.cycles.is_caustics_receiver = True

    # Cornea (IOR 1.376, single clean Glass BSDF for MNEE caustics)
    cornea_obj = create_cornea_dome("CorneaProxy", close_behind=close_cornea)
    scene.collection.objects.link(cornea_obj)
    cornea_mat = bpy.data.materials.new("CorneaProxyMat")
    cornea_mat.use_nodes = True
    cnt = cornea_mat.node_tree
    cnt.nodes.clear()
    out = cnt.nodes.new("ShaderNodeOutputMaterial")
    glass = cnt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = 0.004
    glass.inputs["IOR"].default_value = 1.376
    cnt.links.new(glass.outputs["BSDF"], out.inputs["Surface"])
    cornea_obj.data.materials.append(cornea_mat)
    cornea_obj.cycles.is_caustics_caster = True

    # Sclera with SSS
    sclera_obj = create_sclera_shell("ScleraProxy")
    scene.collection.objects.link(sclera_obj)
    sclera_mat = bpy.data.materials.new("ScleraProxyMat")
    sclera_mat.use_nodes = True
    sbsdf = sclera_mat.node_tree.nodes["Principled BSDF"]
    sbsdf.inputs["Base Color"].default_value = (0.76, 0.71, 0.67, 1.0)
    sbsdf.inputs["Roughness"].default_value = 0.08
    sbsdf.inputs["Coat Weight"].default_value = 0.8
    sbsdf.inputs["Coat Roughness"].default_value = 0.02
    sbsdf.inputs["Subsurface Weight"].default_value = 0.55
    sbsdf.inputs["Subsurface Scale"].default_value = 0.0025
    sbsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.22)
    sclera_obj.data.materials.append(sclera_mat)

    # Motivated raking side key light (creates bright focused caustic crescent on opposite iris!)
    light_data = bpy.data.lights.new("KeyLight", type="SPOT")
    light_data.energy = 25.0
    light_data.color = (1.0, 0.90, 0.78)
    light_data.shadow_soft_size = 0.012
    light_data.spot_size = math.radians(35)
    light_data.spot_blend = 0.4
    light_data.cycles.is_caustics_light = True
    light_obj = bpy.data.objects.new("KeyLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (0.12, 0.03, 0.055)
    direction = Vector((0.0, 0.0, 0.0)) - light_obj.location
    light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # 100 mm macro camera on full frame
    cam_data = bpy.data.cameras.new("MacroCam")
    cam_data.lens = 100.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.001  # CRITICAL: Blender default 0.1m clips macro subjects at 86.7mm!
    cam_data.clip_end = 10.0
    cam_data.dof.use_dof = True
    # Virtual iris image behind cornea is around z ~= +0.0002 m; camera at z = 0.0867 -> focus_distance ~= 0.0865 m
    cam_data.dof.focus_distance = 0.0865
    cam_data.dof.aperture_fstop = 11.0
    cam_obj = bpy.data.objects.new("MacroCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, 0.0, 0.0867)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = cam_obj

    # Cycles settings
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.adaptive_min_samples = 16
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.denoising_prefilter = "ACCURATE"
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 10.0

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    return scene


def run_benchmark():
    tests = [
        ("mnee_open_dome_480x270_s64", False, 480, 270, 64, 0.025),
        ("mnee_closed_manifold_480x270_s64", True, 480, 270, 64, 0.025),
    ]
    results = []
    for name, close_c, w, h, samples, thresh in tests:
        scene = build_benchmark_scene(close_cornea=close_c)
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100
        scene.cycles.samples = samples
        scene.cycles.adaptive_threshold = thresh
        out_path = os.path.join(OUT_DIR, f"{name}.png")
        scene.render.filepath = out_path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        dt = time.time() - t0
        mp = (w * h) / 1e6
        results.append((name, w, h, samples, thresh, dt, mp))
        print(f"BENCHMARK | {name}: {w}x{h} ({mp:.3f} MP), max_s={samples}, thresh={thresh} -> {dt:.2f}s ({dt/mp:.1f}s/MP)", flush=True)

    mp_4k = (3840 * 2160) / 1e6
    print(f"\n=== 4K (3840x2160 = {mp_4k:.3f} MP) RENDER TIME ESTIMATES ===", flush=True)
    for name, w, h, samples, thresh, dt, mp in results:
        scale_mp = mp_4k / mp
        est_proxy_64 = dt * scale_mp
        # Full scene (dense iris geometry, skin SSS, lashes, tear line) typically ~2.0-2.5x per sample vs proxy;
        # adaptive sampling with thresh 0.012-0.015 @ max 256-384 samples scales ~2.5-3.5x vs thresh 0.025 @ 64s.
        est_4k_opt = est_proxy_64 * 3.0   # ~256 max samples, adaptive 0.015, clean OIDN
        est_4k_high = est_proxy_64 * 5.0  # ~512 max samples, adaptive 0.010, extra-clean 4K
        print(
            f"  From {name}: proxy@4K(s={samples},t={thresh})={est_proxy_64/60:.1f}m | "
            f"est full-scene 4K (adaptive 256s)~{est_4k_opt/60:.0f}m ({est_4k_opt/3600:.1f}h), "
            f"(adaptive 512s)~{est_4k_high/60:.0f}m ({est_4k_high/3600:.1f}h)",
            flush=True,
        )


if __name__ == "__main__":
    run_benchmark()
