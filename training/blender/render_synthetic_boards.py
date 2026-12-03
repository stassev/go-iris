#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Render labeled Go-board scenes in Blender (CPU Cycles).

Run with:
  blender --background --factory-startup --python blender/render_synthetic_boards.py -- \
    --out data/raw --count 500 --seed 42

This is a standalone renderer inspired by public synthetic Go-board work; it does
not require VisualGo's original .blend assets or downloaded HDRI files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# Load a NumPy-only placement helper without importing the PyTorch package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from placement_utils import nonoverlap_jitter
from camera_policy import (
    GRID_SAFE_MARGIN_FRACTION, choose_elevation, distance_multiplier_to_fit,
    points_in_safe_frame, choose_render_exposure, choose_render_light_scale,
    choose_focal_length_mm, choose_depth_of_field, choose_camera_roll,
)
from material_policy import (
    sample_black_stone_base_color, sample_black_stone_specular,
    sample_white_stone_base_color, sample_white_stone_specular,
    sample_wood_palette, sample_board_surface, sample_board_thickness,
    sample_wood_grain_orientation,
    STONE_FINISH_WEIGHTS, sample_board_stone_materials, sample_board_stone_geometry,
)
from brightness_policy import (
    board_luma_target_range, choose_board_luma_target,
    board_luma_stats_rgb, light_scale_for_luma,
)
from lighting_policy import choose_lighting_profile, choose_color_temperature
from board_policy import choose_grid_line_style, DENSE_STATE_OVERRIDE_PROBABILITY
from state_policy import (
    DENSE_OCCUPANCY_BANDS, DENSITY_POLICY_VERSION, all_groups_have_liberties,
    state_chain_stats, sample_black_crowded_state,
    sample_white_crowded_state, sample_dense_state,
)
from curriculum_policy import CHALLENGE_PROFILES, resolve_generation_profile


EMPTY, BLACK, WHITE = 0, 1, 2


def parse_args():
    tail = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261026)
    p.add_argument("--size", type=int, choices=(9, 13, 19), default=19, help="Go board size; prepare/train a separate model for each size")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--mixed-resolutions", action="store_true",
                   help="Randomly vary native render resolution per frame (used by generate_curriculum.py)")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--threads", type=int, default=0, help="0 lets Blender choose")
    p.add_argument("--hdri-dir", type=Path, default=None,
                   help="Optional directory of .hdr/.exr/.jpg/.png environment maps")
    p.add_argument("--render-engine", choices=("cycles", "eevee"), default="cycles",
                   help="Cycles is preferred for physically plausible glossy reflections")
    p.add_argument("--profile", choices=("normal", "shadow", "oblique", "underexposed", "dim", "very-dim", "dense-crowded", "white-crowded", "black-crowded", "challenge"),
                   default="normal", help="Appearance/state profile. 'challenge' cycles through the eight explicit hard profiles.")
    p.add_argument("--challenge-category", choices=CHALLENGE_PROFILES, default=None,
                   help="Pin a challenge render to one category while retaining generation_profile='challenge' in metadata; used for quota-balanced append-only expansion.")
    p.add_argument("--save-blend", action="store_true", help="Save a .blend scene for first render")
    return p.parse_args(tail)


def set_input(node, name, value):
    sock = node.inputs.get(name)
    if sock is not None:
        sock.default_value = value


def principled_material(name, color, roughness, coat=0.0, coat_roughness=0.06,
                        specular=0.5):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, "Base Color", (*color, 1.0))
    set_input(bsdf, "Roughness", roughness)
    set_input(bsdf, "Metallic", 0.0)
    set_input(bsdf, "IOR", 1.48)
    set_input(bsdf, "Coat Weight", coat)
    set_input(bsdf, "Clearcoat", coat)
    set_input(bsdf, "Coat Roughness", coat_roughness)
    set_input(bsdf, "Clearcoat Roughness", coat_roughness)
    set_input(bsdf, "Specular IOR Level", float(specular))
    set_input(bsdf, "Specular", float(specular))
    links.new(bsdf.outputs.get("BSDF"), out.inputs.get("Surface"))
    return mat


def make_wood_material(name, rng):
    """Procedural anisotropic wood-like material; no texture download required."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (0.48, 0.23, 0.075, 1.0)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    # Real wood may have a satin/sealed finish, but should not behave like a sheet
    # of glass. Keep the board's specular lobe broad and its clear coat weak/rough.
    surface = sample_board_surface(rng)
    set_input(bsdf, "Roughness", surface["roughness"])
    set_input(bsdf, "Coat Weight", surface["coat"])
    set_input(bsdf, "Clearcoat", surface["coat"])
    set_input(bsdf, "Coat Roughness", surface["coat_roughness"])
    set_input(bsdf, "Clearcoat Roughness", surface["coat_roughness"])
    set_input(bsdf, "Specular IOR Level", surface["specular"])
    set_input(bsdf, "Specular", surface["specular"])
    mat["board_surface_profile"] = "satin_wood_no_glass_clearcoat"
    mat["surface_roughness"] = surface["roughness"]
    mat["surface_coat"] = surface["coat"]
    mat["surface_coat_roughness"] = surface["coat_roughness"]

    tex = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.label = "Board wood grain mapping"
    mapping.inputs["Scale"].default_value = (
        rng.uniform(1.2, 3.5), rng.uniform(9.0, 28.0), rng.uniform(0.7, 1.5))
    links.new(tex.outputs.get("Generated"), mapping.inputs.get("Vector"))

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(2.0, 5.0)
    noise.inputs["Detail"].default_value = rng.uniform(2.0, 5.0)
    noise.inputs["Roughness"].default_value = rng.uniform(0.45, 0.8)
    links.new(mapping.outputs.get("Vector"), noise.inputs.get("Vector"))

    ramp = nodes.new("ShaderNodeValToRGB")
    # Mostly natural medium/light wood. Warm yellow faux-wood is deliberately rare,
    # matching some inexpensive magnetic travel sets rather than dominating the corpus.
    pal_name, pal = sample_wood_palette(rng)
    mat["wood_tone"] = pal_name
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = pal[0]
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = pal[2]
    middle = ramp.color_ramp.elements.new(0.52)
    middle.color = pal[1]
    links.new(noise.outputs.get("Fac"), ramp.inputs.get("Fac"))

    wave = nodes.new("ShaderNodeTexWave")
    wave.label = "Board wood grain wave"
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.inputs["Scale"].default_value = rng.uniform(7.0, 17.0)
    wave.inputs["Distortion"].default_value = rng.uniform(2.0, 7.0)
    wave.inputs["Detail"].default_value = 3.0
    links.new(mapping.outputs.get("Vector"), wave.inputs.get("Vector"))

    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = rng.uniform(0.08, 0.22)
    links.new(ramp.outputs.get("Color"), mix.inputs[1])
    links.new(wave.outputs.get("Color"), mix.inputs[2])
    links.new(mix.outputs.get("Color"), bsdf.inputs.get("Base Color"))
    links.new(bsdf.outputs.get("BSDF"), out.inputs.get("Surface"))
    return mat


def randomize_wood_grain_material(material, rng):
    """Give the selected board material a fresh grain direction and texture scale."""
    nodes = material.node_tree.nodes
    mapping = next((node for node in nodes if node.bl_idname == "ShaderNodeMapping"
                    and node.label == "Board wood grain mapping"), None)
    wave = next((node for node in nodes if node.bl_idname == "ShaderNodeTexWave"
                 and node.label == "Board wood grain wave"), None)
    mix = next((node for node in nodes if node.bl_idname == "ShaderNodeMixRGB"), None)
    if mapping is None or wave is None or mix is None:
        return {"orientation": "unknown", "rotation_deg": 0.0}

    orientation, rotation = sample_wood_grain_orientation(rng)
    if orientation == "end_grain":
        # End-grain/cross-cut rings are distinct from longitudinal bands. Keeping
        # X/Y scales similar makes the rings approximately circular on the top.
        mapping.inputs["Scale"].default_value = (
            rng.uniform(5.0, 10.0), rng.uniform(5.0, 10.0), rng.uniform(0.7, 1.5))
        wave.wave_type = "RINGS"
        wave.rings_direction = "Z"
        wave.inputs["Scale"].default_value = rng.uniform(4.0, 10.0)
        mix.inputs[0].default_value = rng.uniform(0.10, 0.24)
    else:
        mapping.inputs["Scale"].default_value = (
            rng.uniform(1.2, 3.5), rng.uniform(9.0, 28.0), rng.uniform(0.7, 1.5))
        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.inputs["Scale"].default_value = rng.uniform(7.0, 17.0)
        mix.inputs[0].default_value = rng.uniform(0.08, 0.22)
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, float(rotation))
    mapping.inputs["Location"].default_value = (
        float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0)),
        float(rng.uniform(-1.0, 1.0)))
    wave.inputs["Distortion"].default_value = rng.uniform(2.0, 7.0)
    wave.inputs["Detail"].default_value = 3.0
    material["wood_grain_orientation"] = orientation
    material["wood_grain_rotation_deg"] = float(np.degrees(rotation))
    return {"orientation": orientation, "rotation_deg": float(np.degrees(rotation))}


def _measure_rendered_board_luma(image_path: Path, board_corners_px):
    """Read the actual rendered PNG and measure display luma inside the board top."""
    loaded = None
    try:
        loaded = bpy.data.images.load(str(image_path), check_existing=False)
        # Keep encoded PNG channel values rather than converting them to scene-linear
        # values: targets are chosen for visible sRGB brightness in contact sheets.
        try:
            loaded.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        width, height = int(loaded.size[0]), int(loaded.size[1])
        rgba = np.asarray(loaded.pixels[:], dtype=np.float32).reshape(height, width, 4)
        # Blender's Image.pixels buffer is bottom-up; board metadata uses top-left
        # image coordinates, as do the PNGs and the Python preparation pipeline.
        rgb = np.flipud(rgba[:, :, :3]).copy()
        return board_luma_stats_rgb(rgb, board_corners_px)
    finally:
        if loaded is not None:
            bpy.data.images.remove(loaded)


def calibrate_rendered_board_brightness(ctx, image_path: Path, board_corners_px,
                                         profile: str, rng):
    """Calibrate dark-profile lighting against measured board luminance.

    Every active area light and the world strength are multiplied together by the
    same factor, preserving their ratios and shadow pattern. Each correction is
    followed by another actual render and board-polygon measurement; raw EV alone
    is not treated as a brightness measurement.
    """
    target_range = board_luma_target_range(profile)
    result = {
        "applied": False, "profile": profile, "method": "render-measure-scale-all-lights-and-world-rerender",
        "target_range_srgb_luma": list(target_range) if target_range else None,
        "correction_render_count": 0, "lighting_multiplier": 1.0,
        "initial_board_luma": None, "final_board_luma": None,
        "target_median_srgb_luma": None, "target_reached": None,
    }
    if target_range is None:
        return result

    try:
        initial = _measure_rendered_board_luma(image_path, board_corners_px)
    except Exception as exc:
        result["measurement_error"] = str(exc)
        print(f"[brightness-calibration] warning: cannot measure {image_path.name}: {exc}", flush=True)
        return result
    result["initial_board_luma"] = initial
    current = initial
    low, high = target_range
    if low <= float(current["median_srgb_luma"]) <= high:
        target = float(current["median_srgb_luma"])
    else:
        target = choose_board_luma_target(profile, rng)
    result["target_median_srgb_luma"] = target

    if low <= float(current["median_srgb_luma"]) <= high:
        result["final_board_luma"] = current
        result["target_reached"] = True
        return result

    base_energies = [float(light.data.energy) for light in ctx["lights"]]
    strength_sock = ctx["world_bg"].inputs.get("Strength")
    base_world_strength = float(strength_sock.default_value) if strength_sock else None
    cumulative_scale = 1.0
    max_correction_renders = 4
    for attempt in range(max_correction_renders):
        median = float(current["median_srgb_luma"])
        if low <= median <= high:
            break
        step = light_scale_for_luma(median, float(target))
        next_scale = min(4.0, max(0.025, cumulative_scale * step))
        if abs(next_scale - cumulative_scale) < 1e-5:
            break
        cumulative_scale = next_scale
        for light, base_energy in zip(ctx["lights"], base_energies):
            light.data.energy = base_energy * cumulative_scale
        if strength_sock is not None and base_world_strength is not None:
            strength_sock.default_value = base_world_strength * cumulative_scale
        bpy.ops.render.render(write_still=True)
        result["applied"] = True
        result["correction_render_count"] += 1
        result["lighting_multiplier"] = float(cumulative_scale)
        try:
            current = _measure_rendered_board_luma(image_path, board_corners_px)
        except Exception as exc:
            result["measurement_error"] = str(exc)
            break
        print(
            f"[brightness-calibration] {image_path.name} profile={profile} "
            f"median_srgb_luma={current['median_srgb_luma']:.3f} "
            f"target={target:.3f} light_world_scale={cumulative_scale:.3f}",
            flush=True,
        )

    median = float(current["median_srgb_luma"])
    result["final_board_luma"] = current
    result["target_reached"] = bool(low <= median <= high)
    if not result["target_reached"]:
        print(
            f"[brightness-calibration] warning: {image_path.name} did not reach "
            f"{profile} target band {low:.3f}-{high:.3f}; final median={median:.3f}",
            flush=True,
        )
    return result


def add_cube(name, dimensions, location, material, collection, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    # Move newly-created object into the target collection.
    for coll in list(obj.users_collection):
        coll.objects.unlink(obj)
    collection.objects.link(obj)
    if material is not None:
        obj.data.materials.append(material)
    if bevel > 0:
        mod = obj.modifiers.new("Soft manufactured edges", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.profile = 0.5
        obj.modifiers.new("Weighted corner normals", "WEIGHTED_NORMAL")
    return obj


def add_flat_dot(name, x, y, radius, material, collection, z=0.001):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=1.0,
                                        location=(x, y, z))
    obj = bpy.context.object
    obj.name = name
    obj.scale = (radius, radius, 0.0012)
    bpy.ops.object.shade_smooth()
    for coll in list(obj.users_collection):
        coll.objects.unlink(obj)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def create_scene(args, rng):
    # Use a clean factory scene so this file is independent of VisualGo assets.
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.cameras, bpy.data.lights):
        for datablock in list(datablocks):
            if datablock.users == 0:
                datablocks.remove(datablock)

    scene = bpy.context.scene
    if args.render_engine == "cycles":
        scene.render.engine = "CYCLES"
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT" if bpy.app.version >= (4, 2, 0) else "BLENDER_EEVEE"
    if args.render_engine == "cycles":
        scene.cycles.samples = max(1, args.samples)
        scene.cycles.use_denoising = True
        try:
            scene.cycles.device = "CPU"
        except Exception:
            pass
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    scene.render.resolution_percentage = 100
    if args.threads > 0:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = args.threads
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass

    root = scene.collection
    board_coll = bpy.data.collections.new("BoardGeometry")
    stone_coll = bpy.data.collections.new("StoneInstances")
    light_coll = bpy.data.collections.new("Lighting")
    root.children.link(board_coll)
    root.children.link(stone_coll)
    root.children.link(light_coll)

    size = args.size
    spacing_x = 0.1
    spacing_y = 0.1
    grid_span_x = spacing_x * (size - 1)
    grid_span_y = spacing_y * (size - 1)
    # Initial symmetric board; dimensions and margins are randomized per frame.
    margin_left = margin_right = spacing_x * 1.15
    margin_top = margin_bottom = spacing_y * 1.15
    board_width = grid_span_x + margin_left + margin_right
    board_height = grid_span_y + margin_top + margin_bottom
    grid_x0 = -board_width / 2 + margin_left
    grid_y0 = board_height / 2 - margin_top
    board_thickness = 0.045
    board_top = 0.0

    wood_materials = [make_wood_material(f"ProceduralWood_{i:02d}", rng) for i in range(18)]
    grid_material = principled_material("Dark brown inlaid grid", (0.055, 0.025, 0.009), 0.56)
    star_material = principled_material("Star point ink", (0.035, 0.014, 0.004), 0.48)
    ground_materials = [
        principled_material("Ground walnut", (0.075, 0.035, 0.016), 0.72),
        principled_material("Ground charcoal", (0.045, 0.045, 0.05), 0.82),
        principled_material("Ground cream", (0.45, 0.39, 0.30), 0.9),
        principled_material("Ground cloth", (0.16, 0.14, 0.12), 0.95),
    ]
    board = add_cube("Go board", (board_width, board_height, board_thickness),
                     (0, 0, -board_thickness / 2), wood_materials[0], board_coll,
                     bevel=min(spacing_x, spacing_y) * 0.055)
    ground = add_cube("Large background", (200, 200, 0.02), (0, 0, -board_thickness - 0.01),
                      ground_materials[0], board_coll)

    line_w = 0.0042
    line_h = 0.0012
    vertical_lines = []
    horizontal_lines = []
    for i in range(size):
        x = grid_x0 + i * spacing_x
        y = grid_y0 - i * spacing_y
        vertical_lines.append(add_cube(
            f"Vertical grid {i}", (line_w, grid_span_y, line_h),
            (x, (grid_y0 + (grid_y0-grid_span_y)) / 2, board_top + line_h / 2),
            grid_material, board_coll))
        horizontal_lines.append(add_cube(
            f"Horizontal grid {i}", (grid_span_x, line_w, line_h),
            ((grid_x0 + (grid_x0+grid_span_x)) / 2, y, board_top + line_h / 2),
            grid_material, board_coll))

    star_indices = [3, 9, 15] if size == 19 else ([3, 6, 9] if size == 13 else [2, 4, 6])
    star_objects = []
    for ri in star_indices:
        for ci in star_indices:
            if ri < size and ci < size:
                x = grid_x0 + ci * spacing_x
                y = grid_y0 - ri * spacing_y
                obj = add_flat_dot(f"Star point {ri}_{ci}", x, y,
                                   min(spacing_x, spacing_y) * 0.068, star_material,
                                   board_coll, z=board_top + line_h + 0.0008)
                star_objects.append((ri, ci, obj))

    # Each color set is internally uniform, but black and white sets independently
    # sample finish class and material parameters. Geometry is selected separately
    # once per board and is identical for both colors.
    finish_specs = {
        "matte": (0.48, 0.82, 0.00, 0.06, 0.16, 0.42),
        "satin": (0.25, 0.48, 0.02, 0.20, 0.08, 0.30),
        "glossy": (0.075, 0.24, 0.10, 0.43, 0.025, 0.15),
        "mirror": (0.018, 0.085, 0.28, 0.72, 0.012, 0.065),
    }
    finish_weights = list(STONE_FINISH_WEIGHTS)
    black_mats = {k: [] for k in finish_specs}
    white_mats = {k: [] for k in finish_specs}
    for finish, spec in finish_specs.items():
        rlo, rhi, clo, chi, crlo, crhi = spec
        for i in range(10):
            # Black and white material properties are sampled independently.
            # Within a color set, the renderer later picks one exact material for
            # every stone. Across the two sets, finish/roughness/coat/specular may
            # differ, while geometry remains shared by the whole board.
            rough_b = rng.uniform(rlo, rhi)
            coat_b = rng.uniform(clo, chi)
            coat_rough_b = rng.uniform(crlo, crhi)
            specular_b = sample_black_stone_specular(finish, rng)
            black_base = sample_black_stone_base_color(rng)
            mat_b = principled_material(
                f"Black stone {finish} {i:02d}", black_base,
                rough_b, coat=coat_b, coat_roughness=coat_rough_b,
                specular=specular_b)
            mat_b["finish_class"] = finish
            mat_b["base_color_linear"] = list(black_base)
            mat_b["stone_roughness"] = float(rough_b)
            mat_b["stone_specular"] = float(specular_b)
            mat_b["stone_coat"] = float(coat_b)
            mat_b["stone_coat_roughness"] = float(coat_rough_b)
            black_mats[finish].append(mat_b)

            rough_w = rng.uniform(rlo, rhi)
            coat_w = rng.uniform(clo, chi)
            coat_rough_w = rng.uniform(crlo, crhi)
            specular_w = sample_white_stone_specular(finish, rng)
            white_base = sample_white_stone_base_color(rng)
            mat_w = principled_material(
                f"White stone {finish} {i:02d}", white_base,
                rough_w, coat=coat_w, coat_roughness=coat_rough_w,
                specular=specular_w)
            mat_w["finish_class"] = finish
            mat_w["base_color_linear"] = list(white_base)
            mat_w["stone_roughness"] = float(rough_w)
            mat_w["stone_specular"] = float(specular_w)
            mat_w["stone_coat"] = float(coat_w)
            mat_w["stone_coat_roughness"] = float(coat_rough_w)
            white_mats[finish].append(mat_w)

    # A conventional lens stone is convex on both sides. A second mesh has a
    # flat underside and an ellipsoidal convex top (the other common Go-stone
    # construction). Both share per-object material slots for independent gloss.
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=1.0,
                                        location=(0, 0, 0.02))
    proto = bpy.context.object
    convex_mesh = proto.data
    for poly in convex_mesh.polygons:
        poly.use_smooth = True
    bpy.data.objects.remove(proto, do_unlink=True)

    flat_mesh = bpy.data.meshes.new("Flat underside convex top stone mesh")
    segments, rings = 40, 12
    verts = [(0.0, 0.0, 1.0)]
    for ri in range(1, rings + 1):
        theta = (math.pi / 2) * ri / rings
        rr, zz = math.sin(theta), math.cos(theta)
        for si in range(segments):
            phi = 2 * math.pi * si / segments
            verts.append((rr * math.cos(phi), rr * math.sin(phi), zz))
    faces = []
    # Top cap triangles.
    first_ring = 1
    for si in range(segments):
        faces.append((0, first_ring + si, first_ring + ((si + 1) % segments)))
    # Quad strips down to the flat perimeter.
    for ring in range(rings - 1):
        a = 1 + ring * segments
        b = a + segments
        for si in range(segments):
            sj = (si + 1) % segments
            faces.append((a + si, b + si, b + sj, a + sj))
    # Flat bottom closes the underside; reverse winding gives its normal downward.
    last = 1 + (rings - 1) * segments
    faces.append(tuple(last + si for si in reversed(range(segments))))
    flat_mesh.from_pydata(verts, [], faces)
    # Both meshes need a material slot because individual objects use OBJECT links.
    convex_mesh.materials.append(black_mats["satin"][0])
    flat_mesh.materials.append(black_mats["satin"][0])
    flat_mesh.update()
    for poly in flat_mesh.polygons:
        poly.use_smooth = (len(poly.vertices) != segments)

    # One object per intersection; mesh profile and material vary per rendered frame.
    pool = []
    for ri in range(size):
        for ci in range(size):
            x = grid_x0 + ci * spacing_x
            y = grid_y0 - ri * spacing_y
            obj = bpy.data.objects.new(f"Stone_{ri:02d}_{ci:02d}", convex_mesh)
            stone_coll.objects.link(obj)
            obj.location = (x, y, board_top + 0.012)
            obj.scale = (min(spacing_x, spacing_y) * 0.46,
                         min(spacing_x, spacing_y) * 0.46,
                         min(spacing_x, spacing_y) * 0.20)
            obj.hide_render = True
            obj.hide_viewport = True
            obj["stone_profile"] = "convex_convex"
            obj["stone_radius"] = min(spacing_x, spacing_y) * 0.46
            obj["stone_height"] = min(spacing_x, spacing_y) * 0.40
            # Ensure a single material slot before using object-linked materials.
            if len(obj.data.materials) == 0:
                obj.data.materials.append(next(iter(black_mats.values()))[0])
            slot = obj.material_slots[0]
            slot.link = "OBJECT"
            slot.material = black_mats["satin"][0]
            pool.append((ri, ci, obj))

    # Camera and lights are created once then randomized per frame.
    camera_data = bpy.data.cameras.new("SyntheticGoCamera")
    camera = bpy.data.objects.new("SyntheticGoCamera", camera_data)
    board_coll.objects.link(camera)
    scene.camera = camera
    camera_data.type = "PERSP"
    camera_data.sensor_fit = "AUTO"
    camera_data.sensor_width = 36.0

    lights = []
    for i in range(4):
        light_data = bpy.data.lights.new(f"Area light {i}", type="AREA")
        light_obj = bpy.data.objects.new(f"Area light {i}", light_data)
        light_coll.objects.link(light_obj)
        light_data.shape = "DISK"
        lights.append(light_obj)

    world = bpy.data.worlds.new("Randomized studio environment") if scene.world is None else scene.world
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is None:
        bg = world.node_tree.nodes.new("ShaderNodeBackground")
        out = world.node_tree.nodes.get("World Output") or world.node_tree.nodes.new("ShaderNodeOutputWorld")
        world.node_tree.links.new(bg.outputs.get("Background"), out.inputs.get("Surface"))
    return {
        "scene": scene, "board": board, "ground": ground, "board_coll": board_coll,
        "stone_pool": pool, "black_mats": black_mats, "white_mats": white_mats,
        "stone_meshes": {"convex_convex": convex_mesh, "flat_convex": flat_mesh},
        "finish_weights": finish_weights,
        "wood_mats": wood_materials, "ground_mats": ground_materials,
        "camera": camera, "lights": lights, "world_bg": bg,
        "spacing_x": spacing_x, "spacing_y": spacing_y,
        "grid_span_x": grid_span_x, "grid_span_y": grid_span_y,
        "grid_x0": grid_x0, "grid_y0": grid_y0,
        "margin_left": margin_left, "margin_right": margin_right,
        "margin_top": margin_top, "margin_bottom": margin_bottom,
        "vertical_lines": vertical_lines, "horizontal_lines": horizontal_lines,
        "star_objects": star_objects, "line_w": line_w, "line_h": line_h,
        "board_thickness": board_thickness, "size": size,
        "board_top": board_top, "grid_material": grid_material,
    }



def randomize_board_geometry(ctx, rng, profile="normal"):
    """Vary grid proportions; targeted profiles additionally vary board thickness."""
    size = ctx["size"]
    sx = 0.100  # nominal model pitch corresponds to 22mm for material metadata
    grid_style = choose_grid_line_style(rng)
    line_w = sx * 0.042 * grid_style["width_scale"]
    line_h = 0.0012 * grid_style["height_scale"]
    sy = sx * float(rng.uniform(0.90, 1.10))
    if profile == "normal":
        # Preserve the original baseline board thickness exactly. The new thickness
        # curriculum is added to targeted images so the legacy baseline remains stable.
        thickness_profile, thickness_mm, thickness_model = "legacy_fixed", 9.9, 0.045
    else:
        thickness_profile, thickness_mm, thickness_model = sample_board_thickness(rng, sx)
    span_x = sx * (size - 1)
    span_y = sy * (size - 1)
    # Traditional tabletop boards commonly leave about one to one-and-a-half
    # line spacings outside the outer grid; vary each edge independently.
    ml = sx * float(rng.uniform(0.82, 1.48))
    mr = sx * float(rng.uniform(0.82, 1.48))
    mt = sy * float(rng.uniform(0.82, 1.48))
    mb = sy * float(rng.uniform(0.82, 1.48))
    bw, bh = span_x + ml + mr, span_y + mt + mb
    gx0 = -bw / 2.0 + ml
    gy0 = bh / 2.0 - mt

    ctx.update({"spacing_x": sx, "spacing_y": sy,
                "grid_span_x": span_x, "grid_span_y": span_y,
                "grid_x0": gx0, "grid_y0": gy0,
                "margin_left": ml, "margin_right": mr,
                "margin_top": mt, "margin_bottom": mb,
                "board_width": bw, "board_height": bh,
                "board_thickness": thickness_model,
                "board_thickness_mm": thickness_mm,
                "board_thickness_profile": thickness_profile,
                "line_w": line_w, "line_h": line_h,
                "grid_line_width_scale": grid_style["width_scale"],
                "grid_line_tone": grid_style["tone_name"],
                "grid_line_color_linear": grid_style["color_linear"],
                "grid_line_height_profile": grid_style["height_profile"]})
    grid_material = ctx["grid_material"]
    grid_color = (*grid_style["color_linear"], 1.0)
    grid_material.diffuse_color = grid_color
    for node in grid_material.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            base = node.inputs.get("Base Color")
            if base is not None:
                base.default_value = grid_color
            rough = node.inputs.get("Roughness")
            if rough is not None:
                rough.default_value = grid_style["roughness"]
    board = ctx["board"]
    board.dimensions = (bw, bh, ctx["board_thickness"])
    board.location = (0.0, 0.0, -ctx["board_thickness"] / 2.0)
    # Keep the tabletop/background just below the board bottom, regardless of
    # whether this render uses a thin tabletop board or a traditional thick floor board.
    ctx["ground"].location.z = -ctx["board_thickness"] - 0.01
    for i, obj in enumerate(ctx["vertical_lines"]):
        obj.dimensions = (ctx["line_w"], span_y, ctx["line_h"])
        obj.location = (gx0 + i * sx, gy0 - span_y / 2.0,
                        ctx["board_top"] + ctx["line_h"] / 2.0)
    for i, obj in enumerate(ctx["horizontal_lines"]):
        obj.dimensions = (span_x, ctx["line_w"], ctx["line_h"])
        obj.location = (gx0 + span_x / 2.0, gy0 - i * sy,
                        ctx["board_top"] + ctx["line_h"] / 2.0)
    star_radius = min(sx, sy) * 0.068
    for r, c, obj in ctx["star_objects"]:
        obj.location = (gx0 + c * sx, gy0 - r * sy,
                        ctx["board_top"] + ctx["line_h"] + 0.0008)
        obj.scale = (star_radius, star_radius, 0.0012)
    for r, c, obj in ctx["stone_pool"]:
        obj.location.x = gx0 + c * sx
        obj.location.y = gy0 - r * sy
    return max(span_x, span_y)


def random_state(size, rng, profile="normal"):
    """Mix sparse/ordinary states with explicitly size-calibrated dense profiles."""
    if profile == "dense-crowded":
        return sample_dense_state(size, rng)
    if profile == "black-crowded":
        return sample_black_crowded_state(size, rng)
    if profile == "white-crowded":
        return sample_white_crowded_state(size, rng)

    state = np.zeros((size, size), dtype=np.uint8)
    mode = rng.random()
    if mode < 0.52:
        density = rng.choice([0.025, 0.06, 0.11, 0.18, 0.28, 0.40, 0.53, 0.68, 0.82])
        occupancy = rng.random((size, size)) < density
        black_fraction = rng.uniform(0.25, 0.75)
        colors = np.where(rng.random((size, size)) < black_fraction, BLACK, WHITE)
        state[occupancy] = colors[occupancy]
    else:
        n_groups = int(rng.integers(max(2, size // 3), max(5, int(math.ceil(size * 1.1)))))
        for _ in range(n_groups):
            r = int(rng.integers(0, size)); c = int(rng.integers(0, size))
            color = int(rng.choice([BLACK, WHITE]))
            target = int(rng.integers(2, max(4, size // 2 + 1)))
            frontier = [(r, c)]
            for _step in range(target):
                if not frontier:
                    break
                idx = int(rng.integers(0, len(frontier)))
                rr, cc = frontier.pop(idx)
                if state[rr, cc] != EMPTY:
                    continue
                state[rr, cc] = color
                neighbors = [(rr - 1, cc), (rr + 1, cc), (rr, cc - 1), (rr, cc + 1)]
                rng.shuffle(neighbors)
                for nr, nc in neighbors:
                    if 0 <= nr < size and 0 <= nc < size and state[nr, nc] == EMPTY and rng.random() < 0.72:
                        frontier.append((nr, nc))
        # Add a small number of independent stones so boards are not only clusters.
        extra = int(rng.integers(size, size * size // 5 + 1))
        for _ in range(extra):
            r = int(rng.integers(0, size)); c = int(rng.integers(0, size))
            if state[r, c] == EMPTY and rng.random() < 0.25:
                state[r, c] = int(rng.choice([BLACK, WHITE]))

    # Keep the legacy 10% dense override, but use the same size-aware, mixed-color
    # sampler as the explicit dense-crowded challenge category. Color-specific
    # categories bypass this override and already use their own calibrated sampler.
    if rng.random() < DENSE_STATE_OVERRIDE_PROBABILITY:
        return sample_dense_state(size, rng)
    return state


def project_px(point, camera, scene, width, height):
    ndc = world_to_camera_view(scene, camera, Vector(point))
    return [float(ndc.x * width), float((1.0 - ndc.y) * height)]


def projected_grid_points(ctx, camera, scene, width, height):
    """Project every exact board-plane intersection into the current camera."""
    size = ctx["size"]
    gx0, gy0 = ctx["grid_x0"], ctx["grid_y0"]
    sx, sy = ctx["spacing_x"], ctx["spacing_y"]
    z = ctx["board_top"] + 0.001
    return np.asarray([
        project_px((gx0 + c * sx, gy0 - r * sy, z), camera, scene, width, height)
        for r in range(size) for c in range(size)
    ], dtype=np.float64)


def aim_camera(camera, target, roll_radians):
    """Point the lens at the grid center while retaining the chosen camera roll."""
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    camera.rotation_euler.rotate_axis("Z", roll_radians)


def fit_camera_to_grid(ctx, target, width, height, roll_radians,
                       margin_fraction=GRID_SAFE_MARGIN_FRACTION, max_iterations=32):
    """Move the camera back until every grid crossing is safely in-frame.

    Fit is checked against all intersections, not just the four corners. This
    protects diagonally rotated boards and leaves padding for subsequent lens
    distortion augmentation. Failure is fatal rather than writing truncated
    labels into a training set.
    """
    camera = ctx["camera"]
    original_distance = (camera.location - target).length
    for _iteration in range(max_iterations):
        bpy.context.view_layer.update()
        points = projected_grid_points(ctx, camera, ctx["scene"], width, height)
        if points_in_safe_frame(points, width, height, margin_fraction):
            return float((camera.location - target).length / max(original_distance, 1e-8))
        multiplier = distance_multiplier_to_fit(
            points, width, height, margin_fraction=margin_fraction, headroom=1.035
        )
        if multiplier <= 1.0001:
            # Off-center projection or nonlinear perspective can require a few
            # more fixed-point iterations even when the extent estimate is close.
            multiplier = 1.06
        camera.location = target + (camera.location - target) * multiplier
        aim_camera(camera, target, roll_radians)
    bpy.context.view_layer.update()
    points = projected_grid_points(ctx, camera, ctx["scene"], width, height)
    if not points_in_safe_frame(points, width, height, margin_fraction):
        raise RuntimeError(
            "Could not fit every grid intersection inside the camera's safe frame; "
            "refusing to render a partially clipped training example."
        )
    return float((camera.location - target).length / max(original_distance, 1e-8))


def empty_point_occlusion(ctx, state):
    """Flag empty intersections hidden by the projected body of an active stone.

    The stone mesh is a scaled UV sphere, so its ellipsoidal bounds let us test
    camera rays analytically. This avoids Blender-version differences in
    ray-casting visibility for the hidden placeholder objects at empty points.
    The target state remains EMPTY; this is an auxiliary uncertainty label.
    """
    size = ctx["size"]
    spacing_x = ctx["spacing_x"]
    spacing_y = ctx["spacing_y"]
    grid_x0 = ctx["grid_x0"]
    grid_y0 = ctx["grid_y0"]
    board_top = ctx["board_top"]
    camera = ctx["camera"]
    origin = np.asarray(camera.matrix_world.translation[:], dtype=np.float64)

    ellipsoids = []
    for r, c, obj in ctx["stone_pool"]:
        if int(state[r, c]) == EMPTY:
            continue
        center = np.asarray(obj.location[:], dtype=np.float64)
        radius = float(obj.get("stone_radius", abs(obj.scale.x)))
        height = float(obj.get("stone_height", 2.0 * abs(obj.scale.z)))
        profile = str(obj.get("stone_profile", "convex_convex"))
        if profile == "flat_convex":
            # Upper half-ellipsoid: center lies on the board plane, and only
            # z >= board_top is part of the surface visible to the camera.
            center = np.asarray([obj.location.x, obj.location.y, board_top], dtype=np.float64)
            axes = np.asarray([radius, radius, height], dtype=np.float64)
        else:
            center = np.asarray([obj.location.x, obj.location.y, board_top + height / 2.0], dtype=np.float64)
            axes = np.asarray([radius, radius, height / 2.0], dtype=np.float64)
        axes = np.maximum(axes, 1e-6)
        ellipsoids.append((center, axes, profile))

    occluded = np.zeros((size, size), dtype=np.uint8)
    for r in range(size):
        y = grid_y0 - r * spacing_y
        for c in range(size):
            if int(state[r, c]) != EMPTY:
                continue
            x = grid_x0 + c * spacing_x
            target = np.asarray([x, y, board_top + 0.0025], dtype=np.float64)
            ray = target - origin
            # Parametric segment P(t)=origin+t*ray, 0<=t<=1.
            hidden = False
            for center, axes, profile in ellipsoids:
                q0 = (origin - center) / axes
                qd = ray / axes
                aa = float(np.dot(qd, qd))
                bb = float(2.0 * np.dot(q0, qd))
                cc = float(np.dot(q0, q0) - 1.0)
                discriminant = bb * bb - 4.0 * aa * cc
                if discriminant < 0.0 or aa <= 1e-12:
                    continue
                root = math.sqrt(max(0.0, discriminant))
                t0 = (-bb - root) / (2.0 * aa)
                t1 = (-bb + root) / (2.0 * aa)
                # For the flat-convex profile, only the upper half-ellipsoid
                # is physical. Before reaching the board-plane target, the camera
                # ray is above the board, so roots inside this segment are valid.
                if (1e-6 < t0 < 1.0 - 1e-6) or (1e-6 < t1 < 1.0 - 1e-6):
                    hidden = True
                    break
            occluded[r, c] = int(hidden)
    return occluded


def randomize_frame(ctx, state, rng, idx, args, hdri_images, profile="normal", requested_profile="normal"):
    scene = ctx["scene"]
    camera = ctx["camera"]
    size = ctx["size"]
    max_span = randomize_board_geometry(ctx, rng, profile=profile)
    spacing_x = ctx["spacing_x"]
    spacing_y = ctx["spacing_y"]
    spacing_min = min(spacing_x, spacing_y)
    grid_x0 = ctx["grid_x0"]
    grid_y0 = ctx["grid_y0"]
    span_x = ctx["grid_span_x"]
    span_y = ctx["grid_span_y"]
    board_top = ctx["board_top"]

    # Native resolution variation is separate from the later low-quality-camera
    # augmentation, so both sensor pixel count and resampling artifacts are learned.
    if args.mixed_resolutions:
        # Mix landscape and portrait sensor frames independently of camera roll.
        # This prevents the network from assuming that the board's long axis is horizontal.
        profiles = [(640, 480, 0.16), (960, 720, 0.17), (1280, 720, 0.14),
                    (1280, 960, 0.20), (1920, 1080, 0.11),
                    (480, 640, 0.08), (720, 960, 0.06),
                    (720, 1280, 0.04), (960, 1280, 0.04)]
        prof = profiles[int(rng.choice(len(profiles), p=[v[2] for v in profiles]))]
        scene.render.resolution_x, scene.render.resolution_y = int(prof[0]), int(prof[1])
    else:
        scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    frame_width = int(scene.render.resolution_x)
    frame_height = int(scene.render.resolution_y)

    ctx["board"].active_material = rng.choice(ctx["wood_mats"])
    if profile == "normal":
        # Keep the baseline's original along-grain mapping and material-level texture.
        wood_grain = {"orientation": "legacy_along_grain", "rotation_deg": 0.0}
    else:
        wood_grain = randomize_wood_grain_material(ctx["board"].active_material, rng)
    ctx["ground"].active_material = rng.choice(ctx["ground_mats"])

    # Most training views should resemble a usable casual photograph. The policy
    # is shared with tests so underexposed Blender renders don't dominate datasets.
    exposure_ev, exposure_class = choose_render_exposure(rng, profile)
    scene.view_settings.exposure = exposure_ev
    light_scale = choose_render_light_scale(rng, profile)
    if profile == "shadow":
        lighting_profile = "strong_shadow"
    elif profile in ("dense-crowded", "white-crowded", "black-crowded"):
        # Keep lighting distributions the same across mixed-, white- and
        # black-crowded profiles, avoiding a color/lighting shortcut.
        lighting_profile = "strong_shadow" if rng.random() < 0.60 else "mixed_specular"
    else:
        lighting_profile = choose_lighting_profile(rng)
    temperature_class, temperature_kelvin, temperature_rgb = choose_color_temperature(rng)

    elevation = choose_elevation(rng, profile)
    # Deliberately oversample the exact failure case: at low camera elevations,
    # stones on the near edge can cover one or two empty grid intersections behind
    # them. Some targets remain occupied as counterexamples, making the location
    # genuinely ambiguous rather than encoding a shortcut that every hidden point
    # must be empty. These states are still known because they are generated here.
    occupancy_fraction = float(np.count_nonzero(state) / state.size)
    dense_band = DENSE_OCCUPANCY_BANDS.get(size)
    calibrated_dense_state = bool(
        dense_band and dense_band[0] <= occupancy_fraction <= dense_band[1]
        and all_groups_have_liberties(state)
    )
    # This forced near-edge state edit is useful for ordinary camera/occlusion
    # examples, but would invalidate the calibrated dense-state occupancy and
    # liberty-safe-chain contract. Dense-looking states still get natural perspective
    # and physical stone/grid occlusion; do not rewrite their state labels here.
    if elevation <= 32.0 and rng.random() < 0.48 and not calibrated_dense_state:
        near_row = size - 1
        n = int(rng.integers(4, 10))
        cols = rng.choice(size, size=min(n, size), replace=False)
        for col in cols.tolist():
            state[near_row, col] = int(rng.choice([BLACK, WHITE]))
            if rng.random() < 0.72:
                state[near_row - 1, col] = EMPTY
            else:
                state[near_row - 1, col] = int(rng.choice([BLACK, WHITE]))
            if elevation <= 28.0:
                if rng.random() < 0.62:
                    state[near_row - 2, col] = EMPTY
                else:
                    state[near_row - 2, col] = int(rng.choice([BLACK, WHITE]))

    # Stone geometry is shared across both colors. Each color set independently
    # chooses one finish and one exact material, shared by all stones of that color.
    board_profile, board_stone_radius, board_stone_height, board_stone_thickness_mm = sample_board_stone_geometry(
        rng, spacing_min)
    board_mesh = ctx["stone_meshes"][board_profile]
    (board_black_finish, board_white_finish, board_black_material,
     board_white_material) = sample_board_stone_materials(
        rng, ctx["black_mats"], ctx["white_mats"])
    board_black_color = list(board_black_material.get("base_color_linear", ()))
    board_white_color = list(board_white_material.get("base_color_linear", ()))
    radii = np.zeros((size, size), dtype=np.float64)

    # First configure each occupied stone/material/size at its nominal grid point.
    # Then solve jitter jointly for the whole arrangement, allowing close-packed
    # neighbors to shift together while enforcing non-intersection in world space.
    for ri, ci, obj in ctx["stone_pool"]:
        s = int(state[ri, ci])
        obj.hide_render = (s == EMPTY)
        obj.hide_viewport = (s == EMPTY)
        if s == EMPTY:
            continue
        material = board_black_material if s == BLACK else board_white_material
        obj.data = board_mesh
        obj["stone_profile"] = board_profile
        if len(obj.material_slots) == 0:
            obj.data.materials.append(material)
        obj.material_slots[0].link = "OBJECT"
        obj.material_slots[0].material = material
        # Slightly conservative diameter leaves room for genuine off-center
        # placements. The packing solver resolves colliding neighbors as a group.
        # All stones in a physical set have the same nominal dimensions. The
        # board-level radius/height is shared; only center positions are jittered.
        radius = board_stone_radius
        total_height = board_stone_height
        if board_profile == "convex_convex":
            z_center = board_top + total_height / 2.0
            obj.scale = (radius, radius, total_height / 2.0)
        else:
            z_center = board_top
            obj.scale = (radius, radius, total_height)
        base_x = grid_x0 + ci * spacing_x
        base_y = grid_y0 - ri * spacing_y
        obj.location = (base_x, base_y, z_center)
        obj["stone_radius"] = float(radius)
        obj["stone_height"] = float(total_height)
        obj["stone_thickness_mm"] = float(board_stone_thickness_mm)
        obj["stone_finish"] = board_black_finish if s == BLACK else board_white_finish
        obj["stone_material_variant"] = material.name
        radii[ri, ci] = radius

    # A radial limit of 15% of pitch corresponds to approximately 3 mm on a
    # typical 20 mm Go grid. This is a board-wide constrained packing operation,
    # not independent jitter that can make stones intersect.
    offsets = nonoverlap_jitter(state, spacing_x, spacing_y, radii,
                                max_fraction=0.15, rng=rng)
    for ri, ci, obj in ctx["stone_pool"]:
        if int(state[ri, ci]) == EMPTY:
            continue
        obj.location.x = grid_x0 + ci * spacing_x + float(offsets[ri, ci, 0])
        obj.location.y = grid_y0 - ri * spacing_y + float(offsets[ri, ci, 1])

    azimuth = rng.uniform(-58.0, 58.0)
    lens = choose_focal_length_mm(rng)
    camera.data.lens = lens
    # Keep comparable framing for 9x9, 13x13, and 19x19 boards.
    size_factor = max(0.42, max_span / (0.1 * 18.0))
    dist = rng.uniform(4.2, 5.5) * (lens / 48.0) * size_factor
    el = math.radians(elevation)
    az = math.radians(azimuth)
    target = Vector((grid_x0 + span_x / 2.0, grid_y0 - span_y / 2.0, board_top + 0.001))
    camera.location = target + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    roll_degrees, roll_anchor_degrees, roll_offset_degrees = choose_camera_roll(rng)
    roll_radians = math.radians(roll_degrees)
    aim_camera(camera, target, roll_radians)
    # Reframe to guarantee the full N×N grid and leave room for the later
    # barrel/pincushion augmentation. This is especially important for rotated
    # boards and wide-angle perspective, where the corner intersections can clip.
    camera_fit_scale = fit_camera_to_grid(
        ctx, target, frame_width, frame_height, roll_radians,
        margin_fraction=GRID_SAFE_MARGIN_FRACTION,
    )
    actual_camera_distance = float((camera.location - target).length)
    dof_enabled, aperture_fstop, focus_multiplier, dof_profile = choose_depth_of_field(rng)
    camera.data.dof.use_dof = dof_enabled
    camera.data.dof.focus_distance = actual_camera_distance * focus_multiplier
    camera.data.dof.aperture_fstop = aperture_fstop

    # Scene-level illuminant color temperature is modestly warm, neutral, or cool.
    # Blender light colors are scene-linear RGB. This varies illumination while
    # avoiding exaggerated orange/blue casts. Mixed-specular scenes use a few small
    # emitters; diffuse-gradient scenes use only broad sources and world fill.
    for i, light in enumerate(ctx["lights"]):
        if lighting_profile == "diffuse_gradient":
            active = (i < 3) or (i == 3 and rng.random() < 0.45)
            if profile == "normal":
                # Preserve the baseline renderer's v19.7 light powers and source sizes.
                light.data.energy = (rng.uniform(500.0, 950.0) if i < 2 else rng.uniform(260.0, 620.0)) * light_scale
                light.data.size = rng.uniform(0.85, 2.0)
            else:
                # Targeted profiles may use the newer more conservative broad-light setup.
                light.data.energy = (rng.uniform(500.0, 850.0) if i < 2 else rng.uniform(240.0, 520.0)) * light_scale
                light.data.size = rng.uniform(0.95, 2.2)
        elif lighting_profile == "strong_shadow":
            # One small, strong area source plus a small broad fill creates clear,
            # directional cast shadows without making the whole board underexposed.
            active = (i == 0) or (i == 1 and rng.random() < 0.45)
            if i == 0:
                light.data.energy = rng.uniform(760.0, 1180.0) * light_scale
                light.data.size = rng.uniform(0.035, 0.13)
            else:
                light.data.energy = rng.uniform(40.0, 140.0) * light_scale
                light.data.size = rng.uniform(0.8, 2.0)
        else:
            active = (i < 2) or (rng.random() < 0.72)
            if profile == "normal":
                # Preserve the baseline renderer's v19.7 mixed-specular ranges.
                light.data.energy = (rng.uniform(420.0, 900.0) if i < 2 else rng.uniform(180.0, 480.0)) * light_scale
                light.data.size = (rng.uniform(0.035, 0.22) if i == 0 and rng.random() < 0.75
                                   else rng.uniform(0.22, 1.25))
            else:
                light.data.energy = (rng.uniform(420.0, 780.0) if i < 2 else rng.uniform(160.0, 390.0)) * light_scale
                light.data.size = (rng.uniform(0.035, 0.22) if i == 0 and rng.random() < 0.75
                                   else rng.uniform(0.22, 1.35))
        light.hide_render = not active
        # Tiny source-to-source variation is allowed, but the broad color cast is
        # consistent for the whole scene so it teaches temperature adaptation.
        light.data.color = tuple(float(min(1.0, c * rng.uniform(0.98, 1.02)))
                                 for c in temperature_rgb)
        light.location = (rng.uniform(-2.4, 2.4), rng.uniform(-2.4, 2.4), rng.uniform(0.65, 3.6))
        light.rotation_euler = (Vector((0, 0, -0.01)) - light.location).to_track_quat("-Z", "Y").to_euler()
    world_base = rng.uniform(0.28, 0.58)
    ctx["world_bg"].inputs.get("Color").default_value = tuple(
        float(world_base * c) for c in temperature_rgb) + (1.0,)
    if lighting_profile == "diffuse_gradient":
        if profile == "normal":
            # Keep the old baseline world-fill range as well as the direct lights.
            ctx["world_bg"].inputs.get("Strength").default_value = rng.uniform(0.12, 0.30) * light_scale
        else:
            ctx["world_bg"].inputs.get("Strength").default_value = rng.uniform(0.12, 0.28) * light_scale
    elif lighting_profile == "strong_shadow":
        ctx["world_bg"].inputs.get("Strength").default_value = rng.uniform(0.025, 0.075) * light_scale
    else:
        if profile == "normal":
            ctx["world_bg"].inputs.get("Strength").default_value = rng.uniform(0.06, 0.22) * light_scale
        else:
            ctx["world_bg"].inputs.get("Strength").default_value = rng.uniform(0.06, 0.20) * light_scale

    if hdri_images:
        env = scene.world.node_tree.nodes.get("Environment Texture")
        if env is None:
            env = scene.world.node_tree.nodes.new("ShaderNodeTexEnvironment")
            scene.world.node_tree.links.new(env.outputs.get("Color"), ctx["world_bg"].inputs.get("Color"))
        env.image = rng.choice(hdri_images)
        env.image.filepath = env.image.filepath
    # Render using CPU only even if Blender was built with a GPU backend.
    if args.render_engine == "cycles":
        scene.cycles.device = "CPU"
    scene.render.filepath = str(args.out / "images" / f"board_{idx:06d}.png")

    # Force depsgraph/matrix updates before projecting labeled points to pixels.
    bpy.context.view_layer.update()

    # Grid coordinates are generated from board-plane intersections. Row 0 is the far edge.
    point_grid = []
    for r in range(size):
        row = []
        y = grid_y0 - r * spacing_y
        for c in range(size):
            x = grid_x0 + c * spacing_x
            row.append(project_px((x, y, board_top + 0.001), camera, scene,
                                  frame_width, frame_height))
        point_grid.append(row)
    corners = [point_grid[0][0], point_grid[0][-1], point_grid[-1][-1], point_grid[-1][0]]
    if not points_in_safe_frame(np.asarray(point_grid).reshape(-1, 2), frame_width,
                                frame_height, GRID_SAFE_MARGIN_FRACTION):
        raise RuntimeError(
            f"Grid fit validation failed for board_{idx:06d}; at least one grid "
            "intersection is outside the safe frame. No image/labels were written."
        )
    bw, bh = float(ctx["board_width"]), float(ctx["board_height"])
    board_corners = [
        project_px((-bw / 2,  bh / 2, board_top + 0.001), camera, scene, frame_width, frame_height),
        project_px(( bw / 2,  bh / 2, board_top + 0.001), camera, scene, frame_width, frame_height),
        project_px(( bw / 2, -bh / 2, board_top + 0.001), camera, scene, frame_width, frame_height),
        project_px((-bw / 2, -bh / 2, board_top + 0.001), camera, scene, frame_width, frame_height),
    ]
    # Keep a separate target for empty grid points whose board-plane ray is
    # intercepted by another stone. These points are not relabeled as occupied.
    occlusion = empty_point_occlusion(ctx, state)
    scene.render.filepath = str(args.out / "images" / f"board_{idx:06d}.png")
    bpy.ops.render.render(write_still=True)
    image_path = args.out / "images" / f"board_{idx:06d}.png"
    brightness_calibration = calibrate_rendered_board_brightness(
        ctx, image_path, board_corners, profile, rng)
    effective_light_scale = float(light_scale * brightness_calibration.get("lighting_multiplier", 1.0))

    np.save(args.out / "labels" / f"board_{idx:06d}.npy", state.astype(np.uint8))
    np.save(args.out / "occlusion" / f"board_{idx:06d}.npy", occlusion)
    meta = {
        "image": f"images/board_{idx:06d}.png",
        "label": f"labels/board_{idx:06d}.npy",
        "occlusion": f"occlusion/board_{idx:06d}.npy",
        "occluded_empty_points": int(occlusion.sum()),
        "size": size,
        "class_values": {"empty": EMPTY, "black": BLACK, "white": WHITE},
        "width": frame_width,
        "height": frame_height,
        "grid_spacing_ratio_y_over_x": float(spacing_y / spacing_x),
        "grid_spacing_x_model_units": float(spacing_x),
        "grid_spacing_y_model_units": float(spacing_y),
        "grid_line_width_scale": float(ctx["grid_line_width_scale"]),
        "grid_line_width_model_units": float(ctx["line_w"]),
        "grid_line_width_mm_approx": float(ctx["line_w"] * 22.0 / 0.1),
        "grid_line_tone": str(ctx["grid_line_tone"]),
        "grid_line_color_linear": [float(c) for c in ctx["grid_line_color_linear"]],
        "grid_line_height_profile": str(ctx["grid_line_height_profile"]),
        "grid_line_height_model_units": float(ctx["line_h"]),
        "grid_line_width_distribution_note": "consistent board-level line width; ~1mm nominal, with weighted 1.3x, 1.75x, 2x and 3x variants",
        "board_margins_in_grid_intervals": {
            "left": float(ctx["margin_left"] / spacing_x),
            "right": float(ctx["margin_right"] / spacing_x),
            "top": float(ctx["margin_top"] / spacing_y),
            "bottom": float(ctx["margin_bottom"] / spacing_y),
        },
        "stone_profile_type": board_profile,
        "stone_profile_is_uniform_per_board": True,
        "stone_dimensions_are_uniform_per_board": True,
        "stone_radius_model_units": float(board_stone_radius),
        "stone_height_model_units": float(board_stone_height),
        "stone_thickness_mm": float(board_stone_thickness_mm),
        "stone_thickness_is_uniform_per_board": True,
        "stone_thickness_is_shared_between_black_and_white": True,
        "stone_thickness_reference_grid_pitch_mm": 22.0,
        "board_thickness_profile": str(ctx["board_thickness_profile"]),
        "board_thickness_mm": float(ctx["board_thickness_mm"]),
        "board_thickness_model_units": float(ctx["board_thickness"]),
        "board_top_plane_z_model_units": 0.0,
        "wood_grain_orientation": str(wood_grain.get("orientation", "unknown")),
        "wood_grain_rotation_deg": float(wood_grain.get("rotation_deg", 0.0)),
        "stone_finish_type": {"black": board_black_finish, "white": board_white_finish},
        "black_stone_finish_type": board_black_finish,
        "white_stone_finish_type": board_white_finish,
        "stone_finish_is_uniform_within_each_color_set": True,
        "black_white_finish_can_differ": True,
        "stone_geometry_shared_between_colors": True,
        "stone_material_parameters_sampled_independently_by_color": True,
        "stone_materials_are_uniform_by_color_per_board": True,
        "black_stone_material_name": board_black_material.name,
        "white_stone_material_name": board_white_material.name,
        "black_stone_base_color_linear": board_black_color,
        "white_stone_base_color_linear": board_white_color,
        "black_stone_roughness": float(board_black_material.get("stone_roughness", 0.0)),
        "white_stone_roughness": float(board_white_material.get("stone_roughness", 0.0)),
        "black_stone_specular": float(board_black_material.get("stone_specular", 0.0)),
        "white_stone_specular": float(board_white_material.get("stone_specular", 0.0)),
        "black_stone_coat": float(board_black_material.get("stone_coat", 0.0)),
        "white_stone_coat": float(board_white_material.get("stone_coat", 0.0)),
        "black_stone_coat_roughness": float(board_black_material.get("stone_coat_roughness", 0.0)),
        "white_stone_coat_roughness": float(board_white_material.get("stone_coat_roughness", 0.0)),
        "stone_jitter_max_grid_fraction": 0.15,
        "stone_jitter_max_equivalent_mm_at_20mm_pitch": 3.0,
        "stone_jitter_constraint": "jointly relaxed XY positions; occupied stones do not overlap; jitter is radial and bounded relative to each intersection",
        "grid_corners_px": corners,
        "grid_points_px": point_grid,
        "board_corners_px": board_corners,
        "board_corner_order": "world +y/-y perimeter: (-x,+y), (+x,+y), (+x,-y), (-x,-y)",
        "camera_elevation_deg": elevation,
        "generation_profile": requested_profile,
        "difficulty_profile": profile,
        "lighting_profile": lighting_profile,
        "exposure_policy": "raw Blender EV is recorded separately from post-camera EV; targeted underexposed/dim/very-dim scenes use measured sRGB board-top luminance targets and, if needed, rerender after scaling all area lights and world strength together; baseline exposure and board geometry/wood-grain policies remain legacy",
        "camera_elevation_distribution": ("targeted oblique profile: uniform 17-38 degrees above board plane" if profile == "oblique" else "25-35:8%; 35-45:12%; 45-55:18%; 55-65:22%; 65-78:24%; 78-89.9:14%; exactly 90:2%"),
        "camera_azimuth_deg": azimuth,
        "camera_roll_deg": roll_degrees,
        "camera_roll_anchor_deg": roll_anchor_degrees,
        "camera_roll_offset_from_cardinal_deg": roll_offset_degrees,
        "camera_roll_distribution": "four equally likely cardinal orientations 0/90/180/270; 75% within +/-10deg, 25% within +/-10..30deg",
        "camera_frame_orientation": "landscape_or_portrait_native_resolution; independently randomized from camera roll",
        "camera_fit_scale": camera_fit_scale,
        "camera_distance_model_units_after_fit": actual_camera_distance,
        "grid_safe_frame_margin_fraction": GRID_SAFE_MARGIN_FRACTION,
        "grid_inside_safe_frame": True,
        "projected_grid_bounds_px": {
            "min_x": float(np.min(np.asarray(point_grid)[:, :, 0])),
            "max_x": float(np.max(np.asarray(point_grid)[:, :, 0])),
            "min_y": float(np.min(np.asarray(point_grid)[:, :, 1])),
            "max_y": float(np.max(np.asarray(point_grid)[:, :, 1])),
        },
        "camera_lens_mm": lens,
        "illumination_color_temperature_class": temperature_class,
        "illumination_color_temperature_kelvin": int(temperature_kelvin),
        "illumination_rgb_linear": [float(c) for c in temperature_rgb],
        "render_exposure_ev": exposure_ev,
        "render_exposure_class": exposure_class,
        "render_exposure_stage": "Blender scene view_settings.exposure, applied before raw PNG is saved; later post EV is separate and never brightens the raw render",
        "render_light_scale_requested": light_scale,
        "render_light_scale": effective_light_scale,
        "board_luminance_calibration": brightness_calibration,
        "board_wood_tone": str(ctx["board"].active_material.get("wood_tone", "unknown")),
        "board_grain_orientation": str(wood_grain.get("orientation", "unknown")),
        "board_grain_rotation_deg": float(wood_grain.get("rotation_deg", 0.0)),
        "board_surface_profile": str(ctx["board"].active_material.get("board_surface_profile", "satin_wood_no_glass_clearcoat")),
        "board_surface_roughness": float(ctx["board"].active_material.get("surface_roughness", 0.0)),
        "board_surface_coat": float(ctx["board"].active_material.get("surface_coat", 0.0)),
        "board_surface_coat_roughness": float(ctx["board"].active_material.get("surface_coat_roughness", 0.0)),
        "stone_finish_counts": {
            "black": {name: sum(1 for _r, _c, ob in ctx["stone_pool"]
                                if not ob.hide_render and int(state[_r, _c]) == BLACK
                                and ob.get("stone_finish") == name)
                      for name, _weight in ctx["finish_weights"]},
            "white": {name: sum(1 for _r, _c, ob in ctx["stone_pool"]
                                if not ob.hide_render and int(state[_r, _c]) == WHITE
                                and ob.get("stone_finish") == name)
                      for name, _weight in ctx["finish_weights"]},
        },
        "stone_profile_counts": {name: sum(1 for _r, _c, ob in ctx["stone_pool"]
                                           if not ob.hide_render and ob.get("stone_profile") == name)
                                  for name in ("convex_convex", "flat_convex")},
        "camera_dof_enabled": bool(camera.data.dof.use_dof),
        "camera_dof_profile": dof_profile,
        "camera_focus_distance": float(camera.data.dof.focus_distance),
        "camera_aperture_fstop": float(camera.data.dof.aperture_fstop),
        "render_engine": args.render_engine,
        "samples": args.samples if args.render_engine == "cycles" else None,
        "density_policy_version": DENSITY_POLICY_VERSION,
        "board_density": float(np.count_nonzero(state) / state.size),
        "board_density_percent": float(100.0 * np.count_nonzero(state) / state.size),
        "black_density_percent": float(100.0 * np.count_nonzero(state == BLACK) / state.size),
        "white_density_percent": float(100.0 * np.count_nonzero(state == WHITE) / state.size),
        "dominant_color_share_of_occupied": (float(max(np.count_nonzero(state == BLACK), np.count_nonzero(state == WHITE)) / max(1, np.count_nonzero(state))) if np.count_nonzero(state) else 0.0),
        **({f"board_{key}": value for key, value in state_chain_stats(state).items()}
           if calibrated_dense_state else {}),
        "seed": args.seed + idx,
        "note": "corners ordered row0-col0, row0-lastcol, lastrow-lastcol, lastrow-col0; all intersections are required inside a 16% safe frame; normal elevations are weighted from 25-90 degrees including exact overhead, while the targeted oblique profile samples 17-38 degrees; camera roll uses 0/90/180/270 degree anchors plus offsets up to 30 degrees; native output may be portrait or landscape; stone tops are physically elevated above board-plane intersections, so their projected centers may be offset after board-plane rectification; baseline board thickness and along-grain texture retain legacy settings, while targeted profiles vary 10-70mm board thickness and along/cross/diagonal/end grain; one stone profile and shared nominal dimensions per board; black and white stone material sets are sampled independently; stone centers jittered up to 15% of grid spacing with non-overlap constraints",
    }
    with (args.out / "meta" / f"board_{idx:06d}.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main():
    args = parse_args()
    if args.challenge_category and args.profile != "challenge":
        raise SystemExit("--challenge-category is valid only with --profile challenge")
    if args.count < 1:
        raise SystemExit("--count must be positive")
    if args.width < 320 or args.height < 240:
        raise SystemExit("Use at least 320x240 renders to preserve stones in oblique views")
    for sub in ("images", "labels", "occlusion", "meta"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    seed_rng = random.Random(args.seed)
    # Make setup deterministic before creating random material palettes.
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32 - 1))
    ctx = create_scene(args, seed_rng)

    hdri_images = []
    if args.hdri_dir and args.hdri_dir.exists():
        supported = {".hdr", ".exr", ".jpg", ".jpeg", ".png"}
        for path in sorted(args.hdri_dir.iterdir()):
            if path.suffix.lower() in supported:
                try:
                    hdri_images.append(bpy.data.images.load(str(path), check_existing=True))
                except Exception as exc:
                    print(f"[warn] Could not load environment map {path}: {exc}")
    for offset in range(args.count):
        idx = args.start_index + offset
        sample_seed = args.seed + idx * 104729
        rng = np.random.default_rng(sample_seed)
        random.seed(sample_seed)
        np.random.seed(sample_seed % (2**32 - 1))
        profile = (args.challenge_category if args.challenge_category
                   else resolve_generation_profile(args.profile, idx))
        state = random_state(args.size, rng, profile=profile)
        print(f"[render] {idx + 1}/{args.start_index + args.count}: board_{idx:06d}.png profile={profile}", flush=True)
        randomize_frame(ctx, state, rng, idx, args, hdri_images,
                        profile=profile, requested_profile=args.profile)
        # Replace metadata seed with per-image seed for exact reproducibility.
        meta_path = args.out / "meta" / f"board_{idx:06d}.json"
        if args.save_blend and offset == 0:
            bpy.ops.wm.save_as_mainfile(filepath=str(args.out / "first_sample.blend"))
        # Store the seed after rendering for reproducibility.
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["seed"] = sample_seed
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Done. Raw renders, labels and metadata: {args.out.resolve()}")


if __name__ == "__main__":
    main()
