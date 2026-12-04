"""
Build the model.blend presentation shell for the Lite-STEP IFC model.
Executed via (an isolated Blender user folder, so nothing of the person's own setup is read or reset):
    BLENDER_USER_CONFIG=<tmp>/config BLENDER_USER_SCRIPTS=<tmp>/scripts     blender -b --factory-startup --python lite_step/tests/tools/build_blend_scene.py

The shell holds a sky, a sun and the embedded init_sidecars.py, and NO materials. It used to hold a
box-mapped "master" material per textured registry entry plus two tables of texture scales (one
here, one in init_sidecars.py), from before the compile wrote ``<name>.surfaces.json``. Those
duplicated the registry's sizes and disagreed with them; the textures now come only from the
surfaces file (tools/blender/surfaces.py), laid the way the compile resolved them.
"""

import math
import sys
from pathlib import Path

# Resolve repo root relative to this script, ensuring paths resolve regardless of CWD
ROOT = Path(__file__).resolve().parents[3]

try:
    import bpy  # noqa: E402
except ImportError:
    bpy = None


def setup_scene():
    if bpy is None:
        raise RuntimeError("setup_scene must be executed within Blender (bpy not found)")
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'

    # 1. Setup World with Golden Hour Atmospheric Sky
    world = bpy.data.worlds.new("GoldenHour_World")
    scene.world = world
    world_tree = world.node_tree
    world_tree.nodes.clear()

    node_out = world_tree.nodes.new(type='ShaderNodeOutputWorld')
    node_out.location = (500, 0)

    node_bg = world_tree.nodes.new(type='ShaderNodeBackground')
    node_bg.location = (250, 0)
    node_bg.inputs['Strength'].default_value = 1.0

    try:
        node_sky = world_tree.nodes.new(type='ShaderNodeTexSky')
        node_sky.location = (0, 0)
        # In Blender 5.2, multiple scattering atmospheric model
        node_sky.sky_type = 'MULTIPLE_SCATTERING'
        node_sky.sun_elevation = math.radians(11.0)
        node_sky.sun_rotation = math.radians(130.0)
        node_sky.altitude = 0.0
        node_sky.air_density = 1.0
        node_sky.aerosol_density = 1.5
        node_sky.ozone_density = 1.0
        world_tree.links.new(node_sky.outputs['Color'], node_bg.inputs['Color'])
        print("[Lite-STEP] Configured MULTIPLE_SCATTERING golden hour sky.")
    except Exception as e:  # noqa: BLE001
        print("[Lite-STEP] Fallback to atmospheric background color:", e)
        node_bg.inputs['Color'].default_value = (0.95, 0.75, 0.55, 1.0)

    world_tree.links.new(node_bg.outputs['Background'], node_out.inputs['Surface'])

    # 2. Setup Lighting Rig Collection
    lighting_col = bpy.data.collections.new("Auto_Lighting")
    scene.collection.children.link(lighting_col)

    # Golden Hour Sun
    sun_data = bpy.data.lights.new(name="GoldenHour_Sun", type='SUN')
    sun_data.energy = 5.0
    sun_data.color = (1.0, 0.72, 0.42)  # ~3200K warm golden sunlight
    sun_data.angle = math.radians(2.0)   # Soft penumbra

    sun_obj = bpy.data.objects.new("GoldenHour_Sun", sun_data)
    sun_obj.location = (0, 0, 25)
    rot_x = math.radians(90.0 - 11.0)
    rot_z = math.radians(130.0)
    sun_obj.rotation_euler = (rot_x, 0.0, rot_z)
    lighting_col.objects.link(sun_obj)

    assets_dir = (ROOT / "lite_step" / "assets").resolve()

    # 3. Embedded Setup Script init_sidecars.py
    script_text = """\
# init_sidecars.py — Automatic setup script for Lite-STEP Bonsai / Blender presentation shell
import bpy
import math
from pathlib import Path
from mathutils import Vector

def sync_sidecars():
    blend_dir = Path(bpy.path.abspath("//"))
    ifc_path = blend_dir / "model.ifc"
    css_path = blend_dir / "styles" / "lite-step.css"
    if not css_path.exists():
        fallback = blend_dir / "lite-step.css"
        if fallback.exists():
            css_path = fallback

    # Wire IFC project path into Bonsai if available
    if hasattr(bpy.context.scene, "BIMProjectProperties"):
        props = bpy.context.scene.BIMProjectProperties
        if not props.ifc_file and ifc_path.exists():
            props.ifc_file = str(ifc_path)
            print(f"[Lite-STEP] Wired IFC path: {ifc_path}")

    # Wire CSS path into Bonsai Drawing Properties
    if hasattr(bpy.context.scene, "BIMDrawingProperties"):
        draw_props = bpy.context.scene.BIMDrawingProperties
        if css_path.exists():
            draw_props.css_file = str(css_path)
            print(f"[Lite-STEP] Wired CSS path: {css_path}")

def clear_existing_rig(collection_name="Auto_Lighting"):
    col = bpy.data.collections.get(collection_name)
    if col:
        for obj in list(col.objects):
            if obj.type == 'LIGHT' and obj.name != "GoldenHour_Sun":
                bpy.data.objects.remove(obj, do_unlink=True)
    else:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)
    return col

def add_space_interior_lights(collection):
    spaces = [
        o for o in bpy.data.objects 
        if "IfcSpace" in o.name or (hasattr(o, "BIMObjectProperties") and o.BIMObjectProperties.ifc_definition_id)
    ]
    if not spaces:
        spaces = [o for o in bpy.data.objects if o.type == 'MESH' and "Storey" in o.name]

    for obj in spaces:
        try:
            bbox_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            min_x = min(c.x for c in bbox_corners)
            max_x = max(c.x for c in bbox_corners)
            min_y = min(c.y for c in bbox_corners)
            max_y = max(c.y for c in bbox_corners)
            min_z = min(c.z for c in bbox_corners)
            max_z = max(c.z for c in bbox_corners)

            center_x = (min_x + max_x) / 2.0
            center_y = (min_y + max_y) / 2.0
            mount_z = max_z - 0.20

            light_data = bpy.data.lights.new(name=f"Light_{obj.name}", type='POINT')
            light_data.energy = 60.0
            light_data.color = (1.0, 0.62, 0.35)  # ~2700K warm indoor glow
            light_data.shadow_soft_size = 0.2

            light_obj = bpy.data.objects.new(f"Light_{obj.name}", light_data)
            light_obj.location = (center_x, center_y, mount_z)
            collection.objects.link(light_obj)
        except Exception:
            pass

def run_lighting_rig():
    rig_col = clear_existing_rig()
    add_space_interior_lights(rig_col)

# Execute setup
sync_sidecars()
run_lighting_rig()

# Register handler for future file loads
if sync_sidecars not in bpy.app.handlers.load_post:
    bpy.app.handlers.load_post.append(sync_sidecars)
"""

    text_block = bpy.data.texts.new(name="init_sidecars.py")
    text_block.write(script_text)
    text_block.use_module = True

    out_blend = (assets_dir / "model.blend").resolve()
    # Uncompressed, so a test can read the file's ID names without Blender.
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=False)
    print(f"[Lite-STEP] Successfully created {out_blend} ({out_blend.stat().st_size} bytes)")
    sys.exit(0)


if __name__ == "__main__":
    setup_scene()
