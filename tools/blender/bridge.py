import bpy
import logging
import os
import tempfile
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL_BLEND = "model.blend"
DEFAULT_MODEL_IFC = "model.ifc"
DEFAULT_EXPORT_IFC = "export.ifc"
EXT_BLEND = ".blend"


def _find_template_from_env() -> Optional[str]:
    env_dir = os.environ.get("LITE_STEP_ASSETS_DIR") or os.environ.get("LITE_STEP_PATH")
    if not env_dir:
        return None
    cand = os.path.join(env_dir, DEFAULT_MODEL_BLEND) if not env_dir.endswith(EXT_BLEND) else env_dir
    if os.path.exists(cand):
        return cand
    cand = os.path.join(env_dir, "lite_step", "assets", DEFAULT_MODEL_BLEND)
    return cand if os.path.exists(cand) else None


def _find_template_relative() -> Optional[str]:
    addon_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(addon_dir, "..", "..", "lite_step", "assets", DEFAULT_MODEL_BLEND),
        os.path.join(addon_dir, "..", "lite_step", "assets", DEFAULT_MODEL_BLEND),
    ]
    for cand in candidates:
        norm = os.path.normpath(cand)
        if os.path.exists(norm):
            return norm
    return None


def _find_template_package_or_home() -> Optional[str]:
    try:
        import lite_step
        if hasattr(lite_step, "__file__") and lite_step.__file__:
            cand = os.path.join(os.path.dirname(lite_step.__file__), "assets", DEFAULT_MODEL_BLEND)
            if os.path.exists(cand):
                return cand
    except Exception:
        pass

    home = os.path.expanduser("~")
    for cand in [
        os.path.join(home, "projects", "lite-step", "lite_step", "assets", DEFAULT_MODEL_BLEND),
        os.path.join(os.getcwd(), "lite_step", "assets", DEFAULT_MODEL_BLEND),
    ]:
        if os.path.exists(cand):
            return cand
    return None


def find_blend_template(preferred_path: Optional[str] = None) -> Optional[str]:
    """
    Locate the presentation shell .blend file (model.blend).
    Checks preferred_path, active Blender file, add-on preferences, and repository assets.
    """
    if (
        isinstance(preferred_path, str)
        and preferred_path.lower().endswith(EXT_BLEND)
        and os.path.exists(preferred_path)
    ):
        return preferred_path

    if bpy.data.is_saved and bpy.data.filepath and bpy.data.filepath.endswith(EXT_BLEND):
        return bpy.data.filepath

    try:
        from .preferences import get_preferences
        prefs = get_preferences()
        if prefs and getattr(prefs, "blend_template", None):
            cand = bpy.path.abspath(prefs.blend_template)
            if os.path.exists(cand):
                return cand
    except Exception:
        pass

    return _find_template_from_env() or _find_template_relative() or _find_template_package_or_home()


def sanitize_filename(filename: Optional[str]) -> str:
    """Validate and sanitize an incoming IFC filename."""
    if not isinstance(filename, str) or not filename.strip():
        return DEFAULT_MODEL_IFC
    cleaned = os.path.basename(filename.replace("\\", "/"))
    if cleaned in ("import.ifc", "output.ifc", ""):
        return DEFAULT_MODEL_IFC
    if not cleaned.lower().endswith(".ifc"):
        raise ValueError("Only .ifc files are accepted.")
    return cleaned


def _resolve_target_paths(filename: str, blend_path: Optional[str]) -> tuple[str, Optional[str]]:
    target_filename = sanitize_filename(filename)
    validated_blend = blend_path if isinstance(blend_path, str) and blend_path.lower().endswith(EXT_BLEND) else None
    target_blend = find_blend_template(validated_blend)
    if target_blend and os.path.exists(target_blend):
        target_ifc_path = os.path.join(os.path.dirname(target_blend), target_filename)
        return target_ifc_path, target_blend
    temp_dir = tempfile.gettempdir()
    return os.path.join(temp_dir, target_filename), None


def _write_ifc_file(target_ifc_path: str, ifc_bytes: bytes) -> None:
    try:
        with open(target_ifc_path, "wb") as f:
            f.write(ifc_bytes)
        print(f"Lite-STEP: Wrote received IFC to {target_ifc_path} ({len(ifc_bytes)} bytes)")
        logger.info(f"Wrote received IFC to {target_ifc_path}")
    except Exception as e:
        print(f"Lite-STEP Error: Failed to write IFC file: {e}")
        logger.exception("Failed to write IFC file")
        raise


def _open_presentation_shell(target_blend: Optional[str]) -> None:
    if not (target_blend and os.path.exists(target_blend)):
        return
    current_fp = os.path.normpath(bpy.data.filepath) if bpy.data.is_saved else ""
    target_fp = os.path.normpath(target_blend)
    if current_fp == target_fp:
        return
    try:
        print(f"Lite-STEP: Opening presentation shell: {target_blend}")
        bpy.ops.wm.open_mainfile(filepath=target_blend)
    except Exception as e:
        print(f"Lite-STEP Warning: Could not open {target_blend}: {e}")
        logger.exception("Could not open presentation shell")


def _import_ifc_scene(target_ifc_path: str) -> None:
    if hasattr(bpy.ops.bim, "load_project"):
        try:
            print(f"Lite-STEP: Loading project into .blend scene via Bonsai: {target_ifc_path}")
            bpy.ops.bim.load_project(filepath=target_ifc_path)
            print(f"Lite-STEP: Successfully loaded {target_ifc_path} into Blender scene.")
            logger.info(f"Successfully loaded {target_ifc_path} via Bonsai.")
        except Exception as e:
            print(f"Lite-STEP Error: Bonsai load_project error: {e}")
            logger.exception("Bonsai load_project error")
    elif hasattr(bpy.ops.import_scene, "ifc"):
        try:
            bpy.ops.import_scene.ifc(filepath=target_ifc_path)
        except Exception:
            logger.exception("Import IFC error")
    else:
        print("Lite-STEP Error: Bonsai add-on (bpy.ops.bim.load_project) is not available. Please install and enable Bonsai.")
        logger.error("Bonsai add-on is not available. Cannot load IFC.")


def _wire_scene_properties(target_ifc_path: str) -> None:
    if hasattr(bpy.context.scene, "BIMProjectProperties"):
        bpy.context.scene.BIMProjectProperties.ifc_file = target_ifc_path

    css_dir = os.path.dirname(target_ifc_path)
    css_path = os.path.join(css_dir, "styles", "lite-step.css")
    if not os.path.exists(css_path):
        css_path = os.path.join(css_dir, "model.css")
    if os.path.exists(css_path) and hasattr(bpy.context.scene, "BIMDrawingProperties"):
        bpy.context.scene.BIMDrawingProperties.css_file = css_path
        print(f"Lite-STEP: Wired stylesheet: {css_path}")


def _execute_embedded_sidecars(target_ifc_path: str) -> None:
    from .preferences import get_preferences
    prefs = get_preferences()
    can_exec = prefs and getattr(prefs, "execute_embedded_scripts", False)
    if not can_exec or "init_sidecars.py" not in bpy.data.texts:
        return
    try:
        script_src = bpy.data.texts["init_sidecars.py"].as_string()
        exec(script_src, {"bpy": bpy, "__file__": target_ifc_path})
        print("Lite-STEP: Executed embedded init_sidecars.py from .blend shell.")
    except Exception as e:
        print(f"Lite-STEP: Warning executing init_sidecars.py: {e}")
        logger.exception("Warning executing embedded init_sidecars.py")


def _remap_materials_to_pbr() -> None:
    remapped_count = 0
    for obj in bpy.data.objects:
        if not obj.data or not hasattr(obj.data, "materials"):
            continue
        for slot_idx, mat in enumerate(obj.data.materials):
            if not mat:
                continue
            base_name = mat.name.split(".")[0]
            if base_name in bpy.data.materials and mat.name != base_name:
                obj.data.materials[slot_idx] = bpy.data.materials[base_name]
                remapped_count += 1
    if remapped_count > 0:
        print(f"Lite-STEP: Remapped {remapped_count} material slots to master PBR materials.")


def _apply_surfaces(target_ifc_path: str, surfaces_path: Optional[str] = None) -> None:
    """Texture the model from the compile's surfaces file: the one a local push named, else the one
    beside the IFC. A push from a web page names none and carries the IFC alone, so the model then
    keeps its flat colours."""
    from .surfaces import SurfacesError, apply, sidecar_for
    named = isinstance(surfaces_path, str) and surfaces_path.lower().endswith(".surfaces.json")
    sidecar = surfaces_path if named else sidecar_for(target_ifc_path)
    if not os.path.isfile(sidecar):
        if named:
            print(f"Lite-STEP Warning: the push named a surfaces file that is not there: {sidecar}")
        return
    try:
        apply(sidecar)
    except SurfacesError as e:
        print(f"Lite-STEP Warning: surfaces not applied: {e}")
        logger.warning("surfaces not applied: %s", e)


def _set_shading_material_preview() -> None:
    for area in bpy.context.screen.areas:
        if area.type != 'VIEW_3D':
            continue
        for space in area.spaces:
            if space.type == 'VIEW_3D':
                space.shading.type = 'MATERIAL'


def _run_post_load_setup(target_ifc_path: str, surfaces_path: Optional[str] = None) -> None:
    try:
        _wire_scene_properties(target_ifc_path)
        _execute_embedded_sidecars(target_ifc_path)
        _remap_materials_to_pbr()
        _apply_surfaces(target_ifc_path, surfaces_path)
        _set_shading_material_preview()
    except Exception as e:
        print(f"Lite-STEP Warning: Post-load setup error: {e}")
        logger.exception("Post-load setup error")


def load_ifc(ifc_bytes: bytes, filename: str = DEFAULT_MODEL_IFC, blend_path: Optional[str] = None,
             surfaces_path: Optional[str] = None) -> None:
    """
    Save the IFC bytes and load it into Blender via the presentation shell .blend file.
    
    1. Locates or opens the model.blend presentation shell (with sky, sun, and PBR materials).
    2. Writes the incoming IFC into the .blend file directory so textures and styles resolve.
    3. Loads the project into the scene via Bonsai.
    4. Executes init_sidecars.py (if enabled) and binds master PBR shaders to imported geometry.
    """
    target_ifc_path, target_blend = _resolve_target_paths(filename, blend_path)
    _write_ifc_file(target_ifc_path, ifc_bytes)

    def do_load() -> None:
        _open_presentation_shell(target_blend)
        _import_ifc_scene(target_ifc_path)
        _run_post_load_setup(target_ifc_path, surfaces_path)
        return None

    bpy.app.timers.register(do_load)


def export_ifc(filename: str = DEFAULT_EXPORT_IFC) -> bytes:
    """
    Export the current Blender scene to an IFC file via Bonsai.
    This must be called from the main thread (e.g. within an operator).
    Returns the raw bytes of the exported IFC.
    """
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, filename)

    if hasattr(bpy.ops.export_ifc, "ifc"):
        try:
            bpy.ops.export_ifc.ifc(filepath=temp_path)
            logger.info(f"Successfully exported scene to {temp_path} via Bonsai.")
            if os.path.exists(temp_path):
                with open(temp_path, "rb") as f:
                    return f.read()
            logger.error("Exported IFC file was not found.")
        except Exception:
            logger.exception("Bonsai export error")
    else:
        logger.error("Bonsai add-on is not available. Cannot export IFC.")

    return b""
