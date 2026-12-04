import bpy
import logging
from .server import server_instance
from .bridge import load_ifc, export_ifc
from .preferences import get_preferences
from .origin_policy import split_entries

logger = logging.getLogger(__name__)

class LiteStepStartServerOperator(bpy.types.Operator):
    """Start the Lite-STEP WebSocket server"""
    bl_idname = "litestep.start_server"
    bl_label = "Start Server"

    @classmethod
    def poll(cls, context):
        return not server_instance.is_running()

    def execute(self, context):
        prefs = get_preferences(context)
        port = prefs.port if prefs else 9876
        
        origins = split_entries(prefs.allowed_origins) if prefs else []

        server_instance.on_file_received = load_ifc
        server_instance.start(port=port, version="1.3", allowed_origins=origins)

        for problem in server_instance.rejected_origins:
            self.report({'WARNING'}, f"Lite-STEP: ignored allowed-origin entry {problem}")
        self.report({'INFO'}, f"Lite-STEP Server started on port {port}")
        return {'FINISHED'}

class LiteStepStopServerOperator(bpy.types.Operator):
    """Stop the Lite-STEP WebSocket server"""
    bl_idname = "litestep.stop_server"
    bl_label = "Stop Server"

    @classmethod
    def poll(cls, context):
        return server_instance.is_running()

    def execute(self, context):
        server_instance.stop()
        self.report({'INFO'}, "Lite-STEP Server stopped")
        return {'FINISHED'}

class LiteStepApplySurfacesOperator(bpy.types.Operator):
    """Texture the loaded model from the surfaces file the Lite-STEP compile wrote beside its IFC"""
    bl_idname = "litestep.apply_surfaces"
    bl_label = "Apply Lite-STEP Surfaces"

    @classmethod
    def poll(cls, context):
        from .surfaces import current_sidecar, loaded_ifc_path
        return current_sidecar(context.scene, loaded_ifc_path()) is not None

    def execute(self, context):
        from .surfaces import SurfacesError, apply, current_sidecar, loaded_ifc_path, remember
        ifc = loaded_ifc_path()
        sidecar = current_sidecar(context.scene, ifc)
        if sidecar is None:
            self.report({'ERROR'}, "Lite-STEP surfaces: no .surfaces.json for the loaded IFC")
            return {'CANCELLED'}
        try:
            report = apply(sidecar)
            remember(context.scene, ifc, sidecar)
        except SurfacesError as e:
            self.report({'ERROR'}, f"Lite-STEP surfaces: {e}")
            return {'CANCELLED'}
        for slug, why in report["refused"].items():
            self.report({'WARNING'}, f"Lite-STEP surfaces: texture {slug} refused: {why}")
        self.report({'INFO'}, f"Lite-STEP surfaces: {report['textured']} textured, {len(report['flat'])} left flat")
        return {'FINISHED'}


classes = (
    LiteStepStartServerOperator,
    LiteStepStopServerOperator,
    LiteStepApplySurfacesOperator,
)

def register():
    for cls in classes:
        bpy.utils.register_class(cls)

def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
