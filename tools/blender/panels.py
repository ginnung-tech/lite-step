import bpy
from .server import server_instance

class View3dLiteStepPanel(bpy.types.Panel):
    """Lite-STEP Integration Panel"""
    bl_label = "Lite-STEP"
    bl_idname = "VIEW3D_PT_litestep_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Lite-STEP"

    def draw(self, context):
        layout = self.layout

        # Ginnung: the computer's sign-in, and a project's model without a web page
        from .ginnung_ops import state as ginnung_state
        box_g = layout.box()
        box_g.label(text="Ginnung:", icon='URL')
        sign_in = ginnung_state["sign_in"]
        account = ginnung_state["account"]
        if sign_in is not None:
            if sign_in.code:
                box_g.label(text=f"Code: {sign_in.code[0]}", icon='KEY_HLT')
                box_g.label(text="Confirm it in the browser that opened")
            else:
                box_g.label(text="Starting the sign-in…", icon='TIME')
            box_g.operator("litestep.ginnung_cancel_sign_in", icon='CANCEL')
        elif account is not None:
            box_g.label(text=account.get("email") or "Signed in", icon='CHECKMARK')
            box_g.operator("litestep.ginnung_open_project", icon='IMPORT')
            box_g.operator("litestep.ginnung_sign_out", icon='UNLINKED')
        else:
            box_g.label(text="Not signed in" if ginnung_state["checked"] else "Checking…", icon='INFO')
            box_g.operator("litestep.ginnung_sign_in", icon='LINKED')
        if ginnung_state.get("opened"):
            box_g.label(text=f"Opened: {ginnung_state['opened']}", icon='FILE')
        if ginnung_state["busy"]:
            box_g.label(text=ginnung_state["busy"], icon='TIME')
        if ginnung_state["problem"]:
            for line in _wrap(ginnung_state["problem"], 48):
                box_g.label(text=line)
        layout.separator()

        # Server Status
        box = layout.box()
        box.label(text="Server Status:")
        
        if server_instance.is_running():
            box.label(text="Running", icon='PLAY')
            box.label(text=f"Port: {server_instance.port}")
            box.label(text=f"Clients: {len(server_instance.active_connections)}")
            box.operator("litestep.stop_server", icon='CANCEL')
        else:
            box.label(text="Stopped", icon='PAUSE')
            box.operator("litestep.start_server", icon='PLAY')

        # Receiver Status
        layout.separator()
        box = layout.box()
        box.label(text="Model Synchronization:")
        if server_instance.is_running():
            box.label(text="Ready to receive IFC pushes", icon='IMPORT')
            box.label(text="Push model from VS Code / CLI")
        else:
            box.label(text="Start server to receive models", icon='INFO')

        # Surfaces: textures from the compile's sidecar, beside the loaded IFC
        layout.separator()
        box_surfaces = layout.box()
        box_surfaces.label(text="Surfaces:", icon='TEXTURE')
        from .surfaces import current_sidecar, loaded_ifc_path
        sidecar = current_sidecar(context.scene, loaded_ifc_path())
        if sidecar is not None:
            import os
            box_surfaces.label(text=os.path.basename(sidecar), icon='FILE')
            box_surfaces.operator("litestep.apply_surfaces", icon='MATERIAL')
            box_surfaces.label(text="Run again after editing an element")
        else:
            box_surfaces.label(text="No .surfaces.json for the loaded IFC", icon='INFO')

        # Presentation Shell (.blend) Status
        layout.separator()
        box_shell = layout.box()
        box_shell.label(text="Presentation Shell (.blend):", icon='SCENE_DATA')
        if bpy.data.is_saved and bpy.data.filepath.endswith(".blend"):
            import os
            bname = os.path.basename(bpy.data.filepath)
            box_shell.label(text=f"Active: {bname}", icon='CHECKMARK')
        else:
            from .bridge import find_blend_template
            found = find_blend_template()
            if found:
                import os
                box_shell.label(text=f"Template: {os.path.basename(found)}", icon='FILE_BLEND')
            else:
                box_shell.label(text="Template: None detected", icon='ERROR')

def _wrap(text, width):
    """Panel labels do not wrap: split a message into lines of about ``width`` characters."""
    lines, line = [], ""
    for word in str(text).split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return (lines + [line])[:6] if line else lines[:6]


classes = (
    View3dLiteStepPanel,
)

def register():
    for cls in classes:
        bpy.utils.register_class(cls)

def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
