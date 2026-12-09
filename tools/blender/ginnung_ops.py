"""Blender operators for Ginnung: Sign In, Sign Out, Open Ginnung Project (spec signed-in-everywhere step 5).

Everything slow (``lite-step auth``, the API, the download) runs on a worker thread; Blender reads
the result from a timer on the main thread, so the UI never waits on the network. The logic lives
in ``ginnung.py`` (no ``bpy``).
"""
import logging
import threading
import webbrowser

import bpy
from bpy.props import EnumProperty

from . import ginnung
from .preferences import get_preferences

logger = logging.getLogger(__name__)

# What the panel shows. Written by the worker threads and the timers, read by draw().
state = {
    "account": None,      # {"email", "api", "deviceName"} when signed in
    "checked": False,     # the account has been asked for at least once
    "problem": None,      # the last thing that went wrong, for the panel
    "sign_in": None,      # the running ginnung.SignIn
    "busy": None,         # a short "what is running" line
    "projects": [],       # [ginnung.Project] from the last list
}


def _api(context=None):
    prefs = get_preferences(context)
    value = (getattr(prefs, "ginnung_api", "") or "").strip() if prefs else ""
    return value or None


def _redraw():
    wm = getattr(bpy.context, "window_manager", None)
    for window in (wm.windows if wm else []):
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _in_background(work, done, busy):
    """Run ``work()`` on a thread; call ``done(result, error)`` on the main thread."""
    box = {}
    state["busy"] = busy

    def run():
        try:
            box["result"] = work()
        except Exception as exc:  # shown to the person; logged with the stack
            logger.warning("Ginnung: %s failed: %s", busy, exc, exc_info=not isinstance(exc, ginnung.GinnungError))
            box["error"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()

    def poll():
        if t.is_alive():
            return 0.2
        state["busy"] = None
        try:
            done(box.get("result"), box.get("error"))
        finally:
            _redraw()
        return None

    bpy.app.timers.register(poll, first_interval=0.2)


def refresh_account(context=None):
    """Ask lite-step who this computer is signed in as (never in draw(): it starts a process)."""
    runner = ginnung.resolve_runner()
    if runner is None:
        state.update(account=None, checked=True, problem=ginnung.NO_RUNNER)
        return
    api = _api(context)

    def done(result, error):
        state["checked"] = True
        if error is not None:
            state.update(account=None, problem=str(error))
        elif result.get("signedIn"):
            state.update(account={"email": result.get("email"), "api": result.get("api"),
                                  "deviceName": result.get("deviceName")}, problem=None)
        else:
            state.update(account=None, problem=None)

    _in_background(lambda: ginnung.status(runner, api), done, "Checking the sign-in…")


class LiteStepGinnungSignInOperator(bpy.types.Operator):
    """Sign this computer in to Ginnung (shared with the terminal and VS Code). Esc cancels"""
    bl_idname = "litestep.ginnung_sign_in"
    bl_label = "Sign In to Ginnung"

    _timer = None
    _opened = False

    @classmethod
    def poll(cls, context):
        return state["sign_in"] is None

    def execute(self, context):
        runner = ginnung.resolve_runner()
        if runner is None:
            self.report({'ERROR'}, ginnung.NO_RUNNER)
            return {'CANCELLED'}
        try:
            state["sign_in"] = ginnung.SignIn(runner, _api(context))
        except ginnung.GinnungError as exc:
            self.report({'ERROR'}, f"Ginnung: {exc}")
            return {'CANCELLED'}
        state["problem"] = None
        self._opened = False
        self._timer = context.window_manager.event_timer_add(0.25, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        s = state["sign_in"]
        if event.type == 'ESC':
            s.cancel()
        if event.type != 'TIMER' and event.type != 'ESC':
            return {'PASS_THROUGH'}
        if s.code and not self._opened:
            self._opened = True
            code, link = s.code
            logger.info("Ginnung: sign-in code %s, confirm at %s", code, link)
            try:
                webbrowser.open(link)
            except Exception as exc:  # the link is in the panel either way
                logger.warning("Ginnung: could not open the browser: %s", exc)
            _redraw()
        if not s.done:
            return {'PASS_THROUGH'}
        context.window_manager.event_timer_remove(self._timer)
        state["sign_in"] = None
        if s.signed_in:
            ev = s.signed_in
            state.update(account={"email": ev.get("email"), "api": ev.get("api"), "deviceName": ev.get("deviceName")},
                         checked=True, problem=None)
            self.report({'INFO'}, f"Ginnung: signed in as {ev.get('email')}")
            _redraw()
            return {'FINISHED'}
        state["problem"] = None if s.error == "cancelled" else s.error
        self.report({'WARNING'} if s.error == "cancelled" else {'ERROR'}, f"Ginnung sign-in: {s.error}")
        _redraw()
        return {'CANCELLED'}


class LiteStepGinnungCancelSignInOperator(bpy.types.Operator):
    """Stop waiting for the sign-in"""
    bl_idname = "litestep.ginnung_cancel_sign_in"
    bl_label = "Cancel"

    @classmethod
    def poll(cls, context):
        return state["sign_in"] is not None

    def execute(self, context):
        state["sign_in"].cancel()
        return {'FINISHED'}


class LiteStepGinnungSignOutOperator(bpy.types.Operator):
    """Sign this computer out of Ginnung: the terminal and VS Code are signed out too"""
    bl_idname = "litestep.ginnung_sign_out"
    bl_label = "Sign Out"

    @classmethod
    def poll(cls, context):
        return state["account"] is not None and state["busy"] is None

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        runner = ginnung.resolve_runner()
        if runner is None:
            self.report({'ERROR'}, ginnung.NO_RUNNER)
            return {'CANCELLED'}
        api = (state["account"] or {}).get("api") or _api(context)

        def done(result, error):
            if error is not None:
                state["problem"] = str(error)
                return
            state.update(account=None, projects=[], problem=result[1])

        _in_background(lambda: ginnung.sign_out(runner, api), done, "Signing out…")
        return {'FINISHED'}


def _project_items(self, context):
    items = [(p.project_id, f"{p.name} ({p.project_id})", "") for p in state["projects"]]
    return items or [("", "No projects", "")]


class LiteStepGinnungOpenProjectOperator(bpy.types.Operator):
    """Download a Ginnung project's model and open it here (no web page needed)"""
    bl_idname = "litestep.ginnung_open_project"
    bl_label = "Open Ginnung Project"

    project: EnumProperty(name="Project", items=_project_items)  # type: ignore

    @classmethod
    def poll(cls, context):
        return state["account"] is not None and state["busy"] is None

    def invoke(self, context, event):
        # The list is one `lite-step auth token` and one GET: about a second, so it is asked here and
        # the dialog opens straight after (an operator started from a timer has no window to open it in).
        runner = ginnung.resolve_runner()
        if runner is None:
            self.report({'ERROR'}, ginnung.NO_RUNNER)
            return {'CANCELLED'}
        api = (state["account"] or {}).get("api") or _api(context)
        try:
            projects = ginnung.with_token(runner, api, lambda t: ginnung.list_projects(t.api, t.token))
        except ginnung.GinnungError as exc:
            _show_error(exc)
            self.report({'ERROR'}, f"Ginnung: {exc}")
            return {'CANCELLED'}
        state["projects"] = projects
        if not projects:
            self.report({'WARNING'}, "Ginnung: this account has no projects yet")
            return {'CANCELLED'}
        self.project = projects[0].project_id
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        if not self.project:
            self.report({'ERROR'}, "Ginnung: no project chosen")
            return {'CANCELLED'}
        runner = ginnung.resolve_runner()
        if runner is None:
            self.report({'ERROR'}, ginnung.NO_RUNNER)
            return {'CANCELLED'}
        api = (state["account"] or {}).get("api") or _api(context)
        project_id = self.project

        def fetch(tok):
            model = ginnung.project_model(tok.api, tok.token, project_id)
            if model is None:
                return None
            return model, ginnung.download_model(model, tok.token, ginnung.cache_dir())

        def done(result, error):
            if error is not None:
                _show_error(error)
                return
            if result is None:
                state["problem"] = f"{project_id} has no model yet: build one in Ginnung first"
                return
            model, path = result
            from .bridge import load_ifc
            logger.info("Ginnung: opening %s v%s (%s) from %s", model.document_id, model.version_index, project_id, path)
            load_ifc(path.read_bytes(), filename=path.name)
            state["problem"] = None
            state["opened"] = f"{project_id} · {model.title} v{model.version_index}"

        _in_background(lambda: ginnung.with_token(runner, api, fetch), done, f"Downloading {project_id}…")
        return {'FINISHED'}


def _show_error(error):
    if isinstance(error, ginnung.NotSignedIn) and error.refused:
        state["account"] = None
    state["problem"] = str(error)


classes = (
    LiteStepGinnungSignInOperator,
    LiteStepGinnungCancelSignInOperator,
    LiteStepGinnungSignOutOperator,
    LiteStepGinnungOpenProjectOperator,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    # Who this computer is signed in as, once Blender is up (a timer: no context during register).
    bpy.app.timers.register(lambda: (refresh_account(), None)[1], first_interval=1.0)


def unregister():
    s = state.get("sign_in")
    if s is not None:
        s.cancel()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
