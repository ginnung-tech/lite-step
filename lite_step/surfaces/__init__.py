"""Surfaces: textures on Lite-STEP materials, and where their lines run.

- ``mapping``: vertex and face normal to UV. Standard library only, so the
  native bundler and the Blender extension can import the one implementation.
- ``sidecar``: the strict reader and writer of ``<ifc stem>.surfaces.json``.
- ``resolve``: the compile's side: a lay word to a frame per element.
- ``bundled``: provenance of the textures shipped in ``lite_step/assets/textures``.
- ``lock``: the strict reader and writer of a project's ``textures/textures.lock.json``
  (``lite-step textures add``).

Nothing is imported here: ``lite_step.surfaces.mapping`` must stay free of
pydantic and ifcopenshell.
"""
