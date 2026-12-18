"""Run with blender -b --factory-startup --python-exit-code 1 -P check_stochastic.py."""
import runpy
import tempfile
from pathlib import Path

import bpy

build = runpy.run_path(str(Path(__file__).with_name("surfaces.py")))["_surface_material"]
with tempfile.TemporaryDirectory() as folder:
    paths = {}
    for kind in ("nor_gl", "arm", "diff"):
        image = bpy.data.images.new(kind, 4, 4)
        paths[kind] = str(Path(folder) / (kind + ".png"))
        image.filepath_raw = paths[kind]
        image.file_format = "PNG"
        image.save()
    for grain in ("none", "u", "v"):
        entry = dict(roughness=0.5, metallic=0, repeat={"kind": "stochastic"}, grain=grain)
        mat = build(bpy, grain, entry, paths["diff"], paths)
        nodes = list(mat.node_tree.nodes)
        images = [n for n in nodes if n.type == "TEX_IMAGE"]
        assert len(images) == 12
        assert len({n.inputs["Vector"].links[0].from_node for n in images}) == 4
        assert sum(n.type == "VECTOR_ROTATE" and n.invert for n in nodes) == (4 if grain == "none" else 0)
        assert all(link.is_valid for link in mat.node_tree.links)
print("Stochastic material checks passed")
