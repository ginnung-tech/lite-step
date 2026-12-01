"""An example solver: warm air spreading from one spot. Copy it to start your own.

It is started with the run folder as its working directory, and that is all it is given.
Everything it may read is in ``in/``; everything it writes goes to ``out/``. It needs only NumPy.
A solver in Rust or C# does the same with the same files.
"""
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np

run = Path.cwd()
scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
grid = json.loads((run / "in" / "model" / "voxels.json").read_text(encoding="utf-8"))
solid = np.load(run / "in" / "model" / grid["file"]) == 1
inputs = scenario["inputs"]          # the runner filled in the defaults of solver.json
warm, start = float(inputs["source_temp_c"]), float(inputs["start_temp_c"])
frames = max(2, min(200, int(inputs["frames"])))     # the schema says 2 to 200; a solver still bounds its own loops

origin, cell = np.array(grid["origin"]), grid["cellM"]
spot = tuple(int(v) for v in np.floor((np.array(inputs["source"]) - origin) / cell))
if any(i < 0 or i >= n for i, n in zip(spot, solid.shape)) or solid[spot]:
    sys.exit(f"the warm spot {inputs['source']} is outside the grid or inside something solid")

temp = np.full(solid.shape, float(start))
(run / "out" / "temperature").mkdir(parents=True, exist_ok=True)
SCALE, NO_DATA = 0.01, 65535         # stored as whole hundredths of a degree above the offset
offset = min(start, warm)
# A wall neither takes nor gives heat: each cell averages with its open neighbours only.
open_pad = np.pad(~solid, 1, mode="constant", constant_values=False)
with (run / "out" / "progress.jsonl").open("w", encoding="utf-8") as progress:
    for frame in range(frames):
        temp[spot] = warm
        raw = np.round((temp - offset) / SCALE).astype("<u2")
        raw[solid] = NO_DATA          # the largest value means "no data": here, a wall
        buffer = io.BytesIO()
        np.save(buffer, raw)
        (run / "out" / "temperature" / f"{frame:05d}.npy.gz").write_bytes(gzip.compress(buffer.getvalue(), mtime=0))
        progress.write(json.dumps({"t": frame * 60.0, "of": (frames - 1) * 60.0, "note": "diffusing"}) + "\n")
        for _ in range(20):
            padded = np.pad(temp, 1, mode="edge")
            total, count = np.zeros_like(temp), np.zeros_like(temp)
            for axis in range(3):
                for shift in (-1, 1):
                    near_open = np.roll(open_pad, shift, axis=axis)[1:-1, 1:-1, 1:-1]
                    total += np.where(near_open, np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1], 0.0)
                    count += near_open
            temp = np.where(solid | (count == 0), temp, 0.4 * temp + 0.6 * total / np.maximum(count, 1))
            temp[spot] = warm     # the spot keeps heating

result = {
    "result": "1.0", "runId": info["runId"], "title": scenario["title"],
    "sim": {"solver": info["solver"]["id"], "version": info["solver"]["version"], "solverSha256": info["solver"]["sha256"],
            "level": info["level"], "method": info["solver"]["method"], "scenario": scenario["name"],
            "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
            "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": 0.0},
    "frame": "z-up", "units": "m",
    "time": {"t0": 0.0, "dt": 60.0, "frames": frames, "complete": True},
    "compression": "gzip",
    "grid": {"origin": grid["origin"], "cellM": cell, "shape": grid["shape"]},
    "items": [{"id": "temperature", "kind": "field", "on": "grid", "quantity": "air_temperature", "unit": "degC",
               "dtype": "<u2", "scale": SCALE, "offset": offset, "range": [min(start, warm), max(start, warm)]}],
}
(run / "out" / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
