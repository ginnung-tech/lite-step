"""A starter solver (contract sim-solver 1.10): replace what it computes, keep what it reads and writes.

It reads the run folder the runner made (its working directory):
  in/run.json       the run's id, level and hashes, and this solver's id, version, hash and method
  in/scenario.json  the scenario, with every input filled in (defaults included)
  in/model/*.json   the model exports solver.json's "needs" asked for (here: spaces.json)
and writes out/: one item per output solver.json declares, and out/result.json last, naming them.
Here: every room's air over one day, an hour a frame, swinging around inside_c by swing_c.
Run it with `lite-step sim run <scenario>`; the runner checks out/ against the contract.
"""
import json
import math
import struct
import sys
import time
from pathlib import Path

HOURS = 24


def npy_f4(rows: list) -> bytes:
    """A float32 array in the .npy format (version 1.0), little-endian, C order: shape (len(rows), len(rows[0]))."""
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }" % (len(rows), len(rows[0]))
    header += " " * (63 - (10 + len(header)) % 64) + "\n"      # the data starts on a 64-byte boundary
    data = b"".join(struct.pack("<%df" % len(row), *row) for row in rows)
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin-1") + data


def write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    started = time.perf_counter()
    run = Path.cwd()
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    spaces = json.loads((run / "in" / "model" / "spaces.json").read_text(encoding="utf-8"))
    inside, swing = float(scenario["inputs"]["inside_c"]), float(scenario["inputs"]["swing_c"])
    if not spaces["items"]:
        sys.exit("spaces: the model has no rooms (IfcSpace): there is nothing to give a temperature")

    rooms = []
    for room in spaces["items"]:
        xs, ys = [p[0] for p in room["outline"]], [p[1] for p in room["outline"]]
        rooms.append({"ref": room["ref"], "globalId": room["globalId"],
                      "boxM": {"min": [min(xs), min(ys), room["floorM"]], "max": [max(xs), max(ys), room["floorM"] + room["heightM"]]}})
    # What a solver computes goes here. Each frame is an hour; each column a room, in the order of air/spaces.json.
    rows = [[inside + swing * math.sin(2.0 * math.pi * (h - 9) / HOURS)] * len(rooms) for h in range(HOURS)]
    stored = [struct.unpack("<f", struct.pack("<f", v))[0] for row in rows for v in row]   # the range is of what is stored
    low, high = min(stored), max(stored)

    out = run / "out"
    write_json(out / "air" / "spaces.json", rooms)
    (out / "air" / "frames.npy").write_bytes(npy_f4(rows))
    events = [{"t": 0.0, "kind": "assumed", "text": f"a starter solver: every room follows the same day around {inside:g} °C"}]
    # An event's t is in seconds, as the frames' time is: the last frame is at (HOURS - 1) hours.
    events += [{"t": (HOURS - 1) * 3600.0, "kind": "room", "ref": r["ref"], "text": f"{r['ref']}: {high:.1f} °C at its warmest"} for r in rooms]
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    solver = info["solver"]
    write_json(out / "result.json", {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"], "level": info["level"],
                "method": solver["method"], "scenario": scenario["name"], "scenarioSha256": info["scenarioSha256"],
                "modelCommit": info["modelCommit"], "inputsSha256": info["inputsSha256"], "device": "cpu",
                "wallS": round(time.perf_counter() - started, 3)},
        "frame": "z-up", "units": "m", "storeys": spaces["storeys"],
        "time": {"t0": 0.0, "dt": 3600.0, "frames": HOURS, "complete": True},
        "compression": "none", "grid": None,
        "items": [{"id": "air", "kind": "field", "on": "space", "quantity": "air_temperature", "unit": "degC", "dtype": "<f4",
                   "scale": 1.0, "offset": 0.0, "range": [low, high], "spaces": "air/spaces.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]})


if __name__ == "__main__":
    main()
