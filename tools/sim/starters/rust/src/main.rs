//! A starter solver (contract sim-solver 1.10): replace what it computes, keep what it reads and writes.
//!
//! It reads the run folder the runner made (its working directory):
//!   in/run.json       the run's id, level and hashes, and this solver's id, version, hash and method
//!   in/scenario.json  the scenario, with every input filled in (defaults included)
//!   in/model/*.json   the model exports solver.json's "needs" asked for (here: spaces.json)
//! and writes out/: one item per output solver.json declares, and out/result.json last, naming them.
//! Here: every room's air over one day, an hour a frame, swinging around inside_c by swing_c.
//! Run it with `lite-step sim run <scenario>`; the runner checks out/ against the contract.

use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::process::exit;
use std::time::Instant;

const HOURS: usize = 24;

/// A float32 array in the .npy format (version 1.0), little-endian, C order: shape (rows, columns).
fn npy_f4(values: &[f32], rows: usize, columns: usize) -> Vec<u8> {
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}", rows, columns);
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' '); // the data starts on a 64-byte boundary
    }
    header.push('\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn read(path: &str) -> Value {
    let text = fs::read_to_string(path).unwrap_or_else(|e| refuse(path, &format!("cannot be read ({e})")));
    serde_json::from_str(&text).unwrap_or_else(|e| refuse(path, &format!("is not JSON ({e})")))
}

fn write(path: &str, bytes: &[u8]) {
    if let Some(parent) = Path::new(path).parent() {
        fs::create_dir_all(parent).unwrap_or_else(|e| refuse(path, &format!("cannot be made ({e})")));
    }
    fs::write(path, bytes).unwrap_or_else(|e| refuse(path, &format!("cannot be written ({e})")));
}

fn refuse(at: &str, reason: &str) -> ! {
    eprintln!("{at}: {reason}");
    exit(1)
}

fn number(v: &Value, at: &str) -> f64 {
    v.as_f64().unwrap_or_else(|| refuse(at, "must be a number"))
}

fn main() {
    let started = Instant::now();
    let info = read("in/run.json");
    let scenario = read("in/scenario.json");
    let spaces = read("in/model/spaces.json");
    let inside = number(&scenario["inputs"]["inside_c"], "inputs.inside_c");
    let swing = number(&scenario["inputs"]["swing_c"], "inputs.swing_c");
    let items = spaces["items"].as_array().cloned().unwrap_or_default();
    if items.is_empty() {
        refuse("spaces", "the model has no rooms (IfcSpace): there is nothing to give a temperature");
    }

    let mut rooms = Vec::new();
    for room in &items {
        let outline = room["outline"].as_array().cloned().unwrap_or_default();
        let (mut lo, mut hi) = ([f64::MAX, f64::MAX], [f64::MIN, f64::MIN]);
        for p in &outline {
            for k in 0..2 {
                let v = number(&p[k], "spaces.items[].outline");
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
        }
        let floor = number(&room["floorM"], "spaces.items[].floorM");
        let height = number(&room["heightM"], "spaces.items[].heightM");
        rooms.push(json!({"ref": room["ref"], "globalId": room["globalId"],
                          "boxM": {"min": [lo[0], lo[1], floor], "max": [hi[0], hi[1], floor + height]}}));
    }
    // What a solver computes goes here. Each frame is an hour; each column a room, in the order of air/spaces.json.
    let mut values: Vec<f32> = Vec::with_capacity(HOURS * rooms.len());
    for h in 0..HOURS {
        let t = inside + swing * (2.0 * std::f64::consts::PI * (h as f64 - 9.0) / HOURS as f64).sin();
        values.extend(std::iter::repeat(t as f32).take(rooms.len()));
    }
    let low = values.iter().cloned().fold(f32::MAX, f32::min);
    let high = values.iter().cloned().fold(f32::MIN, f32::max);

    write("out/air/spaces.json", serde_json::to_string_pretty(&rooms).unwrap().as_bytes());
    write("out/air/frames.npy", &npy_f4(&values, HOURS, rooms.len()));
    let mut events = vec![json!({"t": 0.0, "kind": "assumed",
                                 "text": format!("a starter solver: every room follows the same day around {inside} °C")})];
    for r in &rooms {
        let name = r["ref"].as_str().unwrap_or("");
        // An event's t is in seconds, as the frames' time is: the last frame is at (HOURS - 1) hours.
        events.push(json!({"t": (HOURS - 1) as f64 * 3600.0, "kind": "room", "ref": name,
                           "text": format!("{name}: {high:.1} °C at its warmest")}));
    }
    let lines: String = events.iter().map(|e| e.to_string() + "\n").collect();
    write("out/events.jsonl", lines.as_bytes());
    let solver = &info["solver"];
    let result = json!({
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"], "level": info["level"],
                "method": solver["method"], "scenario": scenario["name"], "scenarioSha256": info["scenarioSha256"],
                "modelCommit": info["modelCommit"], "inputsSha256": info["inputsSha256"], "device": "cpu",
                "wallS": started.elapsed().as_secs_f64()},
        "frame": "z-up", "units": "m", "storeys": spaces["storeys"],
        "time": {"t0": 0.0, "dt": 3600.0, "frames": HOURS, "complete": true},
        "compression": "none", "grid": null,
        "items": [{"id": "air", "kind": "field", "on": "space", "quantity": "air_temperature", "unit": "degC", "dtype": "<f4",
                   "scale": 1.0, "offset": 0.0, "range": [low as f64, high as f64], "spaces": "air/spaces.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]
    });
    write("out/result.json", serde_json::to_string_pretty(&result).unwrap().as_bytes());
}
