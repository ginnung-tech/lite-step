/**
 * Running a simulation from the editor: `lite-step sim run <scenario> --keep --json`
 * (contract `sim-solver`). The runner does the work; this file says how it is
 * started and reads what it printed. No `vscode` import: the node tests run it.
 */

import * as path from "node:path";

export interface SimSummary {
  runId: string;
  title: string;
  solver: string;
  level: string;
  method: string;
  simulatedS: number;
  people: number;
  events: { t: number; kind: string; text: string }[];
  unresolvedRefs: string[];
  cached: boolean;
  /** The run's result folder. */
  folder: string;
  /** Where the result was kept in the project (with `--keep`). */
  kept?: string;
}

export type SimOutcome = { ok: true; summary: SimSummary } | { ok: false; at: string; reason: string };

/**
 * True for `<repo>/model/simulations/<name>.json` (layout 1) or `<repo>/project/simulations/<name>.json` (layout 2,
 * contract git-workspace "The repository layout"): a scenario, not a result or a replay.
 */
export function isScenarioPath(file: string): boolean {
  const parts = file.split(/[\\/]/);
  const n = parts.length;
  if (n < 3 || !parts[n - 1].toLowerCase().endsWith(".json") || parts[n - 2] !== "simulations") return false;
  // A model's own folder holds no scenarios, whatever its id (`project/models/model/simulations/` is not one).
  if (n >= 5 && parts[n - 4] === "models" && parts[n - 5] === "project") return false;
  return parts[n - 3] === "model" || parts[n - 3] === "project";
}

/** The arguments after the Python executable. */
export function simRunArgs(scenario: string): string[] {
  return ["-m", "lite_step", "sim", "run", scenario, "--keep", "--json"];
}

function isObject(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

/**
 * What the runner said. On success stdout is one JSON object (the summary); on a
 * refusal it is `{"error": {at, reason}}` with exit code 1. Anything else is
 * reported with the last line of stderr, never as a success.
 */
export function parseSimOutput(stdout: string, stderr: string, code: number | null): SimOutcome {
  const lastLine = stderr.trim().split(/\r?\n/).pop() ?? "";
  let doc: unknown;
  try {
    doc = JSON.parse(stdout);
  } catch {
    return { ok: false, at: "", reason: lastLine || `the runner printed no result (exit code ${String(code)})` };
  }
  if (!isObject(doc)) return { ok: false, at: "", reason: "the runner printed something that is not a result" };
  if (isObject(doc.error)) {
    return { ok: false, at: typeof doc.error.at === "string" ? doc.error.at : "", reason: typeof doc.error.reason === "string" ? doc.error.reason : lastLine };
  }
  if (code !== 0) return { ok: false, at: "", reason: lastLine || `the runner exited with code ${String(code)}` };
  const okShape = typeof doc.runId === "string" && typeof doc.title === "string" && typeof doc.solver === "string"
    && typeof doc.level === "string" && typeof doc.method === "string" && typeof doc.simulatedS === "number"
    && typeof doc.people === "number" && Array.isArray(doc.events) && Array.isArray(doc.unresolvedRefs)
    && typeof doc.folder === "string" && (doc.kept === undefined || typeof doc.kept === "string");
  if (!okShape) return { ok: false, at: "", reason: "the runner's summary lacks a field this extension reads" };
  return { ok: true, summary: doc as unknown as SimSummary };
}

/** One line a person can read. The level and the method are always part of it. */
export function describeSim(s: SimSummary): string {
  const closing = [...s.events].reverse().find((e) => e.kind === "cleared" || e.kind === "not_cleared" || e.kind === "trapped");
  const who = s.people > 0 ? `${s.people} people, ` : "";
  const tail = closing ? `. ${closing.text.charAt(0).toUpperCase()}${closing.text.slice(1)}` : "";
  const where = s.kept ? ` Kept in ${path.basename(path.dirname(s.kept))}/${path.basename(s.kept)}.` : "";
  return `${s.title} [${s.level}, ${s.solver}]: ${who}${s.simulatedS} s simulated${tail}.${where}`;
}
