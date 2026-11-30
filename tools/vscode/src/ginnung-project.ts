/**
 * `ginnung.json`: the project descriptor at a project repository's root
 * (contract `git-workspace`, section "`ginnung.json`").
 *
 * The extension and the local agent's BCF tools read it to know which project
 * the open folder is. Only what they use is read; other fields are left to
 * the nodes that own them. Refused: an unknown `schemaVersion`, a missing or
 * malformed `projectId`, a malformed `bcf` section. Nothing is guessed.
 *
 * A descriptor without `bcf` (written before that section existed) is a
 * Ginnung project, whose BCF project is the Ginnung project (`bcf-api`:
 * "A BCF project is a Ginnung project"); its BCF server is then the one the
 * user configured.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import { BCF_PROJECT_RE } from "./bcf-client";
import { validateApiBaseUrl } from "./git-remote";

export const GINNUNG_JSON = "ginnung.json";
export const SUPPORTED_SCHEMA_VERSIONS: readonly number[] = [1];

export interface GinnungProject {
  /** The folder that holds `ginnung.json`. */
  dir: string;
  projectId: string;
  name: string | null;
  bcf: {
    projectId: string;
    /** As written in the file, normalised; null when the file has no `bcf` section. */
    baseUrl: string | null;
  };
}

export class GinnungProjectError extends Error {
  constructor(
    readonly file: string,
    message: string
  ) {
    super(`${file}: ${message}`);
    this.name = "GinnungProjectError";
  }
}

/** Parse a descriptor's text. Throws `GinnungProjectError` naming the file and the field. */
export function parseGinnungProject(text: string, file: string): GinnungProject {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    throw new GinnungProjectError(file, "not valid JSON");
  }
  if (data === null || typeof data !== "object" || Array.isArray(data)) {
    throw new GinnungProjectError(file, "must be a JSON object");
  }
  const o = data as Record<string, unknown>;
  if (typeof o.schemaVersion !== "number" || !SUPPORTED_SCHEMA_VERSIONS.includes(o.schemaVersion)) {
    throw new GinnungProjectError(
      file,
      `schemaVersion ${JSON.stringify(o.schemaVersion)} is not supported (this extension reads ${SUPPORTED_SCHEMA_VERSIONS.join(", ")}); update the Lite-STEP extension`
    );
  }
  if (typeof o.projectId !== "string" || !BCF_PROJECT_RE.test(o.projectId)) {
    throw new GinnungProjectError(file, `projectId ${JSON.stringify(o.projectId)} is missing or malformed`);
  }
  return { dir: path.dirname(file), projectId: o.projectId, name: nameOf(o), bcf: parseBcfSection(o.bcf, o.projectId, file) };
}

/** `name`, or `title` in descriptors written before `name`. */
function nameOf(o: Record<string, unknown>): string | null {
  if (typeof o.name === "string") return o.name;
  return typeof o.title === "string" ? o.title : null;
}

function parseBcfSection(b: unknown, projectId: string, file: string): GinnungProject["bcf"] {
  if (b === undefined) return { projectId, baseUrl: null };
  if (b === null || typeof b !== "object" || Array.isArray(b)) {
    throw new GinnungProjectError(file, "bcf must be an object with baseUrl and projectId");
  }
  const section = b as Record<string, unknown>;
  if (typeof section.projectId !== "string" || !BCF_PROJECT_RE.test(section.projectId)) {
    throw new GinnungProjectError(file, `bcf.projectId ${JSON.stringify(section.projectId)} is missing or malformed`);
  }
  if (typeof section.baseUrl !== "string") {
    throw new GinnungProjectError(file, "bcf.baseUrl is missing");
  }
  try {
    return { projectId: section.projectId, baseUrl: validateApiBaseUrl(section.baseUrl) };
  } catch (err) {
    throw new GinnungProjectError(file, `bcf.baseUrl: ${err instanceof Error ? err.message : String(err)}`);
  }
}

/** Read `<dir>/ginnung.json`: null when there is none, the project, or a thrown `GinnungProjectError`. */
export function readGinnungProject(dir: string): GinnungProject | null {
  const file = path.join(dir, GINNUNG_JSON);
  let text: string;
  try {
    text = fs.readFileSync(file, "utf-8");
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw new GinnungProjectError(file, `cannot be read (${(err as NodeJS.ErrnoException).code ?? "error"})`);
  }
  return parseGinnungProject(text, file);
}

/**
 * The descriptor for a working directory: `start` itself, then its parents up
 * to the repository root (the first folder with `.git`). An agent started in a
 * subfolder of the clone still finds its project; nothing above the clone is read.
 */
export function findGinnungProject(start: string): GinnungProject | null {
  let dir = path.resolve(start);
  for (;;) {
    const found = readGinnungProject(dir);
    if (found) return found;
    if (fs.existsSync(path.join(dir, ".git"))) return null;
    const parent = path.dirname(dir);
    if (parent === dir) return null;
    dir = parent;
  }
}

/** Whether a BCF project id (from a nudge or a tool argument) is this project. */
export function isSameProject(p: GinnungProject, project: string): boolean {
  return project === p.bcf.projectId || project === p.projectId;
}
