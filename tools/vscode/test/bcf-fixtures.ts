// The bcf-api contract fixtures, vendored under test/fixtures/bcf-api/ by
// scripts/sync-bcf-fixtures.mjs (TESTING.md layer 2). The fake BCF server
// answers from these; `contractsDir()` finds a live contracts checkout so a
// test can say when the vendored copy has drifted from it.
import * as fs from "node:fs";
import * as path from "node:path";

// Tests run bundled from out-test/, so the sources sit one level up.
export const VENDORED = path.resolve(__dirname, "..", "test", "fixtures", "bcf-api");

export function vendoredFiles(): string[] {
  return (JSON.parse(fs.readFileSync(path.join(VENDORED, "manifest.json"), "utf-8")) as { files: string[] }).files;
}

/** A fixture body, parsed fresh each call (callers may mutate it). `name` is a file under fixtures/. */
export function fixture<T = Record<string, unknown>>(name: string): T {
  return JSON.parse(fs.readFileSync(path.join(VENDORED, "fixtures", name), "utf-8")) as T;
}

interface SchemaDef {
  required?: string[];
  properties: Record<string, unknown>;
}

function definition(name: string): SchemaDef {
  const schema = JSON.parse(fs.readFileSync(path.join(VENDORED, "schema.json"), "utf-8")) as { definitions: Record<string, SchemaDef> };
  const d = schema.definitions[name];
  if (!d) throw new Error(`bcf-api schema has no definition ${name}`);
  return d;
}

/** The fields a definition accepts (`additionalProperties: false` in the contract) and the ones it requires. */
export function writeFields(name: "topicWrite" | "commentWrite"): { allowed: Set<string>; required: string[] } {
  const d = definition(name);
  return { allowed: new Set(Object.keys(d.properties)), required: d.required ?? [] };
}

/**
 * The live contracts' bcf-api directory: $GINNUNG_CONTRACTS_DIR, else
 * infrastructure/contracts beside the repo or one level further up (a worktree).
 * Null when none is there (CI checks out lite-step alone).
 */
export function contractsDir(env: NodeJS.ProcessEnv = process.env): { dir: string | null; looked: string[] } {
  const repo = path.resolve(__dirname, "..", "..", "..");
  const fromEnv = env.GINNUNG_CONTRACTS_DIR?.trim();
  const looked = fromEnv ? [path.resolve(fromEnv)] : [path.resolve(repo, "..", "infrastructure", "contracts"), path.resolve(repo, "..", "..", "infrastructure", "contracts")];
  const dir = looked.find((d) => fs.existsSync(path.join(d, "bcf-api", "schema.json")));
  return { dir: dir ? path.join(dir, "bcf-api") : null, looked };
}

/** Vendored files whose text differs from the contract's (line endings ignored). */
export function driftFrom(contractDir: string, vendoredDir = VENDORED): string[] {
  const norm = (p: string) => (fs.existsSync(p) ? fs.readFileSync(p, "utf-8").replace(/\r\n/g, "\n") : null);
  return vendoredFiles().filter((rel) => {
    const want = norm(path.join(contractDir, rel));
    return want === null || want !== norm(path.join(vendoredDir, rel));
  });
}
