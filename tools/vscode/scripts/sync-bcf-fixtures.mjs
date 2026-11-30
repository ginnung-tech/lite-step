#!/usr/bin/env node
// Copy the bcf-api contract fixtures the fake BCF server replays into
// test/fixtures/bcf-api/ (TESTING.md layer 2: fakes answer from the captured
// fixtures). The copy is vendored so CI, which has no infrastructure checkout,
// runs the same fixtures; the test "the vendored bcf-api fixtures match the
// contract" fails when the copy drifts from a contracts checkout.
//
//   node scripts/sync-bcf-fixtures.mjs           copy (overwrite) every file in manifest.json
//   node scripts/sync-bcf-fixtures.mjs --check   exit 1 if any vendored file differs
//
// The contracts directory: $GINNUNG_CONTRACTS_DIR, else the first of
// <repo>/../infrastructure/contracts and <repo>/../../infrastructure/contracts
// (a checkout beside infrastructure/, or a worktree one level further down).
// The files copied are listed in test/fixtures/bcf-api/manifest.json.
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const vendored = path.resolve(here, "..", "test", "fixtures", "bcf-api");
const repo = path.resolve(here, "..", "..", "..");

function contractsDir() {
  const env = process.env.GINNUNG_CONTRACTS_DIR?.trim();
  const candidates = env ? [path.resolve(env)] : [path.resolve(repo, "..", "infrastructure", "contracts"), path.resolve(repo, "..", "..", "infrastructure", "contracts")];
  const found = candidates.find((d) => fs.existsSync(path.join(d, "bcf-api", "schema.json")));
  if (!found) {
    console.error(`No bcf-api contract found (looked in ${candidates.join(", ")}). Set GINNUNG_CONTRACTS_DIR to infrastructure/contracts.`);
    process.exit(2);
  }
  return path.join(found, "bcf-api");
}

const norm = (b) => b.toString("utf-8").replace(/\r\n/g, "\n");
const check = process.argv.includes("--check");
const source = contractsDir();
const { files } = JSON.parse(fs.readFileSync(path.join(vendored, "manifest.json"), "utf-8"));
let drift = 0;
let missing = 0;
for (const rel of files) {
  const from = path.join(source, rel);
  const to = path.join(vendored, rel);
  if (!fs.existsSync(from)) {
    console.error(`missing in the contract: ${rel}`);
    missing++;
    continue;
  }
  const want = norm(fs.readFileSync(from));
  const have = fs.existsSync(to) ? norm(fs.readFileSync(to)) : null;
  if (have === want) continue;
  drift++;
  if (check) {
    console.error(`differs: ${rel}`);
  } else {
    fs.mkdirSync(path.dirname(to), { recursive: true });
    fs.writeFileSync(to, want);
    console.log(`updated: ${rel}`);
  }
}
console.log(`${files.length} files, ${drift} ${check ? "differ" : "updated"} (contract: ${source})`);
if (missing || (check && drift)) process.exit(1);
