import { describe, test } from "node:test";
import assert from "node:assert/strict";
import { describeSim, isScenarioPath, parseSimOutput, simRunArgs } from "../src/sim-runner";

const SUMMARY = {
  runId: "run-0123456789ab",
  title: "Twenty people, one door",
  solver: "ginnung.egress 0.1.0",
  level: "experimental",
  method: "People walk the shortest way out",
  simulatedS: 20,
  frames: 41,
  people: 20,
  wallS: 0.1,
  items: [],
  events: [
    { t: 0.5, kind: "used", ref: "door:main", text: "door:main is used, by 20 people in all" },
    { t: 18, kind: "cleared", text: "everyone who could leave is out after 18 s" },
  ],
  unresolvedRefs: [],
  cached: false,
  folder: "C:\\runs\\run-0123456789ab\\out",
  kept: "C:\\work\\office\\model\\simulations\\results\\twenty",
};

describe("running a simulation from the editor", () => {
  test("a scenario is a JSON file directly in model/simulations", () => {
    assert.equal(isScenarioPath("C:\\work\\office\\model\\simulations\\evacuation.json"), true);
    assert.equal(isScenarioPath("/work/office/model/simulations/evacuation.JSON"), true);
    assert.equal(isScenarioPath("/work/office/model/simulations/results/evacuation/result.json"), false);
    assert.equal(isScenarioPath("/work/office/model/simulations/replays/tour.json"), false);
    assert.equal(isScenarioPath("/work/office/simulations/evacuation.json"), false);
    // Layout 2: the shared simulations/ under project/; a model's own folder holds none.
    assert.equal(isScenarioPath("C:\\work\\office\\project\\simulations\\evacuation.json"), true);
    assert.equal(isScenarioPath("/work/office/project/simulations/results/evacuation/result.json"), false);
    assert.equal(isScenarioPath("/work/office/project/models/main/simulations/evacuation.json"), false);
    // A model whose id is `project` or `model`: its folder still holds no scenarios.
    assert.equal(isScenarioPath("/work/office/project/models/project/simulations/evacuation.json"), false);
    assert.equal(isScenarioPath("/work/office/project/models/model/simulations/evacuation.json"), false);
    // A layout-1 clone inside a folder named models is still layout 1.
    assert.equal(isScenarioPath("/work/models/office/model/simulations/evacuation.json"), true);
    assert.equal(isScenarioPath("/work/office/model/simulations/notes.txt"), false);
  });

  test("the runner is asked to keep the result and answer in JSON", () => {
    assert.deepEqual(simRunArgs("C:\\p\\model\\simulations\\a.json"),
      ["-m", "lite_step", "sim", "run", "C:\\p\\model\\simulations\\a.json", "--keep", "--json"]);
  });

  test("a finished run reads as its title, level, solver and how it ended", () => {
    const r = parseSimOutput(JSON.stringify(SUMMARY, null, 2), "", 0);
    assert.ok(r.ok);
    assert.equal(describeSim(r.summary),
      "Twenty people, one door [experimental, ginnung.egress 0.1.0]: 20 people, 20 s simulated. Everyone who could leave is out after 18 s. Kept in results/twenty.");
  });

  test("a refusal names where the scenario is wrong", () => {
    const r = parseSimOutput('{"error": {"at": "inputs.occupants[0].count", "reason": "must be at least 1"}}\n', "error: ...", 1);
    assert.deepEqual(r, { ok: false, at: "inputs.occupants[0].count", reason: "must be at least 1" });
  });

  test("anything else is a failure with the runner's last words, never a success", () => {
    assert.deepEqual(parseSimOutput("", "Traceback\nModuleNotFoundError: No module named 'lite_step'", 1),
      { ok: false, at: "", reason: "ModuleNotFoundError: No module named 'lite_step'" });
    assert.deepEqual(parseSimOutput("", "", null), { ok: false, at: "", reason: "the runner printed no result (exit code null)" });
    assert.equal(parseSimOutput(JSON.stringify(SUMMARY), "killed", 137).ok, false);
    assert.equal(parseSimOutput(JSON.stringify({ ...SUMMARY, people: "20" }), "", 0).ok, false);
    assert.equal(parseSimOutput("[]", "", 0).ok, false);
  });
});
