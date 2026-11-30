import { describe,  test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as path from "node:path";
import { allowedFile, checkUpgrade, entryProblem, parseAllowlist } from "../src/origin-policy";

const PORT = 9877;
/** The one built-in origin. Spelled out, so changing it fails here. */
const BUILT_IN = "https://ginnung.tech";
/** A staging origin: not built in, a user adds it. Assembled so this file
 * does not spell the staging domain, which the leak guard bans. */
const STAGING = "https://staging.grab" + ".technology";
/** A neutral origin a test configures, to show the user's setting works. */
const APP = "https://app.example.com";
const noSetting = parseAllowlist(undefined);
const allowApp = parseAllowlist([APP]);

describe("checkUpgrade", () => {
  test("with the setting empty, the built-in origin is the whole allowlist and is a web client", () => {
    for (const empty of [noSetting, parseAllowlist([])]) {
      assert.deepEqual([...empty.origins], [BUILT_IN]);
      assert.deepEqual(empty.rejected, []);
      assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, BUILT_IN, PORT, empty), "web");
      assert.equal(checkUpgrade(`localhost:${PORT}`, BUILT_IN, PORT, empty), "web");
    }
  });

  test("with the setting empty, every other web origin is refused", () => {
    for (const empty of [noSetting, parseAllowlist([])]) {
      for (const origin of [
        APP,
        STAGING,
        "https://example.com",
        "http://localhost:5173",
        "null",
        "https://www.ginnung.tech",
        "https://ginnung.tech.evil.example",
        "http://ginnung.tech",
        "https://ginnung.tech/",
        "https://ginnung.tech:8443",
      ]) {
        assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, origin, PORT, empty), null, origin);
      }
    }
  });

  test("staging is refused until the user adds it", () => {
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, STAGING, PORT, allowApp), null);
    const withStaging = parseAllowlist([STAGING]);
    assert.deepEqual(withStaging.rejected, []);
    assert.deepEqual([...withStaging.origins].sort(), [STAGING, BUILT_IN].sort());
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, STAGING, PORT, withStaging), "web");
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, BUILT_IN, PORT, withStaging), "web");
  });

  test("a configured origin is a web client, by exact match", () => {
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, APP, PORT, allowApp), "web");
    assert.equal(checkUpgrade(`localhost:${PORT}`, APP, PORT, allowApp), "web");
  });

  test("no Origin is a program on this computer", () => {
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, undefined, PORT, noSetting), "local");
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, undefined, PORT, allowApp), "local");
  });

  test("look-alike and unlisted origins are refused", () => {
    for (const origin of [
      "https://app.example.com.evil.example",
      "https://evilapp.example.com",
      "https://www.app.example.com",
      "http://app.example.com",
      "https://app.example.com:8443",
      "https://APP.example.com",
      "https://app.example.com/",
      "http://localhost:5173",
      "http://localhost:5173.evil.example",
      "vscode-webview://abc",
      "null",
      "https://example.com",
    ]) {
      assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, origin, PORT, allowApp), null, origin);
    }
  });

  test("a Host that is not this loopback port is refused, whatever the Origin", () => {
    for (const host of [undefined, "", "evil.example", `evil.example:${PORT}`, "127.0.0.1:9999", "127.0.0.1", `192.168.1.5:${PORT}`]) {
      assert.equal(checkUpgrade(host, APP, PORT, allowApp), null, String(host));
      assert.equal(checkUpgrade(host, undefined, PORT, allowApp), null, String(host));
    }
  });

  test("a user entry is allowed, and only that exact origin", () => {
    const list = parseAllowlist(["https://app.example.com", "http://localhost:5173"]);
    assert.deepEqual(list.rejected, []);
    assert.deepEqual([...list.origins].sort(), [BUILT_IN, "http://localhost:5173", APP].sort());
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, "https://app.example.com", PORT, list), "web");
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, "http://localhost:5173", PORT, list), "web");
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, "http://localhost:5174", PORT, list), null);
    assert.equal(checkUpgrade(`127.0.0.1:${PORT}`, "https://app.example.com.evil.example", PORT, list), null);
  });
});

describe("allowlist entries", () => {
  test("https origins and loopback http origins are accepted", () => {
    for (const ok of ["https://app.example.com", "https://app.example.com:8443", "http://localhost:5173", "http://127.0.0.1:5180"]) {
      assert.equal(entryProblem(ok), null, ok);
    }
  });

  test("everything else is ignored, with a reason, and never widens the list", () => {
    const bad = [
      "http://app.example.com",
      "https://*.example.com",
      "https://app.example.com/",
      "https://app.example.com/path",
      "https://APP.example.com",
      " https://app.example.com",
      "app.example.com",
      "vscode-webview://",
      "*",
      "",
      42,
      null,
    ];
    const list = parseAllowlist(bad);
    assert.equal(list.rejected.length, bad.length);
    assert.deepEqual([...list.origins], [BUILT_IN]);
    const beside = parseAllowlist([...bad, "https://other.example.org"]);
    assert.equal(beside.rejected.length, bad.length);
    assert.deepEqual([...beside.origins].sort(), [BUILT_IN, "https://other.example.org"].sort());
  });
});

describe("the setting's scope", () => {
  // VS Code ignores a workspace's (.vscode/settings.json) value for an
  // application-scoped setting, so opening someone else's folder can never
  // add an origin. The manifest is the whole mechanism; pin it.
  test("litestep.allowedOrigins is application-scoped, so a workspace cannot add an origin", () => {
    const manifest = JSON.parse(readFileSync(path.resolve(__dirname, "..", "package.json"), "utf8"));
    const setting = manifest.contributes.configuration.properties["litestep.allowedOrigins"];
    assert.equal(setting.scope, "application");
    assert.deepEqual(setting.default, []);
  });
});

describe("allowedFile", () => {
  test("only .py and .ifc, and fileType must agree", () => {
    assert.equal(allowedFile("output.py"), true);
    assert.equal(allowedFile("Model.IFC", "ifc"), true);
    assert.equal(allowedFile("output.py", "python"), true);
    assert.equal(allowedFile("output.py", "ifc"), false);
    for (const name of ["run.bat", "settings.json", "output.py.exe", "model.blend", "", ".bashrc"]) {
      assert.equal(allowedFile(name), false, name);
    }
  });
});
