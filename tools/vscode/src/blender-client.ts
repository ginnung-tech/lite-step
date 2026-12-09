/**
 * Client for pushing IFC models directly from VS Code to Blender's WebSocket server.
 */

import { WebSocket } from "ws";
import {
  REFUSED,
  asBridgeVerified,
  chooseBridgeProof,
  dropBridgeResume,
  keepBridgeResume,
  type ClientProof,
} from "./bridge-proof";

export interface BlenderPushResult {
  success: boolean;
  message: string;
}

/** The name VS Code gives itself in Blender's log (local-bridge 2.0 `client`). */
export const BLENDER_CLIENT_NAME = "lite-step-vscode";

/** Blender closed the connection: its code and reason. */
class Closed extends Error {
  constructor(readonly code: number, readonly reason: string) {
    super(`closed ${code} ${reason}`);
  }
}

function refusalMessage(reason: string): string {
  switch (reason) {
    case "ticket:other_user":
      return "Blender refused the push: this computer's lite-step sign-in is another Ginnung account than the one Blender checks with.";
    case "secret":
      return "Blender refused the local secret: it belongs to another Blender or another user.";
    case "required":
      return "Blender asked who this is and got no answer it accepts. Sign in with `lite-step auth login`, or run VS Code as the same OS user as Blender.";
    default:
      return `Blender refused the push (${reason || "no reason"}).`;
  }
}

/** One connection: hello, proof, verified, push, answer. Rejects with Closed when Blender closes first. */
function attempt(port: number, timeoutMs: number, proof: ClientProof, skipTicket: boolean,
  header: Record<string, unknown>, ifcBytes: Buffer): Promise<{ type: string; status?: string; error?: string; message?: string }> {
  return new Promise((resolve, reject) => {
    let done = false;
    let phase: "hello" | "proof" | "push" = "hello";
    const ws = new WebSocket(`ws://127.0.0.1:${port}`);
    const finish = (fn: () => void) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      fn();
      try { ws.close(); } catch { /* closed */ }
    };
    const timer = setTimeout(() => finish(() => reject(new Error(
      `Timed out talking to Blender on ws://127.0.0.1:${port}. Make sure Blender is running and the Lite-STEP server is started.`))), timeoutMs);
    const push = () => {
      phase = "push";
      ws.send(JSON.stringify(header));
      ws.send(ifcBytes);
    };

    ws.on("message", (data, isBinary) => {
      if (isBinary) return;
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(data.toString()) as Record<string, unknown>;
      } catch {
        return;
      }
      if (phase === "hello" && msg.type === "hello") {
        if (typeof msg.auth !== "object" || msg.auth === null) {
          push();                          // a 1.x add-on asks for no proof
          return;
        }
        phase = "proof";
        void chooseBridgeProof("blender", port, msg, proof, { skipTicket }).then((chosen) => {
          if (!done) ws.send(JSON.stringify({ type: "status", status: "connected", client: BLENDER_CLIENT_NAME, ...chosen }));
        }, (e) => finish(() => reject(e)));
        return;
      }
      if (phase === "proof" && msg.type === "status" && msg.status === "verified") {
        const verified = asBridgeVerified(msg.verified);
        if (verified) keepBridgeResume("blender", port, verified);
        push();
        return;
      }
      if (phase === "push" && (msg.type === "status" && msg.status === "loaded" || msg.type === "error")) {
        finish(() => resolve(msg as { type: string }));
      }
    });
    ws.on("close", (code, reason) => {
      finish(() => phase === "push"
        ? resolve({ type: "closed" })
        : reject(new Closed(code, reason.toString())));
    });
    ws.on("error", (err) => finish(() => reject(new Error(
      `Could not connect to Blender (ws://127.0.0.1:${port}): ${err.message}. Please make sure Blender is open and the Lite-STEP server is started.`))));
  });
}

/**
 * Send an IFC file (raw buffer) to the running Blender Lite-STEP server.
 *
 * Blender asks who this is first (local-bridge 2.0): a kept resume, else a ticket from this computer's Ginnung
 * sign-in, else the secret Blender wrote for this OS user. A refused resume is dropped and the push tried again;
 * a ticket Blender could not check is tried again with the secret.
 *
 * @param ifcBytes - Buffer of the IFC model
 * @param filename - Name of the IFC file (e.g. model.ifc)
 * @param port - WebSocket port of the Blender server (default: 9876)
 * @param timeoutMs - Timeout in milliseconds (default: 10000)
 */
export async function pushIfcToBlender(
  ifcBytes: Buffer,
  filename: string,
  port: number = 9876,
  timeoutMs: number = 10000,
  blendPath?: string,
  surfacesPath?: string,
  proof: ClientProof = {}
): Promise<BlenderPushResult> {
  const header = {
    type: "ifc.push",
    version: "1.1",
    id: `vsc-blender-${Date.now()}`,
    direction: "to-blender",
    filename,
    blendPath,
    // The compile's surfaces sidecar on this disk; Blender textures the model from it.
    surfacesPath,
    sizeBytes: ifcBytes.length,
  };
  let skipTicket = false;
  for (let tries = 0; tries < 3; tries++) {
    try {
      const reply = await attempt(port, timeoutMs, proof, skipTicket, header, ifcBytes);
      if (reply.type === "error") {
        return { success: false, message: `Blender error: ${reply.error || reply.message}` };
      }
      return {
        success: true,
        message: reply.type === "closed" ? `Sent '${filename}' to Blender.` : `Model '${filename}' successfully loaded in Blender.`,
      };
    } catch (e) {
      if (e instanceof Closed && e.code === REFUSED) {
        if (e.reason === "resume") {
          dropBridgeResume("blender", port);
          continue;
        }
        if (e.reason === "ticket:unverified" && !skipTicket) {
          proof.log?.("Blender could not check the Ginnung ticket; trying the local secret");
          skipTicket = true;
          continue;
        }
        return { success: false, message: refusalMessage(e.reason) };
      }
      if (e instanceof Closed) {
        return { success: false, message: `Blender closed the connection (${e.code} ${e.reason}).` };
      }
      return { success: false, message: e instanceof Error ? e.message : String(e) };
    }
  }
  return { success: false, message: "Blender refused the push." };
}

/**
 * Probes whether Blender's Lite-STEP WebSocket server is reachable and online.
 *
 * @param port - Port to check (default: 9876)
 * @param timeoutMs - Probe timeout (default: 1200ms)
 * @returns true if Blender server is responding, false otherwise
 */
export async function probeBlenderConnection(
  port: number = 9876,
  timeoutMs: number = 1200
): Promise<boolean> {
  return new Promise((resolve) => {
    let resolved = false;
    let ws: WebSocket;

    const timer = setTimeout(() => {
      if (!resolved) {
        resolved = true;
        try { if (ws) ws.close(); } catch {}
        resolve(false);
      }
    }, timeoutMs);

    try {
      ws = new WebSocket(`ws://127.0.0.1:${port}`);
    } catch {
      clearTimeout(timer);
      return resolve(false);
    }

    ws.on("open", () => {
      if (!resolved) {
        resolved = true;
        clearTimeout(timer);
        try { ws.close(); } catch {}
        resolve(true);
      }
    });

    ws.on("error", () => {
      if (!resolved) {
        resolved = true;
        clearTimeout(timer);
        resolve(false);
      }
    });
  });
}
