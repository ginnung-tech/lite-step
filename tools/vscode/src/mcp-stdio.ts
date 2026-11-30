/**
 * A minimal Model Context Protocol server over stdio: newline-delimited
 * JSON-RPC 2.0, tools only. Enough for Claude Code, VS Code's agent and any
 * other MCP client, with no SDK dependency.
 *
 * stdout carries protocol messages only; logs go to the `log` callback
 * (stderr in `bcf-mcp.ts`).
 */

import * as readline from "node:readline";
import type { Readable, Writable } from "node:stream";

export const MCP_PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26", "2024-11-05"] as const;

export interface McpTool {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export interface McpToolResult {
  content: Array<{ type: "text"; text: string }>;
  structuredContent?: Record<string, unknown>;
  isError?: boolean;
}

export interface McpServerOptions {
  name: string;
  version: string;
  instructions?: string;
  tools: readonly McpTool[];
  callTool(name: string, args: unknown): Promise<McpToolResult>;
  log(message: string): void;
}

type JsonRpcId = string | number | null;

interface JsonRpcRequest {
  jsonrpc: "2.0";
  id?: JsonRpcId;
  method: string;
  params?: unknown;
}

const PARSE_ERROR = -32700;
const INVALID_REQUEST = -32600;
const METHOD_NOT_FOUND = -32601;
const INVALID_PARAMS = -32602;

type JsonRpcResponse = Record<string, unknown>;

/** Serve until the input ends. Resolves when it does. Single messages and batches (2025-03-26) are both answered. */
export function serveMcp(input: Readable, output: Writable, opts: McpServerOptions): Promise<void> {
  const write = (payload: JsonRpcResponse | JsonRpcResponse[]) => output.write(JSON.stringify(payload) + "\n");
  const ok = (id: JsonRpcId, result: unknown): JsonRpcResponse => ({ jsonrpc: "2.0", id, result });
  const fail = (id: JsonRpcId, code: number, message: string): JsonRpcResponse => ({ jsonrpc: "2.0", id, error: { code, message } });

  const pending = new Set<Promise<void>>();

  const initialize = (id: JsonRpcId, params: unknown): JsonRpcResponse => {
    const asked = (params as { protocolVersion?: unknown } | undefined)?.protocolVersion;
    const version =
      typeof asked === "string" && (MCP_PROTOCOL_VERSIONS as readonly string[]).includes(asked) ? asked : MCP_PROTOCOL_VERSIONS[0];
    return ok(id, {
      protocolVersion: version,
      capabilities: { tools: { listChanged: false } },
      serverInfo: { name: opts.name, version: opts.version },
      ...(opts.instructions ? { instructions: opts.instructions } : {}),
    });
  };

  const callTool = async (id: JsonRpcId, params: unknown): Promise<JsonRpcResponse> => {
    const p = params as { name?: unknown; arguments?: unknown } | undefined;
    if (!p || typeof p.name !== "string") return fail(id, INVALID_PARAMS, "tools/call needs a tool name");
    const name = p.name;
    if (!opts.tools.some((t) => t.name === name)) return fail(id, INVALID_PARAMS, `Unknown tool ${JSON.stringify(name)}`);
    opts.log(`tool ${name} called`);
    const result = await opts.callTool(name, p.arguments);
    opts.log(`tool ${name} ${result.isError ? "failed" : "done"}`);
    return ok(id, result);
  };

  /** The answer to one message, or null when none is owed (a notification, or a client's response). */
  const handle = async (msg: unknown): Promise<JsonRpcResponse | null> => {
    const req = msg as Partial<JsonRpcRequest> | null;
    if (!req || typeof req !== "object" || Array.isArray(req) || req.jsonrpc !== "2.0" || typeof req.method !== "string") {
      // A client's response (we send no requests, so it is dropped) or anything else: Invalid Request,
      // alone or as a batch member (JSON-RPC 2.0: `[1]` is answered with -32600).
      const isObject = req !== null && typeof req === "object" && !Array.isArray(req);
      if (isObject && ("result" in req || "error" in req)) return null;
      const id = isObject && (typeof req.id === "string" || typeof req.id === "number") ? req.id : null;
      return fail(id, INVALID_REQUEST, "Invalid request");
    }
    if (req.id === undefined || req.id === null) {
      // A notification (initialized, cancelled, ...) is never answered, and never runs a request-only method.
      if (!req.method.startsWith("notifications/")) opts.log(`ignored ${req.method} sent without an id`);
      return null;
    }
    const id = req.id;
    try {
      switch (req.method) {
        case "initialize":
          return initialize(id, req.params);
        case "ping":
          return ok(id, {});
        case "tools/list":
          return ok(id, { tools: opts.tools });
        case "tools/call":
          return await callTool(id, req.params);
        default:
          return fail(id, METHOD_NOT_FOUND, `Method not found: ${req.method}`);
      }
    } catch (err) {
      opts.log(`internal error in ${req.method}: ${err instanceof Error ? err.message : String(err)}`);
      return fail(id, -32603, "Internal error");
    }
  };

  const onMessage = async (msg: unknown): Promise<void> => {
    if (!Array.isArray(msg)) {
      const answer = await handle(msg);
      if (answer) write(answer);
      return;
    }
    if (msg.length === 0) {
      write(fail(null, INVALID_REQUEST, "Empty batch"));
      return;
    }
    const answers = (await Promise.all(msg.map(handle))).filter((a): a is JsonRpcResponse => a !== null);
    if (answers.length > 0) write(answers);
  };

  return new Promise((resolve) => {
    const lines = readline.createInterface({ input });
    lines.on("line", (line) => {
      if (!line.trim()) return;
      let msg: unknown;
      try {
        msg = JSON.parse(line);
      } catch {
        write(fail(null, PARSE_ERROR, "Parse error"));
        return;
      }
      const job = onMessage(msg);
      pending.add(job);
      void job.finally(() => pending.delete(job));
    });
    lines.on("close", () => {
      void Promise.all(pending).then(() => resolve());
    });
  });
}
