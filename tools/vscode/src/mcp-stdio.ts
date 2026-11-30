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

interface JsonRpcRequest {
  jsonrpc: "2.0";
  id?: string | number | null;
  method: string;
  params?: unknown;
}

const PARSE_ERROR = -32700;
const INVALID_REQUEST = -32600;
const METHOD_NOT_FOUND = -32601;
const INVALID_PARAMS = -32602;

/** Serve until the input ends. Resolves when it does. */
export function serveMcp(input: Readable, output: Writable, opts: McpServerOptions): Promise<void> {
  const send = (msg: Record<string, unknown>) => {
    output.write(JSON.stringify({ jsonrpc: "2.0", ...msg }) + "\n");
  };
  const fail = (id: string | number | null, code: number, message: string) => send({ id, error: { code, message } });

  const pending = new Set<Promise<void>>();

  const handle = async (req: JsonRpcRequest): Promise<void> => {
    const isNotification = req.id === undefined;
    const id = req.id ?? null;
    switch (req.method) {
      case "initialize": {
        const asked = (req.params as { protocolVersion?: unknown } | undefined)?.protocolVersion;
        const version =
          typeof asked === "string" && (MCP_PROTOCOL_VERSIONS as readonly string[]).includes(asked) ? asked : MCP_PROTOCOL_VERSIONS[0];
        send({
          id,
          result: {
            protocolVersion: version,
            capabilities: { tools: { listChanged: false } },
            serverInfo: { name: opts.name, version: opts.version },
            ...(opts.instructions ? { instructions: opts.instructions } : {}),
          },
        });
        return;
      }
      case "ping":
        if (!isNotification) send({ id, result: {} });
        return;
      case "tools/list":
        send({ id, result: { tools: opts.tools } });
        return;
      case "tools/call": {
        const p = req.params as { name?: unknown; arguments?: unknown } | undefined;
        if (!p || typeof p.name !== "string") {
          fail(id, INVALID_PARAMS, "tools/call needs a tool name");
          return;
        }
        if (!opts.tools.some((t) => t.name === p.name)) {
          fail(id, INVALID_PARAMS, `Unknown tool ${JSON.stringify(p.name)}`);
          return;
        }
        opts.log(`tool ${p.name} called`);
        const result = await opts.callTool(p.name, p.arguments);
        opts.log(`tool ${p.name} ${result.isError ? "failed" : "done"}`);
        send({ id, result });
        return;
      }
      default:
        // Notifications (initialized, cancelled, …) need no answer.
        if (!isNotification) fail(id, METHOD_NOT_FOUND, `Method not found: ${req.method}`);
    }
  };

  return new Promise((resolve) => {
    const lines = readline.createInterface({ input });
    lines.on("line", (line) => {
      if (!line.trim()) return;
      let msg: unknown;
      try {
        msg = JSON.parse(line);
      } catch {
        fail(null, PARSE_ERROR, "Parse error");
        return;
      }
      const req = msg as Partial<JsonRpcRequest>;
      if (!req || typeof req !== "object" || req.jsonrpc !== "2.0" || typeof req.method !== "string") {
        // A response from the client (we send no requests) or garbage.
        if (req && typeof req === "object" && "id" in req && !("result" in req) && !("error" in req)) {
          fail((req.id as string | number | null) ?? null, INVALID_REQUEST, "Invalid request");
        }
        return;
      }
      const job = handle(req as JsonRpcRequest).catch((err) => {
        opts.log(`internal error in ${req.method}: ${err instanceof Error ? err.message : String(err)}`);
        if (req.id !== undefined) fail(req.id ?? null, -32603, "Internal error");
      });
      pending.add(job);
      void job.finally(() => pending.delete(job));
    });
    lines.on("close", () => {
      void Promise.all([...pending]).then(() => resolve());
    });
  });
}
