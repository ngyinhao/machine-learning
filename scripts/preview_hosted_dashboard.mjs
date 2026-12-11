import { readFileSync, readdirSync } from "node:fs";
import { createServer } from "node:http";
import { Readable } from "node:stream";
import { DatabaseSync } from "node:sqlite";
import worker from "../sites/warehouse-rl-lab/worker-dist/server/index.js";

const database = new DatabaseSync(":memory:");
const migrations = new URL("../sites/warehouse-rl-lab/worker-dist/drizzle/", import.meta.url);
for (const file of readdirSync(migrations).filter((name) => name.endsWith(".sql")).sort()) {
  database.exec(readFileSync(new URL(file, migrations), "utf8"));
}

const objects = new Map();
const env = {
  RUNS_DB: {
    prepare(sql) {
      const statement = database.prepare(sql);
      return {
        bind(...values) {
          return {
            all: () => ({ results: statement.all(...values) }),
            first: () => statement.get(...values),
            run: () => ({ meta: { changes: statement.run(...values).changes } }),
          };
        },
        all: () => ({ results: statement.all() }),
      };
    },
  },
  RUN_ARCHIVES: {
    put(key, content, options) {
      if (options.onlyIf?.get("If-None-Match") === "*" && objects.has(key)) return null;
      objects.set(key, content);
      return { key };
    },
    get(key) {
      return objects.has(key) ? { json: () => JSON.parse(objects.get(key)) } : null;
    },
    delete(key) {
      objects.delete(key);
    },
  },
};

const server = createServer(async (input, output) => {
  try {
    const headers = new Headers(input.headers);
    const testIdentity = headers.get("X-Preview-Identity") ?? "dashboard-smoke-owner";
    headers.delete("oai-authenticated-user-id");
    if (testIdentity !== "anonymous") headers.set("oai-authenticated-user-id", testIdentity);
    const body = input.method === "POST" ? { body: Readable.toWeb(input), duplex: "half" } : {};
    const request = new Request(`http://127.0.0.1:${server.address().port}${input.url}`, {
      method: input.method, headers, ...body,
    });
    const result = await worker.fetch(request, env);
    output.writeHead(result.status, Object.fromEntries(result.headers));
    output.end(Buffer.from(await result.arrayBuffer()));
  } catch (error) {
    console.error(error);
    output.writeHead(500);
    output.end();
  }
});
server.listen(0, "127.0.0.1", () => {
  console.log(`Warehouse hosted preview at http://127.0.0.1:${server.address().port}`);
});
