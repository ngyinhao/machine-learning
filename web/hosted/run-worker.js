const assets = __STATIC_ASSETS__;
const maximumBytes = 12 * 1024 * 1024;
const maximumEpisodes = 24000;
const runIdPattern = /^[a-f0-9]{32}$/;
const phases = [
  "navigation", "stocked_racks", "charging_dock", "pack_and_stage", "multiple_layouts",
  "shared_aisles", "two_learning_robots", "continuous_fulfillment",
];
const learners = ["q_learning", "sarsa", "dqn", "ppo"];
const supportedAlgorithm = `algorithm IN (${learners.map((learner) => `'${learner}'`).join(", ")})`;
const metadataColumns = "id, name, environment, algorithm, episodes, saved_at";

function json(value, status = 200) {
  return Response.json(value, { status, headers: { "Cache-Control": "no-store" } });
}

function errorResponse(error, status) {
  return json({ error }, status);
}

async function readArchive(request) {
  const reader = request.body?.getReader();
  if (!reader) throw new SyntaxError("Missing request body");
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const parts = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maximumBytes) {
      await reader.cancel();
      throw new RangeError("Archive body exceeds the size limit.");
    }
    parts.push(decoder.decode(value, { stream: true }));
  }
  parts.push(decoder.decode());
  return JSON.parse(parts.join(""))?.archive;
}

function validArchive(archive) {
  const config = archive?.config;
  const summary = archive?.summary;
  return archive?.schema_version === 1 && typeof archive.run_id === "string" && runIdPattern.test(archive.run_id)
    && phases.includes(config?.environment) && learners.includes(config?.algorithm)
    && typeof archive.name === "string" && archive.name.trim().length > 0 && archive.name.trim().length <= 80
    && typeof archive.notes === "string" && archive.notes.length <= 1000
    && Array.isArray(archive.history) && archive.history.length === summary?.episodes
    && Number.isInteger(summary.episodes) && summary.episodes > 0 && summary.episodes <= maximumEpisodes
    && Array.isArray(archive.factory?.floor?.cells) && archive.factory.floor.cells.length === 10
    && Array.isArray(archive.replay?.frames) && archive.replay.frames.length > 1
    && typeof archive.provenance?.simulator_sha256 === "string"
    && /^[a-f0-9]{64}$/.test(archive.provenance.simulator_sha256);
}

async function saveRun(request, env, owner) {
  if (request.headers.get("Content-Type")?.split(";")[0].trim().toLowerCase() !== "application/json") {
    return errorResponse("Send a JSON run archive.", 415);
  }
  const sizeError = () => errorResponse("This run exceeds the 12 MB archive limit. You can still download its CSV.", 413);
  if (Number(request.headers.get("Content-Length")) > maximumBytes) return sizeError();
  let archive;
  try {
    archive = await readArchive(request);
  } catch (error) {
    return error instanceof RangeError ? sizeError() : errorResponse("Send a JSON run archive.", 400);
  }
  if (!validArchive(archive)) return errorResponse("The run archive is incomplete or has invalid settings.", 400);

  const id = archive.run_id;
  const key = `runs/${encodeURIComponent(owner)}/${id}.json`;
  archive.name = archive.name.trim();
  archive.saved_at = new Date().toISOString();
  const created = await env.RUN_ARCHIVES.put(key, JSON.stringify(archive), {
    onlyIf: new Headers({ "If-None-Match": "*" }),
    httpMetadata: { contentType: "application/json; charset=utf-8" },
  });
  if (!created) {
    const saved = await env.RUN_ARCHIVES.get(key);
    if (!saved) return errorResponse("The run could not be read back. Try saving again.", 503);
    archive = await saved.json();
    if (!learners.includes(archive.config.algorithm)) {
      return errorResponse("This saved run uses an unavailable learner.", 409);
    }
  }
  const metadata = {
    id,
    name: archive.name,
    environment: archive.config.environment,
    algorithm: archive.config.algorithm,
    episodes: archive.summary.episodes,
    saved_at: archive.saved_at,
  };
  await env.RUNS_DB.prepare(
    "INSERT OR IGNORE INTO saved_runs (id, owner_id, name, environment, algorithm, episodes, saved_at, archive_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
  ).bind(id, owner, metadata.name, metadata.environment, metadata.algorithm, metadata.episodes, metadata.saved_at, key).run();
  return json(metadata, created ? 201 : 200);
}

async function listRuns(env, owner) {
  const result = await env.RUNS_DB.prepare(
    `SELECT ${metadataColumns}, public_id FROM saved_runs
     WHERE owner_id = ? AND ${supportedAlgorithm} ORDER BY saved_at DESC`,
  ).bind(owner).all();
  return json({ runs: result.results });
}

async function getRun(env, owner, id) {
  const record = await env.RUNS_DB.prepare(
    `SELECT ${metadataColumns}, public_id, sandbox_enabled, archive_key FROM saved_runs
     WHERE owner_id = ? AND id = ? AND ${supportedAlgorithm}`,
  ).bind(owner, id).first();
  if (!record) return errorResponse("Saved run not found.", 404);
  const { archive_key: key, ...metadata } = record;
  const archive = await env.RUN_ARCHIVES.get(key);
  if (!archive) return errorResponse("The saved run archive is unavailable.", 503);
  return json({ ...metadata, archive: await archive.json() });
}

const publicColumns = "public_id AS id, name, environment, algorithm, episodes, saved_at, sandbox_enabled";

function hasSandboxPolicy(archive) {
  return archive.config?.environment === "continuous_fulfillment"
    && [1, 2].includes(archive.policy?.version)
    && typeof archive.policy.weights_gzip === "string" && archive.policy.weights_gzip.length > 0;
}

async function publicRuns(env, id, includePolicy) {
  if (!id) {
    const result = await env.RUNS_DB.prepare(
      `SELECT ${publicColumns} FROM saved_runs
       WHERE public_id IS NOT NULL AND ${supportedAlgorithm} ORDER BY saved_at DESC`,
    ).all();
    return json({ runs: result.results });
  }
  const record = await env.RUNS_DB.prepare(
    `SELECT ${publicColumns}, archive_key FROM saved_runs WHERE public_id = ? AND ${supportedAlgorithm}`,
  ).bind(id).first();
  if (!record) return errorResponse("Published run not found.", 404);
  const { archive_key: key, ...metadata } = record;
  const archive = await env.RUN_ARCHIVES.get(key);
  if (!archive) return errorResponse("The published run archive is unavailable.", 503);
  const saved = await archive.json();
  const { schema_version, kind, provenance, config, study_panel, summary, history, replay, factory, policy } = saved;
  const view = { schema_version, kind, provenance, config, study_panel, summary, history, replay, factory };
  if (includePolicy && record.sandbox_enabled && hasSandboxPolicy(saved)) {
    view.policy = { version: policy.version, weights_gzip: policy.weights_gzip };
  }
  return json({ ...metadata, archive: view });
}

async function updateSandboxAccess(env, owner, id, enabled) {
  const record = await env.RUNS_DB.prepare(
    `SELECT public_id, archive_key FROM saved_runs
     WHERE owner_id = ? AND id = ? AND public_id IS NOT NULL AND ${supportedAlgorithm}`,
  ).bind(owner, id).first();
  if (!record) return errorResponse("Published run not found.", 404);
  if (enabled) {
    const archive = await env.RUN_ARCHIVES.get(record.archive_key);
    if (!archive) return errorResponse("The saved run archive is unavailable.", 503);
    if (!hasSandboxPolicy(await archive.json())) {
      return errorResponse("Only a saved V7 policy can be shared in Live Sandbox.", 422);
    }
  }
  const updated = await env.RUNS_DB.prepare(
    `UPDATE saved_runs SET sandbox_enabled = ?
     WHERE owner_id = ? AND id = ? AND public_id = ? RETURNING sandbox_enabled`,
  ).bind(Number(enabled), owner, id, record.public_id).first();
  return updated ? json(updated) : errorResponse("Published run not found.", 404);
}

async function updatePublication(request, env, owner, id) {
  if (request.headers.get("Content-Type")?.split(";")[0].trim().toLowerCase() !== "application/json") {
    return errorResponse("Send a JSON publication request.", 415);
  }
  if (!id) {
    const result = await env.RUNS_DB.prepare(
      `UPDATE saved_runs SET public_id = lower(hex(randomblob(16)))
       WHERE owner_id = ? AND public_id IS NULL AND ${supportedAlgorithm}`,
    ).bind(owner).run();
    return json({ published: result.meta.changes });
  }
  const body = await request.json().catch(() => null);
  if (typeof body?.sandbox_enabled === "boolean" && !Object.hasOwn(body, "published")) {
    return updateSandboxAccess(env, owner, id, body.sandbox_enabled);
  }
  if (typeof body?.published !== "boolean") return errorResponse("Specify whether to publish the run.", 400);
  const published = Number(body.published);
  const row = await env.RUNS_DB.prepare(
    `UPDATE saved_runs SET public_id = CASE WHEN ? THEN COALESCE(public_id, lower(hex(randomblob(16)))) ELSE NULL END,
     sandbox_enabled = CASE WHEN ? THEN sandbox_enabled ELSE 0 END
     WHERE owner_id = ? AND id = ? AND ${supportedAlgorithm} RETURNING public_id, sandbox_enabled`,
  ).bind(published, published, owner, id).first();
  return row ? json(row) : errorResponse("Saved run not found.", 404);
}

async function deleteRun(env, owner, id) {
  const record = await env.RUNS_DB.prepare(
    "SELECT archive_key FROM saved_runs WHERE owner_id = ? AND id = ?",
  ).bind(owner, id).first();
  if (!record) return errorResponse("Saved run not found.", 404);
  await env.RUN_ARCHIVES.delete(record.archive_key);
  await env.RUNS_DB.prepare("DELETE FROM saved_runs WHERE owner_id = ? AND id = ?")
    .bind(owner, id).run();
  return json({ deleted: true });
}

export default {
  async fetch(request, env) {
    const { pathname, searchParams } = new URL(request.url);
    if (pathname === "/api/public-runs" || pathname.startsWith("/api/public-runs/")) {
      if (request.method !== "GET") return errorResponse("Method not allowed.", 405);
      const id = pathname === "/api/public-runs" ? null : pathname.slice("/api/public-runs/".length);
      if (id !== null && !runIdPattern.test(id)) return errorResponse("Published run not found.", 404);
      try {
        return await publicRuns(env, id, searchParams.get("sandbox") === "1");
      } catch (error) {
        console.error("Public run API failed", error);
        return errorResponse("Published runs are temporarily unavailable.", 500);
      }
    }
    if (pathname === "/api/runs" || pathname.startsWith("/api/runs/")) {
      const owner = request.headers.get("oai-authenticated-user-id");
      if (!owner) return errorResponse("Sign in to access your saved runs.", 401);
      try {
        if (pathname === "/api/runs") {
          if (request.method === "GET") return await listRuns(env, owner);
          if (request.method === "POST") return await saveRun(request, env, owner);
        } else if (request.method === "POST") {
          if (pathname === "/api/runs/publication") return await updatePublication(request, env, owner);
          const publication = pathname.match(/^\/api\/runs\/([a-f0-9]{32})\/publication$/);
          if (publication) return await updatePublication(request, env, owner, publication[1]);
        } else if (request.method === "GET" || request.method === "DELETE") {
          const id = pathname.slice("/api/runs/".length);
          if (!runIdPattern.test(id)) return errorResponse("Saved run not found.", 404);
          return request.method === "DELETE" ? await deleteRun(env, owner, id) : await getRun(env, owner, id);
        }
        return errorResponse("Method not allowed.", 405);
      } catch (error) {
        console.error("Saved-run API failed", error);
        return errorResponse("The saved-run service is temporarily unavailable.", 500);
      }
    }
    const route = ["/train", "/factory"].includes(pathname) ? `${pathname}/` : pathname;
    const asset = assets[route.endsWith("/") ? `${route}index.html` : route];
    if (!asset || !Object.hasOwn(asset, "content")) return new Response("Not found", { status: 404 });
    return new Response(asset.content, {
      headers: {
        "Content-Type": asset.type,
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  },
};
