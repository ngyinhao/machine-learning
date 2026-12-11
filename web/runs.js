"use strict";

const byId = (id) => document.getElementById(id);
const phaseNames = {
  navigation: "V0 · Navigation",
  stocked_racks: "V1 · Stocked racks",
  charging_dock: "V2 · Charging dock",
  pack_and_stage: "V3 · Pack and stage",
  multiple_layouts: "V4 · Multiple layouts",
  shared_aisles: "V5 · Shared aisles",
  two_learning_robots: "V6 · Two learning robots",
  continuous_fulfillment: "V7 · Continuous fulfillment",
};
const phaseOrder = new Map(Object.keys(phaseNames).map((environment, index) => [environment, index]));
const phaseName = (environment) => phaseNames[environment] ?? environment;
const phaseRank = (environment) => phaseOrder.get(environment) ?? phaseOrder.size;
const runNames = new Intl.Collator("en", { sensitivity: "base" });
const learnerName = (algorithm) => ({
  q_learning: "Q-learning",
  sarsa: "SARSA",
  dqn: "DQN",
  ppo: "PPO",
})[algorithm] ?? algorithm;
const number = (value, digits = 1) => Number(value).toLocaleString("en-US", { maximumFractionDigits: digits });

async function request(path, method = "GET", body) {
  const options = { method };
  if (body) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(data.error || "The saved-run request failed."), { status: response.status });
  return data;
}

async function availableRuns(path, optionalStatus) {
  try {
    return (await request(path)).runs;
  } catch (error) {
    if (error.status !== optionalStatus) throw error;
    return null;
  }
}

function savedAt(value) {
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
}

function outcomeLabel(outcome) {
  return {
    delivered: "Delivered",
    returned: "Returned to base",
    depleted: "Battery depleted",
    timeout: "Step limit",
    shift_ended: "Shift ended",
  }[outcome] ?? outcome;
}

const runSort = byId("run-sort");
const libraryView = byId("library-view");
const publishAll = byId("publish-all");
const publishRun = byId("publish-run");
const shareSandbox = byId("share-sandbox");
const deleteRun = byId("delete-run");
const libraryStatus = byId("library-status");
const initialSelection = new URLSearchParams(location.search);
let myRuns;
let publicRuns;
let publicationPending = false;

function renderRows() {
  const showingPublic = libraryView.value === "public";
  const libraryRuns = (showingPublic ? publicRuns : myRuns) ?? [];
  byId("run-list-heading").textContent = showingPublic ? "Public runs" : "Run library";
  publishAll.hidden = !publicRuns || showingPublic || !myRuns?.some((run) => !run.public_id);
  publishAll.disabled = publicationPending;
  const rows = byId("run-rows");
  rows.closest(".run-table-wrap").nextElementSibling?.remove();
  if (!libraryRuns.length) {
    rows.replaceChildren();
    const empty = document.createElement("p");
    empty.className = "empty-library";
    empty.textContent = showingPublic ? "No runs have been published yet."
      : "No completed runs have been saved yet. Finish a training run, then use Keep this result.";
    rows.closest(".run-table-wrap").after(empty);
    return;
  }
  const runs = runSort.value === "phase"
    ? [...libraryRuns].sort((left, right) =>
      phaseRank(left.environment) - phaseRank(right.environment) || runNames.compare(left.name, right.name)
    )
    : libraryRuns;
  rows.replaceChildren(...runs.map((run) => {
    const row = document.createElement("tr");
    const values = [
      run.name,
      phaseName(run.environment),
      learnerName(run.algorithm),
      number(run.episodes, 0),
      savedAt(run.saved_at),
    ];
    values.forEach((value) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    });
    const action = document.createElement("td");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Review";
    button.addEventListener("click", () => openRun(run.id, showingPublic));
    action.append(button);
    row.append(action);
    return row;
  }));
}

runSort.addEventListener("change", renderRows);
libraryView.addEventListener("change", () => {
  clearDetail();
  renderRows();
  showRunCount();
});

async function loadRuns() {
  [myRuns, publicRuns] = await Promise.all([
    availableRuns("/api/runs", 401),
    availableRuns("/api/public-runs", 404),
  ]);
  libraryView.closest("label").hidden = !publicRuns || !myRuns;
  byId("library-sign-in").hidden = !publicRuns || !!myRuns;
}

function showRunCount() {
  const showingPublic = libraryView.value === "public";
  const count = (showingPublic ? publicRuns : myRuns)?.length ?? 0;
  const kind = showingPublic ? "public" : "saved";
  libraryStatus.textContent = `${count} ${kind} ${count === 1 ? "run" : "runs"}.`;
}

async function refreshRuns() {
  await loadRuns();
  renderRows();
}

function detailMetric(label, value) {
  const item = document.createElement("div");
  const term = document.createElement("dt");
  const result = document.createElement("dd");
  term.textContent = label;
  result.textContent = value;
  item.append(term, result);
  return item;
}

function setting(label, value) {
  const term = document.createElement("dt");
  const result = document.createElement("dd");
  term.textContent = label;
  result.textContent = value;
  return [term, result];
}

const curveWindow = trainingMetricWindow;
let curveReturns = [];

function paintCurve() {
  const canvas = byId("detail-curve");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!curveReturns.length || !width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  const style = getComputedStyle(canvas);
  const color = (property) => style.getPropertyValue(property).trim();
  const count = curveReturns.length;
  const lowest = Math.floor(Math.min(-100, ...curveReturns) / 50) * 50;
  const highest = Math.ceil(Math.max(100, ...curveReturns) / 50) * 50;
  const ticks = [lowest, 0, highest];
  const fontSize = parseFloat(style.fontSize) * 0.8;
  context.font = `${fontSize}px ${style.fontFamily}`;
  context.textBaseline = "middle";
  const left = Math.ceil(Math.max(...ticks.map((value) => context.measureText(number(value, 0)).width))) + 16;
  const right = width - 14;
  const top = 14;
  const bottom = height - fontSize * 3.5;
  if (right <= left || bottom <= top) return;
  const x = (episode) => left + (right - left) * episode / count;
  const y = (reward) => bottom - (bottom - top) * (reward - lowest) / (highest - lowest);

  context.fillStyle = color("--muted");
  context.textAlign = "right";
  for (const tick of ticks) {
    const vertical = y(tick);
    context.strokeStyle = color(tick === 0 ? "--chart-zero" : "--line");
    context.setLineDash(tick === 0 ? [4, 3] : []);
    context.beginPath();
    context.moveTo(left, vertical);
    context.lineTo(right, vertical);
    context.stroke();
    context.fillText(number(tick, 0), left - 8, vertical);
  }
  context.setLineDash([]);
  context.textAlign = "left";
  context.fillText("0", left, bottom + fontSize);
  context.textAlign = "right";
  context.fillText(number(count, 0), right, bottom + fontSize);
  context.textAlign = "center";
  const middleEpisode = Math.floor(count / 2);
  if (middleEpisode) context.fillText(number(middleEpisode, 0), x(middleEpisode), bottom + fontSize);
  context.fillText("Training episode", (left + right) / 2, bottom + fontSize * 2.5);

  const dotRadius = count <= 200 ? 2.5 : 1.5;
  context.fillStyle = color("--chart-dot");
  context.globalAlpha = 0.8;
  curveReturns.forEach((reward, index) => {
    context.beginPath();
    context.arc(x(index + 1), y(reward), dotRadius, 0, Math.PI * 2);
    context.fill();
  });
  context.globalAlpha = 1;

  let windowTotal = 0;
  let average = 0;
  context.beginPath();
  curveReturns.forEach((reward, index) => {
    windowTotal += reward;
    if (index >= curveWindow) windowTotal -= curveReturns[index - curveWindow];
    average = windowTotal / Math.min(index + 1, curveWindow);
    if (index === 0) context.moveTo(x(1), y(average));
    else context.lineTo(x(index + 1), y(average));
  });
  const trendColor = color("--orange");
  context.strokeStyle = trendColor;
  context.lineWidth = 2.25;
  context.lineJoin = "round";
  context.stroke();
  context.beginPath();
  context.arc(x(count), y(average), 3, 0, Math.PI * 2);
  context.fillStyle = trendColor;
  context.fill();
}

function renderCurve(history) {
  curveReturns = history.map((episode) => episode.reward);
  const count = curveReturns.length;
  byId("detail-curve").hidden = !count;
  byId("detail-curve-key").hidden = !count;
  byId("detail-curve-caption").textContent = count
    ? `Training return across ${number(count, 0)} ${count === 1 ? "episode" : "episodes"} · range ${number(Math.min(...curveReturns), 2)} to ${number(Math.max(...curveReturns), 2)}`
    : "No episode returns were recorded.";
  paintCurve();
}

function renderEvaluation(replay) {
  const trials = replay?.evaluation;
  byId("detail-evaluation").hidden = !trials?.length;
  if (!trials?.length) return;
  const result = replay.result;
  const mode = replay.policy_mode === "sampled" ? "Sampled policy" : "Greedy policy";
  const reference = result.reference_orders != null ? ` · dispatcher staged ${result.reference_orders}`
    : result.optimal_steps != null ? ` · reference ${result.optimal_steps} ticks` : "";
  const staged = result.orders_completed == null ? "" : ` · staged ${result.orders_completed}`;
  byId("detail-replay-summary").textContent = `${mode} · captured replay ${result.steps} ticks${staged}${reference}`;
  byId("detail-trials").replaceChildren(...trials.map((trial, index) => {
    const row = document.createElement("tr");
    const scenario = [trial.workload, trial.layout, trial.order, trial.battery_case, trial.second_order]
      .filter(Boolean).join(" · ").replaceAll("_", " ");
    for (const value of [index + 1, scenario || "Navigation", outcomeLabel(trial.outcome), trial.steps, trial.orders_completed ?? "—"]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
}

function renderDetail(record, isPublic) {
  const { archive } = record;
  const { config, summary, history } = archive;
  byId("run-detail").hidden = false;
  byId("detail-name").textContent = record.name;
  byId("detail-meta").textContent = `${phaseName(config.environment)} · ${learnerName(config.algorithm)} · seed ${config.seed} · saved ${savedAt(record.saved_at)}`;
  const recent = summarizeTrainingWindow(history);
  const windowLabel = trainingWindowLabel(recent.count);
  byId("detail-metrics").replaceChildren(
    detailMetric("Episodes", number(summary.episodes, 0)),
    detailMetric(`${trainingCompletionLabel(config.environment)} · ${windowLabel}`, formatTrainingCompletion(recent.completion)),
    detailMetric(`Mean return · ${windowLabel}`, formatTrainingReturn(recent.meanReturn)),
    detailMetric("Mean return · all episodes", formatTrainingReturn(summary.mean_return)),
  );
  const notes = byId("detail-notes");
  notes.hidden = !archive.notes;
  notes.textContent = archive.notes ?? "";
  renderCurve(history);
  renderEvaluation(archive.replay);
  const settings = byId("detail-settings");
  settings.replaceChildren(
    ...setting("Reward weights", Object.entries(config.reward_weights).map(([key, value]) => `${key.replace("_", " ")} ${value}`).join(" · ")),
    ...setting("Episodes requested", number(config.episodes, 0)),
    ...setting("Seed", number(config.seed, 0)),
    ...(config.hyperparameters ? setting("Learner parameters", Object.entries(config.hyperparameters)
      .map(([key, value]) => `${key.replaceAll("_", " ")} ${value}`).join(" · ")) : []),
    ...(config.layout_training ? setting("Training floors", config.layout_training) : []),
    ...(config.warm_start ? setting("Warm start", "Enabled") : []),
    ...(archive.provenance?.simulator_sha256 ? setting("Simulator SHA-256", archive.provenance.simulator_sha256) : []),
  );
  const outcomes = byId("detail-outcomes");
  outcomes.replaceChildren(...history.slice(-12).reverse().map((episode) => {
    const item = document.createElement("li");
    const title = document.createElement("strong");
    const metric = document.createElement("span");
    title.textContent = `Episode ${number(episode.episode, 0)} · ${outcomeLabel(episode.outcome)}`;
    metric.textContent = `Return ${number(episode.reward, 2)} · ${number(episode.steps, 0)} ticks`;
    item.append(title, metric);
    return item;
  }));
  const reproduce = byId("detail-reproduce");
  const reproduceParam = isPublic ? "reproduce-public" : "reproduce";
  reproduce.href = `/train/?${reproduceParam}=${encodeURIComponent(record.id)}`;
  reproduce.textContent = isPublic ? "Train with these settings" : "Reproduce study run";
  const factory = byId("detail-factory");
  factory.href = `/?${isPublic ? "public" : "run"}=${encodeURIComponent(record.id)}`;
  renderDetailActions(record, isPublic);
}

function renderDetailActions(record, isPublic) {
  const publicLink = byId("detail-public-link");
  publicLink.hidden = isPublic || !record.public_id;
  if (record.public_id) publicLink.href = `?public=${encodeURIComponent(record.public_id)}`;
  publishRun.hidden = isPublic || !publicRuns;
  publishRun.disabled = publicationPending;
  publishRun.textContent = record.public_id ? "Unpublish run" : "Publish run";
  const { config, policy } = record.archive;
  shareSandbox.hidden = isPublic || !record.public_id || config.environment !== "continuous_fulfillment"
    || ![1, 2].includes(policy?.version) || !policy.weights_gzip;
  shareSandbox.disabled = publicationPending;
  shareSandbox.textContent = record.sandbox_enabled ? "Disable Live Sandbox" : "Allow Live Sandbox";
  deleteRun.hidden = isPublic;
  deleteRun.disabled = publicationPending;
}

let requestedRun;
let currentRun;
function clearDetail() {
  currentRun = requestedRun = undefined;
  byId("run-detail").hidden = true;
  history.replaceState(null, "", location.pathname);
}

async function openRun(id, isPublic = false) {
  const selection = { id, isPublic };
  requestedRun = selection;
  publishRun.disabled = shareSandbox.disabled = deleteRun.disabled = true;
  libraryStatus.textContent = "Loading saved run…";
  try {
    const run = await request(`/api/${isPublic ? "public-runs" : "runs"}/${encodeURIComponent(id)}`);
    if (requestedRun !== selection) return;
    renderDetail(run, isPublic);
    currentRun = { record: run, isPublic };
    history.replaceState(null, "", `?${isPublic ? "public" : "run"}=${encodeURIComponent(id)}`);
    libraryStatus.textContent = `Showing “${run.name}”.`;
    byId("run-detail").scrollIntoView({ block: "start", behavior: "smooth" });
  } catch (error) {
    if (requestedRun !== selection) return;
    clearDetail();
    libraryStatus.textContent = `Could not load the saved run. ${error.message}`;
  }
}

deleteRun.addEventListener("click", async () => {
  const run = currentRun?.record;
  if (!run || currentRun.isPublic || !window.confirm(`Permanently delete “${run.name}” and its saved policy and replay?`)) return;
  const selection = requestedRun;
  deleteRun.disabled = shareSandbox.disabled = true;
  try {
    await request(`/api/runs/${encodeURIComponent(run.id)}`, "DELETE");
    if (requestedRun === selection) clearDetail();
    libraryStatus.textContent = `Deleted “${run.name}”.`;
    await refreshRuns();
  } catch (error) {
    libraryStatus.textContent = error.message;
    if (requestedRun === selection) deleteRun.disabled = shareSandbox.disabled = false;
  }
});

async function updatePublication(path, body, success) {
  publicationPending = publishRun.disabled = publishAll.disabled = shareSandbox.disabled = deleteRun.disabled = true;
  try {
    const result = await request(path, "POST", body);
    await refreshRuns();
    libraryStatus.textContent = success(result);
  } catch (error) {
    libraryStatus.textContent = `Could not update publication. ${error.message}`;
  } finally {
    publicationPending = publishAll.disabled = false;
    if (currentRun && !currentRun.isPublic && requestedRun?.id === currentRun.record.id) {
      renderDetailActions(currentRun.record, false);
    }
  }
}

publishRun.addEventListener("click", () => {
  const run = currentRun?.record;
  if (!run || currentRun.isPublic || publicationPending) return;
  const published = !run.public_id;
  updatePublication(`/api/runs/${encodeURIComponent(run.id)}/publication`, { published }, (result) => {
    Object.assign(run, result);
    return `${published ? "Published" : "Unpublished"} “${run.name}”.`;
  });
});

shareSandbox.addEventListener("click", () => {
  const run = currentRun?.record;
  if (!run?.public_id || currentRun.isPublic || publicationPending) return;
  const sandbox_enabled = !run.sandbox_enabled;
  if (sandbox_enabled && !window.confirm(`Allow anyone who can access this Site to load and download the learned checkpoint for “${run.name}”?`)) return;
  updatePublication(`/api/runs/${encodeURIComponent(run.id)}/publication`, { sandbox_enabled }, (result) => {
    run.sandbox_enabled = result.sandbox_enabled;
    return `Live Sandbox access ${sandbox_enabled ? "enabled" : "disabled"} for “${run.name}”.`;
  });
});

publishAll.addEventListener("click", () => {
  if (publicationPending || !window.confirm("Publish the results and recorded replays for all runs currently saved in your account? Anyone with the site link will be able to view them.")) return;
  updatePublication("/api/runs/publication", {}, ({ published }) => {
    if (currentRun && !currentRun.isPublic) {
      const updated = myRuns.find((run) => run.id === currentRun.record.id);
      if (updated) currentRun.record.public_id = updated.public_id;
    }
    return `Published ${published} ${published === 1 ? "run" : "runs"}.`;
  });
});

async function start() {
  try {
    await loadRuns();
    const publicId = initialSelection.get("public");
    const personalId = initialSelection.get("run");
    const showingPublic = !!publicRuns && (publicId || (!personalId && !myRuns?.length));
    libraryView.value = showingPublic ? "public" : "personal";
    renderRows();
    showRunCount();
    if (publicId) openRun(publicId, true);
    else if (personalId) openRun(personalId);
  } catch (error) {
    libraryStatus.textContent = `Could not load saved runs. ${error.message}`;
  }
}

new ResizeObserver(paintCurve).observe(byId("detail-curve"));
start();
