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
const learnerName = (algorithm) => ({
  q_learning: "Q-learning",
  sarsa: "SARSA",
  dqn: "DQN",
  reinforce: "REINFORCE",
  actor_critic: "Actor–Critic",
  ppo: "PPO",
})[algorithm] ?? algorithm;
const number = (value, digits = 1) => Number(value).toLocaleString("en-US", { maximumFractionDigits: digits });

async function request(path, method = "GET") {
  const response = await fetch(path, { method });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The saved-run request failed.");
  return data;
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
let libraryRuns = [];

function renderRows() {
  const rows = byId("run-rows");
  rows.closest(".run-table-wrap").nextElementSibling?.remove();
  if (!libraryRuns.length) {
    rows.replaceChildren();
    const empty = document.createElement("p");
    empty.className = "empty-library";
    empty.textContent = "No completed runs have been saved yet. Finish a training run, then use Keep this result.";
    rows.closest(".run-table-wrap").after(empty);
    return;
  }
  const runs = runSort.value === "phase"
    ? [...libraryRuns].sort((left, right) => phaseRank(left.environment) - phaseRank(right.environment))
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
    button.addEventListener("click", () => openRun(run.id));
    action.append(button);
    row.append(action);
    return row;
  }));
}

runSort.addEventListener("change", renderRows);

async function loadRuns() {
  const { runs } = await request("/api/runs");
  libraryRuns = runs;
  renderRows();
  return runs;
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

function renderCurve(history) {
  const canvas = byId("detail-curve");
  const context = canvas.getContext("2d");
  const returns = history.map((episode) => episode.reward);
  const low = Math.min(...returns);
  const high = Math.max(...returns);
  const min = Math.min(0, low);
  const max = Math.max(0, high);
  const x = (index) => 20 + index * (canvas.width - 40) / Math.max(returns.length - 1, 1);
  const y = (reward) => canvas.height - 20 - (reward - min) * (canvas.height - 40) / Math.max(max - min, 1);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.beginPath();
  context.moveTo(x(0), y(0));
  context.lineTo(x(returns.length - 1), y(0));
  context.strokeStyle = "#a6a99e";
  context.stroke();
  context.beginPath();
  context.moveTo(x(0), y(returns[0]));
  returns.forEach((reward, index) => context.lineTo(x(index), y(reward)));
  context.strokeStyle = "#1e6752";
  context.lineWidth = 2;
  context.stroke();
  byId("detail-curve-caption").textContent = `Training return across ${number(returns.length, 0)} episodes · range ${number(low, 2)} to ${number(high, 2)}`;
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

function renderDetail(record) {
  const { archive } = record;
  const { config, summary, history } = archive;
  byId("run-detail").hidden = false;
  byId("detail-name").textContent = record.name;
  byId("detail-meta").textContent = `${phaseName(config.environment)} · ${learnerName(config.algorithm)} · seed ${config.seed} · saved ${savedAt(record.saved_at)}`;
  const shift = config.environment === "continuous_fulfillment";
  const fleet = config.environment === "two_learning_robots";
  const completion = shift || fleet
    ? number(history.reduce((total, episode) => total + episode.orders_completed, 0), 0)
    : `${number(summary.completion_rate * 100)}%`;
  byId("detail-metrics").replaceChildren(
    detailMetric("Episodes", number(summary.episodes, 0)),
    detailMetric(shift || fleet ? "Orders staged" : "Completion", completion),
    detailMetric("Mean return", number(summary.mean_return, 2)),
    detailMetric("Last result", outcomeLabel(summary.last_episode?.outcome ?? "—")),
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
  const factory = byId("detail-factory");
  factory.href = `/?run=${encodeURIComponent(record.id)}`;
}

let requestedRun;
let currentRun;
async function openRun(id) {
  requestedRun = id;
  byId("delete-run").disabled = true;
  byId("library-status").textContent = "Loading saved run…";
  try {
    const run = await request(`/api/runs/${encodeURIComponent(id)}`);
    if (requestedRun !== id) return;
    renderDetail(run);
    currentRun = run;
    byId("delete-run").disabled = false;
    history.replaceState(null, "", `?run=${encodeURIComponent(id)}`);
    byId("library-status").textContent = `Showing “${run.name}”.`;
    byId("run-detail").scrollIntoView({ block: "start", behavior: "smooth" });
  } catch (error) {
    if (requestedRun !== id) return;
    byId("library-status").textContent = `Could not load the saved run. ${error.message}`;
  }
}

byId("delete-run").addEventListener("click", async () => {
  const run = currentRun;
  if (!run || !window.confirm(`Permanently delete “${run.name}” and its saved policy and replay?`)) return;
  byId("delete-run").disabled = true;
  try {
    await request(`/api/runs/${encodeURIComponent(run.id)}`, "DELETE");
    if (requestedRun === run.id) {
      currentRun = requestedRun = undefined;
      byId("run-detail").hidden = true;
      history.replaceState(null, "", window.location.pathname);
    }
    byId("library-status").textContent = `Deleted “${run.name}”.`;
    await loadRuns();
  } catch (error) {
    byId("library-status").textContent = error.message;
    if (requestedRun === run.id) byId("delete-run").disabled = false;
  }
});

async function start() {
  try {
    const runs = await loadRuns();
    byId("library-status").textContent = runs.length
      ? `${runs.length} saved ${runs.length === 1 ? "run" : "runs"}.`
      : "No saved runs yet.";
    const selected = new URLSearchParams(window.location.search).get("run");
    if (selected && runs.some((run) => run.id === selected)) openRun(selected);
  } catch (error) {
    byId("library-status").textContent = `Could not load saved runs. ${error.message}`;
  }
}

start();
