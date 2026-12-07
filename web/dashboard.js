"use strict";

const byId = (id) => document.getElementById(id);
const settings = byId("settings");
const setup = byId("setup");
const hyperparameterFields = byId("hyperparameter-fields");
const hyperparameterSettings = byId("hyperparameter-settings");
const hyperparameterEdits = new Map();
const rewardWeightFields = byId("reward-weight-fields");
const rewardWeightSettings = byId("reward-weight-settings");
const rewardWeightEdits = new Map();
const tuningBaselines = new Map();
const selectedAlgorithms = new Map();
const map = byId("map");
const mapContext = map.getContext("2d");
const floorLayers = new Map();
const previewFrames = new WeakSet();
const chart = byId("chart");
const curvePanel = byId("curve-panel");
const player = map.closest(".floor-panel");
const configure = byId("configure");
const configDialog = byId("run-settings");
const analysisSheet = byId("analysis-sheet");
const analysisPane = document.querySelector(".analysis-pane");
const mobileLayout = matchMedia("(max-width: 760px)");
const scrub = byId("scrub");
const play = byId("play");
const eventReadout = document.querySelector(".event-readout");
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const mapSize = 500;
const cellSize = 44;
const mapInset = 30;
const mapLime = "#e5f787";
const mapOrange = "#ffac73";
const mapBlue = "#a1dbf2";
const feedbackDuration = 440;
const history = [];
const averages = [];
const outcomeLabels = {
  delivered: "Delivered", returned: "Returned to base",
  depleted: "Battery depleted", timeout: "Step limit", shift_ended: "Shift ended with backlog",
};
const outcomeIcons = {
  delivered: "parcel-check", returned: "home-check",
  depleted: "failure", timeout: "clock", shift_ended: "clock",
};
const outcomeLabel = (result) => result.outcome === "delivered"
  ? result.released != null || result.shift ? "All released orders staged"
    : result.orders_completed != null || result.fleet ? "Both orders staged"
    : result.pack_tick !== undefined ? "Staged for shipment" : outcomeLabels.delivered
  : outcomeLabels[result.outcome];
const hasLayouts = (environment) => environment === "multiple_layouts";
const hasSharedAisles = (environment) => environment === "shared_aisles";
const hasShift = (environment) => environment === "continuous_fulfillment";
const hasFleet = (environment) => environment === "two_learning_robots" || hasShift(environment);
const hasPacking = (environment) => environment === "pack_and_stage" || hasLayouts(environment) || hasSharedAisles(environment);
const hasBattery = (environment) => environment === "charging_dock" || hasPacking(environment);
const usesBatteryProtocol = (environment) => hasBattery(environment) || environment === "two_learning_robots";
const selectedBatteryProtocols = new Map();
const selectedTrainingStarts = new Map();
const batteryStatusText = (charge, capacity) =>
  `Battery ${number(charge)} / ${number(capacity)} units (${number(100 * charge / capacity, 0)}%)`;
const layoutSuffix = (result) => result.layout ? ` · ${floorPlan(result.layout).name}` : "";
const replayScenario = (result) => {
  if (hasFleet(runConfig?.environment)) return byId("fleet-case").selectedOptions[0].text;
  const parts = [
    result.layout && floorPlan(result.layout).name,
    result.order && `${result.order.toLowerCase()} order`,
    result.battery_case && `${result.battery_case} starting charge`,
    result.release_tick != null && `replenishment at tick ${result.release_tick}`,
  ].filter(Boolean);
  return parts.length ? parts.join(" · ") : "static floor";
};
const trainingTraceLabel = (result) => `Training episode ${number(result.episode, 0)} · ${outcomeLabel(result)}${layoutSuffix(result)} · Return ${signed(result.reward)}`;
const completed = (result) => result?.outcome === "delivered" || result?.outcome === "returned";
const episodeGrid = new EpisodeGrid({
  paint: paintGridTrace,
  inspect: inspectGridTrace,
  dismiss: previewWarehouse,
  setLabel: setLabeledIcon,
  describe: (episode) => ({
    title: `Episode ${number(episode.episode, 0)}`,
    outcome: outcomeLabel(episode),
    icon: outcomeIcons[episode.outcome],
    tone: completed(episode) ? "success" : "failure",
    context: [
      episode.layout ? floorPlan(episode.layout).name : "",
      episode.released == null ? "" : `${number(episode.orders_completed, 0)}/${number(episode.released, 0)} orders staged`,
    ].filter(Boolean).join(" · "),
    metrics: {
      return: signed(episode.reward),
      steps: number(episode.steps, 0),
    },
  }),
  motion,
});
const gridHeadings = new WeakMap();
const emptyChartMessages = {
  Ready: ["No episodes yet", "Start training to see the return from each completed episode."],
  Training: ["Waiting for the first episode", "The plot appears as soon as the first results arrive."],
  Paused: ["Training paused", "Resume training to see episode returns here."],
  Disconnected: ["Warehouse unavailable", "Reload after starting the local server."],
};
const conflictLabels = { same_cell: "Same-cell request", swap: "Head-on swap prevented", occupied: "Aisle cell occupied" };
const workloadLabels = { paced: "Paced", burst: "Burst" };
let world;
let warehouseMap;
let hyperparameterSchema;
let runId;
let runConfig;
let tunedEvaluation;
let replayComparison;
let total = byId("episodes").valueAsNumber;
let status = "Loading";
let pending = false;
let trainingTimer;
let trace = [];
let cumulativeRewards = [];
let traceMode = "episode";
let headings = {};
let queuedTrace = null;
let latestTrace = null;
let following = false;
let playing = false;
let playbackFrame = 0;
let playbackVisible = true;
let tick = 0;
let animationStart = null;
let stepProgress = 0;
let traceDuration = 115;
let analysisRegion = null;

function number(value, digits = 1) {
  return value.toLocaleString("en-US", { maximumFractionDigits: digits });
}

function signed(value) {
  return value === 0 ? "0" : `${value > 0 ? "+" : ""}${number(value, 3)}`;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.classList.add("ui-icon");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", "0 0 24 24");
  use.setAttribute("href", `#icon-${name}`);
  svg.append(use);
  return svg;
}

function setLabeledIcon(container, label, name) {
  const text = container.querySelector("[data-label]");
  const symbol = container.querySelector("use");
  if (text.textContent !== label) text.textContent = label;
  const href = name ? `#icon-${name}` : "";
  if (symbol.getAttribute("href") !== href) symbol.setAttribute("href", href);
  symbol.parentElement.classList.toggle("is-hidden", !name);
}

for (const placeholder of document.querySelectorAll("[data-icon]")) {
  placeholder.replaceWith(icon(placeholder.dataset.icon));
}

function showError(message) {
  byId("error").querySelector("[data-label]").textContent = message;
  byId("error").hidden = !message;
}

async function request(path, body) {
  if (window.warehouseRequest) return window.warehouseRequest(path, body);
  const response = await fetch(`/api/${path}`, body === undefined ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The dashboard request failed.");
  return data;
}

async function runLibraryRequest(path, body) {
  const response = await fetch(path, body === undefined ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The saved-run request failed.");
  return data;
}

function configuredReplayPayload() {
  return {
    run_id: runId,
    ...(hasLayouts(runConfig.environment) && { layout: byId("evaluation-floor").value }),
    ...(hasFleet(runConfig.environment) && {
      fleet_case: Number(byId("fleet-case").value), policy_mode: byId("fleet-policy-mode").value,
    }),
  };
}

function archiveFloor(replay) {
  if (hasShift(runConfig.environment)) return world.fulfillment.floor;
  const layout = replay.result.layout;
  if (layout && world.floor_plans[layout]) return world.floor_plans[layout];
  return {
    name: "Original",
    cells: world.layout,
    charger: world.start,
    dock: world.dock,
    packing_station: world.packing_station,
    pick_bays: world.pick_bays,
  };
}

function runArchive(name, replay, provenance) {
  const successes = history.filter(completed).length;
  const totalReturn = history.reduce((sum, episode) => sum + episode.reward, 0);
  return {
    schema_version: 1,
    kind: "warehouse-rl-lab-run",
    run_id: runId,
    name,
    notes: byId("run-notes").value.trim(),
    provenance,
    config: runConfig,
    summary: {
      episodes: history.length,
      successes,
      completion_rate: history.length ? successes / history.length : 0,
      mean_return: history.length ? totalReturn / history.length : 0,
      last_episode: history.at(-1),
    },
    history,
    replay: {
      result: replay.result,
      evaluation: replay.evaluation,
      reference: replay.reference,
      frames: replay.frames,
      seen_in_training: replay.seen_in_training,
      policy_mode: hasFleet(runConfig.environment) ? byId("fleet-policy-mode").value : "greedy",
    },
    factory: {
      floor: archiveFloor(replay),
      chargers: hasFleet(runConfig.environment) ? world.fleet.chargers : [],
      queue: hasShift(runConfig.environment) ? world.fulfillment.queue_bays : [],
      title: `${byId("environment").querySelector(`[value="${runConfig.environment}"]`).text} · ${byId("algorithm").querySelector(`[value="${runConfig.algorithm}"]`).text}`,
    },
  };
}

function setRunSaveStatus(message, runId = "") {
  const status = byId("run-save-status");
  status.replaceChildren(message);
  if (!runId) return;
  const link = document.createElement("a");
  link.href = `/?run=${encodeURIComponent(runId)}`;
  link.textContent = "Open in Factory Display";
  status.append(" ", link);
}

async function saveCompletedRun() {
  if (status !== "Complete" || pending || !runConfig) return;
  const name = byId("run-name").value.trim();
  if (!name) {
    setRunSaveStatus("Enter a name for this completed run.");
    byId("run-name").focus();
    return;
  }
  pending = true;
  refreshControls();
  setRunSaveStatus("Capturing the replay and saving the result…");
  try {
    const [replay, provenance] = await Promise.all([
      request("replay", configuredReplayPayload()),
      runLibraryRequest("/provenance.json"),
    ]);
    const saved = await runLibraryRequest("/api/runs", { archive: runArchive(name, replay, provenance) });
    setRunSaveStatus(`Saved “${saved.name}”.`, saved.id);
  } catch (error) {
    setRunSaveStatus(`Could not save this run. ${error.message}`);
  } finally {
    pending = false;
    refreshControls();
  }
}

function hyperparameterKey() {
  const algorithm = byId("algorithm").value;
  return hasFleet(byId("environment").value) ? `fleet:${algorithm}` : algorithm;
}

function hyperparameterFieldsFor(environment, algorithm) {
  return (hasFleet(environment) ? hyperparameterSchema[`fleet:${algorithm}`] : undefined)
    ?? hyperparameterSchema[algorithm] ?? [];
}

function showHyperparameters() {
  const algorithm = byId("algorithm").value;
  const environment = byId("environment").value;
  const fleet = hasFleet(environment);
  const key = hyperparameterKey();
  const fields = hyperparameterFieldsFor(environment, algorithm);
  const edits = hyperparameterEdits.get(key) ?? {};
  hyperparameterEdits.set(key, edits);
  hyperparameterSettings.hidden = !fields.length;
  byId("hyperparameter-note").textContent = fields.length
    ? "Edits apply when you start a new run."
    : "This algorithm uses fixed hyperparameters.";
  const defaults = fields.map((field) => ({
    ...field, default: (fleet ? field.fleet_default : undefined) ?? field.default,
  }));
  showNumericFields(hyperparameterFields, "hyperparameter", defaults, edits);
  refreshTuningControls();
}

function showNumericFields(container, prefix, fields, edits) {
  container.replaceChildren();
  for (const { name, label, description, min, max, step = "any", default: defaultValue } of fields) {
    const field = document.createElement("div");
    const title = document.createElement("label");
    title.textContent = label;
    const input = document.createElement("input");
    input.id = `${prefix}-${name}`;
    title.htmlFor = input.id;
    input.type = "number";
    input.name = name;
    input.min = min;
    input.max = max;
    input.step = step;
    input.required = true;
    input.value = edits[name] ?? defaultValue;
    const hint = document.createElement("span");
    hint.id = `${input.id}-hint`;
    hint.className = "field-hint";
    hint.textContent = description;
    input.setAttribute("aria-describedby", hint.id);
    input.addEventListener("input", () => { edits[name] = input.value; });
    field.append(title, input, hint);
    container.append(field);
  }
}

function numericFieldValues(container) {
  return Object.fromEntries(Array.from(container.querySelectorAll("input"), (input) => [input.name, input.valueAsNumber]));
}

function showRewardWeights() {
  const environment = byId("environment").value;
  const fleet = hasFleet(environment);
  const shift = hasShift(environment);
  const { defaults, min, max } = world.reward_settings;
  const delivery = fleet ? "Per order staged." : "Per completed mission.";
  const time = shift ? "Per active order each tick." : fleet ? "Per active AMR each tick." : "Per elapsed tick.";
  const blocked = shift ? "Per denied move." : "Per blocked move.";
  const failure = shift ? "Per battery depletion." : "Per failed episode.";
  const terms = [
    ["delivery_reward", "Completion reward", delivery],
    ["time_cost", "Time cost", time],
    ["energy_cost", "Energy cost", "Per unit of energy used."],
    ["blocked_cost", "Blocked move cost", blocked],
    ["failure_cost", "Failure cost", failure],
  ];
  const edits = rewardWeightEdits.get(environment) ?? {};
  rewardWeightEdits.set(environment, edits);
  const fields = terms.map(([name, label, description]) => ({
    name, label, description, min, max, default: defaults[environment][name],
  }));
  showNumericFields(rewardWeightFields, "reward-weight", fields, edits);
}

function usesWarmStart(environment, algorithm) {
  return (environment === "charging_dock" || environment === "pack_and_stage")
    && (algorithm === "q_learning" || algorithm === "sarsa");
}

function updateEnvironmentNote(environment, algorithm) {
  const note = byId("environment-note");
  const environmentNotes = {
    navigation: "Deliver the loaded parcel to the dock within 100 ticks.",
    stocked_racks: "Wait at the requested bay to load the tote, then deliver to the dock.",
    charging_dock: "Wait at the charging dock to recharge.",
    pack_and_stage: "Pick the item, wait at the packing station, then take the carton to outbound staging.",
    multiple_layouts: "Train on one or two floors. The offset cross-aisle is reserved for frozen-policy evaluation.",
    shared_aisles: "A scripted AMR replenishes a bay and returns to parking while the learning AMR handles the order.",
    two_learning_robots: "Each AMR learns from its own observations and the shared reward for staging both orders.",
    continuous_fulfillment: "An 80-tick shift releases orders in waves. AMRs wait in marked bays for one packing slot.",
  };
  const practiceNotes = {
    charging_dock: "Training practices on V1 for the first half of the episodes.",
    pack_and_stage: "The first half of training runs without battery limits.",
  };
  note.textContent = environmentNotes[environment] ?? "";
  if (usesWarmStart(environment, algorithm) && byId("warm-start").value === "warm") {
    note.textContent += ` ${practiceNotes[environment]}`;
  }
}

function updateEnvironmentSettings() {
  const environment = byId("environment").value;
  const charging = hasBattery(environment);
  const layouts = hasLayouts(environment);
  const shared = hasSharedAisles(environment);
  const defaultAlgorithm = layouts || shared ? "dqn" : "q_learning";
  byId("algorithm").value = selectedAlgorithms.get(environment) ?? defaultAlgorithm;
  byId("battery-protocol").value = selectedBatteryProtocols.get(environment) ?? "full";
  byId("warm-start").value = selectedTrainingStarts.get(environment) ?? "scratch";
  if (usesBatteryProtocol(environment)) byId("charge-preview").value = byId("battery-protocol").value;
  updateEnvironmentNote(environment, byId("algorithm").value);
  byId("layout-training-setting").hidden = !layouts;
  byId("battery-protocol-setting").hidden = !usesBatteryProtocol(environment);
  byId("warm-start-setting").hidden = !usesWarmStart(environment, byId("algorithm").value);
  byId("charge-preview-setting").hidden = !charging || (shared && byId("aisle-preview").value !== "carton");
  byId("preview-floor-setting").hidden = !layouts;
  byId("aisle-preview-setting").hidden = !shared;
  showRewardWeights();
  showHyperparameters();
}

function refreshControls() {
  const running = status === "Training";
  const paused = status === "Paused";
  settings.disabled = !world || pending || running;
  byId("charge-preview").disabled = !world || pending || running;
  byId("preview-floor").disabled = byId("charge-preview").disabled;
  byId("aisle-preview").disabled = byId("charge-preview").disabled;
  byId("evaluation-floor-setting").hidden = !hasLayouts(runConfig?.environment);
  byId("evaluation-floor").disabled = pending || running || !history.length;
  byId("fleet-replay-settings").hidden = !hasFleet(runConfig?.environment);
  byId("replay-settings").hidden = byId("evaluation-floor-setting").hidden && byId("fleet-replay-settings").hidden;
  byId("fleet-case").disabled = byId("fleet-policy-mode").disabled = byId("evaluation-floor").disabled;
  byId("monitor-settings").disabled = pending || running;
  episodeGrid.setTrainingPaused(paused || status === "Starting");
  rewardWeightSettings.disabled = settings.disabled;
  hyperparameterSettings.disabled = settings.disabled;
  byId("config-presets").disabled = settings.disabled;
  refreshTuningControls();
  const configurationNote = byId("configuration-note");
  configurationNote.hidden = !runId;
  configurationNote.textContent = paused
    ? "Training is paused. Edits apply to a new run. Resuming uses the original settings."
    : running ? "Pause training to edit settings for a new run." : "Training settings apply to the next run.";
  byId("start").hidden = running || paused;
  byId("start-config").hidden = running;
  for (const id of ["start", "start-config"]) {
    byId(id).disabled = !world || pending || running;
    setLabeledIcon(byId(id), runId ? "Start new run" : "Start training", "play");
  }
  byId("pause").hidden = !running && !paused;
  byId("pause").disabled = paused && pending;
  setLabeledIcon(byId("pause"), paused ? "Resume" : "Pause", paused ? "play" : "pause");
  byId("replay").disabled = pending || running || !history.length;
  byId("export").disabled = !history.length;
  byId("run-archive").hidden = status !== "Complete";
  byId("run-name").disabled = pending || status !== "Complete";
  byId("run-notes").disabled = pending || status !== "Complete";
  byId("save-run").disabled = pending || status !== "Complete";
  byId("follow").disabled = !latestTrace;
  const tone = running ? "active" : status === "Complete" ? "success" : "";
  const statusIcon = ({ Training: "dot", Starting: "dot", Paused: "pause",
    Complete: "check", Disconnected: "alert", Loading: "clock" })[status];
  setLabeledIcon(byId("status"), status, statusIcon);
  byId("status").dataset.tone = tone;
  const emptyMessage = emptyChartMessages[status === "Starting" ? "Training" : status];
  if (!history.length && emptyMessage) {
    const [title, note] = emptyMessage;
    const heading = byId("chart-empty-heading");
    if (heading.querySelector("[data-label]").textContent !== title) {
      setLabeledIcon(heading, title, statusIcon ?? "chart");
      byId("chart-empty-note").textContent = note;
    }
  }
}

function refreshRunSummary() {
  const names = ["environment", "algorithm"].map((id) => runConfig
    ? Array.from(byId(id).options).find((item) => item.value === runConfig[id]).text
    : byId(id).selectedOptions[0].text);
  byId("run-summary").textContent = names.join(" · ");
}

function tuningKey(config) {
  return JSON.stringify([
    config.environment, config.algorithm, config.seed, config.episodes, config.battery_protocol, config.reward_weights,
  ]);
}

function tuningChanges(baseline, config) {
  return hyperparameterFieldsFor(config.environment, config.algorithm)
    .filter(({ name }) => baseline.config[name] !== config[name]);
}

function refreshTuningControls() {
  const environment = byId("environment").value;
  const panel = byId("tuning-comparison");
  panel.hidden = !hasFleet(environment) || !hyperparameterFieldsFor(environment, byId("algorithm").value).length;
  if (panel.hidden) return;

  const fleetRun = runConfig?.environment === environment && runConfig.algorithm === byId("algorithm").value;
  const baseline = fleetRun ? tuningBaselines.get(tuningKey(runConfig)) : undefined;
  const hasComparison = fleetRun && tunedEvaluation;
  const sameSettings = baseline && !tuningChanges(baseline, runConfig).length;
  const evaluate = byId("evaluate-tuning");
  evaluate.textContent = baseline ? "Compare with baseline" : "Save as baseline";
  evaluate.disabled = pending || status !== "Complete" || !fleetRun || !!sameSettings || !!hasComparison;
  byId("clear-tuning").hidden = !baseline;
  byId("clear-tuning").disabled = pending || status === "Training";
  byId("tuning-results").hidden = !baseline;
  byId("tuning-changes").hidden = !hasComparison;

  let message = "Finish training, then save the run as a baseline. Change the hyperparameters and train again.";
  if (hasComparison) {
    message = `${tunedEvaluation.trials.length} sampled replays per run on the same scenarios and evaluation seeds.`;
  } else if (baseline) {
    message = sameSettings
      ? "Baseline saved in this tab. Change the hyperparameters and start a new run with the same setup."
      : "Compare after training finishes. Both runs use the same algorithm, environment, seed, episode count, and reward.";
  } else if (tuningBaselines.size && fleetRun && status === "Complete") {
    message = "No baseline matches this setup. Restore the original algorithm, environment, seed, episode count, and reward, or save this run as another baseline.";
  }
  const note = byId("tuning-status");
  if (note.textContent !== message) note.textContent = message;
}

function renderTuningResults() {
  const table = byId("tuning-results");
  const changes = byId("tuning-changes");
  const baseline = hasFleet(runConfig?.environment) ? tuningBaselines.get(tuningKey(runConfig)) : undefined;
  table.hidden = !baseline;
  changes.hidden = !tunedEvaluation;
  if (!baseline) return;

  table.caption.textContent = `${runConfig.algorithm.toUpperCase()} · ${number(runConfig.episodes, 0)} episodes · seed ${runConfig.seed}`;
  const count = (trials, predicate) => trials.filter(predicate).length;
  const mean = (trials, field) => trials.reduce((sum, trial) => sum + trial[field], 0) / trials.length;
  const workloadMean = (trials, workload) => mean(trials.filter((trial) => trial.workload === workload), "throughput");
  const shift = hasShift(runConfig.environment);
  const metrics = shift ? [
    ["Paced orders / 100 ticks", (trials) => workloadMean(trials, "paced"), 2, 1],
    ["Burst orders / 100 ticks", (trials) => workloadMean(trials, "burst"), 2, 1],
    ["Mean end backlog", (trials) => mean(trials, "backlog"), 2, -1],
  ] : [
    ["Both orders completed", (trials) => count(trials, completed), 0, 1],
    ["Minimum-time matches", (trials) => count(trials, (trial) => completed(trial) && trial.steps === trial.optimal_steps), 0, 1],
  ];
  metrics.push(["Mean stall ticks", (trials) => mean(trials, "stall_ticks"), 2, -1]);
  const values = metrics.map(([label, measure, precision, direction]) => [
    label, measure(baseline.trials), tunedEvaluation ? measure(tunedEvaluation.trials) : null,
    precision, direction, !shift && precision === 0 ? ` / ${baseline.trials.length}` : "",
  ]);
  values.push(["Training ticks", baseline.training_ticks, tunedEvaluation?.training_ticks ?? null, 0, 0, ""]);

  table.tBodies[0].replaceChildren(...values.map(([label, before, after, precision, direction, suffix]) => {
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = label;
    row.append(heading);
    const difference = after === null ? null : Number((after - before).toFixed(precision));
    row.insertCell().textContent = `${number(before, precision)}${suffix}`;
    row.insertCell().textContent = after === null ? "—" : `${number(after, precision)}${suffix}`;
    const delta = row.insertCell();
    delta.textContent = difference === null ? "—" : signed(difference);
    if (direction * difference > 0) delta.dataset.change = "better";
    if (direction * difference < 0) delta.dataset.change = "worse";
    return row;
  }));
  if (tunedEvaluation) {
    const edits = tuningChanges(baseline, runConfig).map(({ name, label }) =>
      `${label} ${baseline.config[name]} to ${runConfig[name]}`);
    changes.textContent = edits.join(" · ");
  }
}

function cellCenter(point) {
  return point.map((coordinate) => mapInset + (coordinate + 0.5) * cellSize);
}

function floorLayerFor(layout) {
  if (floorLayers.has(layout)) return floorLayers.get(layout);
  const { cells: floor } = floorPlan(layout);
  const floorLayer = document.createElement("canvas");
  floorLayer.width = floorLayer.height = map.width;
  const scale = floorLayer.width / mapSize;
  const context = floorLayer.getContext("2d");
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.fillStyle = "#19241f";
  context.fillRect(0, 0, mapSize, mapSize);
  context.font = "650 11px ui-monospace, monospace";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillStyle = "#b0c2b3";
  for (const row of floor.keys()) {
    const [horizontal, vertical] = cellCenter([row, row]);
    context.fillText(String.fromCharCode(65 + row), horizontal, 16);
    context.fillText(String(row + 1).padStart(2, "0"), 15, vertical);
  }
  for (const [row, cells] of floor.entries()) {
    for (const [column, marker] of [...cells].entries()) {
      const left = mapInset + column * cellSize;
      const top = mapInset + row * cellSize;
      const wall = marker === "#" && (row === 0 || row === floor.length - 1 || column === 0 || column === cells.length - 1);
      context.fillStyle = wall ? "#23312a" : layout === "original" && row === 5 ? "#34453b" : "#2b3a32";
      context.fillRect(left + 0.5, top + 0.5, cellSize - 1, cellSize - 1);
      if (wall) {
        context.strokeStyle = "#3b4c41";
        context.beginPath();
        for (const offset of [0, 10, 20]) {
          context.moveTo(left + 8 + offset, top + 32);
          context.lineTo(left + 16 + offset, top + 12);
        }
        context.stroke();
      } else if (marker === "#") {
        context.fillStyle = "#1e2b24";
        context.fillRect(left + 5, top + 8, 36, 34);
        context.fillStyle = "#6f8575";
        context.fillRect(left + 4, top + 5, 36, 33);
        for (const offset of [9, 24]) {
          context.fillStyle = "#43584c";
          context.fillRect(left + 8, top + offset, 28, 10);
          context.fillStyle = "#97a68a";
          context.fillRect(left + 10, top + offset + 2, 9, 6);
          context.fillRect(left + 21, top + offset + 2, 12, 6);
        }
      }
      if (marker === "S" || marker === "D") {
        const dock = marker === "D";
        context.fillStyle = dock ? "#46573a" : "#3c5145";
        context.fillRect(left + 3, top + 3, cellSize - 6, cellSize - 6);
        context.strokeStyle = dock ? "#b5cc78" : "#88a398";
        context.lineWidth = 2;
        context.strokeRect(left + 3, top + 3, cellSize - 6, cellSize - 6);
        context.fillStyle = dock ? mapLime : "#d4e3d8";
        context.font = "650 9px ui-monospace, monospace";
        context.fillText(dock ? "DOCK" : "START", left + cellSize / 2, top + 37);
      }
    }
  }
  context.strokeStyle = "#5c7061";
  context.lineWidth = 1;
  context.strokeRect(mapInset - 0.5, mapInset - 0.5, cellSize * floor[0].length + 1, cellSize * floor.length + 1);
  floorLayers.set(layout, floorLayer);
  return floorLayer;
}

function floorPlan(layout) {
  return layout === "fulfillment" ? world.fulfillment.floor : world.floor_plans[layout ?? "original"];
}

function usesPhaseMap(frame) {
  return (frame.layout != null && frame.layout !== "original") || frame.order || frame.charge != null || frame.fleet;
}

function traceHeadings(frames, vehicle) {
  let angle = 0;
  return frames.map((frame, index) => {
    const before = frames[index - 1]?.[vehicle];
    const after = frame[vehicle];
    if (before && after && (before[0] !== after[0] || before[1] !== after[1])) {
      angle = Math.atan2(after[1] - before[1], after[0] - before[0]);
    }
    return angle;
  });
}

function vehicleHeadings(frames) {
  return Object.fromEntries(
    ["robot", "scripted_robot", "second_robot"].filter((vehicle) => frames[0][vehicle])
      .map((vehicle) => [vehicle, traceHeadings(frames, vehicle)]),
  );
}

function vehiclePose(frames, targetTick, fraction, vehicle, headings) {
  const previousTick = Math.max(0, targetTick - 1);
  const destination = frames[targetTick][vehicle];
  const origin = frames[previousTick][vehicle] || destination;
  const position = cellCenter(destination.map((coordinate, axis) => origin[axis] + (coordinate - origin[axis]) * fraction));
  const turn = headings[targetTick] - headings[previousTick];
  const angle = headings[previousTick] + Math.atan2(Math.sin(turn), Math.cos(turn)) * fraction;
  return { position, angle };
}

function drawRobot(context, pose, carryingParcel, arrived, color = mapLime) {
  context.save();
  context.translate(...pose.position);
  context.rotate(pose.angle);
  context.fillStyle = "#131f18";
  context.beginPath();
  context.roundRect(-14, -12, 29, 26, 6);
  context.fill();
  context.fillStyle = color;
  context.beginPath();
  context.roundRect(-12, -10, 25, 20, [4, 7, 7, 4]);
  context.fill();
  context.fillStyle = "#3b512e";
  context.fillRect(8, -5, 2, 10);
  if (arrived) {
    context.rotate(-pose.angle);
    context.beginPath();
    context.moveTo(-6, 0);
    context.lineTo(-2, 4);
    context.lineTo(4, -4);
    context.strokeStyle = "#3b512e";
    context.lineWidth = 2;
    context.stroke();
  } else if (carryingParcel) {
    context.fillStyle = "#536b3a";
    context.fillRect(-8, -5, 11, 10);
    context.fillStyle = "#bfce71";
    context.fillRect(-4, -5, 2, 10);
  }
  context.restore();
}

function paintMap(targetTick, fraction = 1, feedbackProgress = 1) {
  if (!world || !trace.length) return;
  if (!usesPhaseMap(trace[0])) {
    warehouseMap.draw(mapContext, trace, targetTick - 1 + fraction, traceMode, false, feedbackProgress);
    return;
  }
  const scale = map.width / mapSize;
  mapContext.save();
  mapContext.setTransform(scale, 0, 0, scale, 0, 0);
  paintTrace(mapContext, trace, headings, targetTick, fraction, feedbackProgress, traceMode);
  mapContext.restore();
}

function paintGridTrace(context, frames, position) {
  if (!usesPhaseMap(frames[0])) {
    warehouseMap.draw(context, frames, position, "episode", true);
    return;
  }
  if (!gridHeadings.has(frames)) {
    gridHeadings.set(frames, vehicleHeadings(frames));
  }
  const headings = gridHeadings.get(frames);
  const scale = context.canvas.width / mapSize;
  context.save();
  context.setTransform(scale, 0, 0, scale, 0, 0);
  const targetTick = Math.ceil(position);
  const fraction = position % 1 || 1;
  paintTrace(context, frames, headings, targetTick, fraction);
  context.restore();
}

function drawStation(context, point, label, fill, accent) {
  const [horizontal, vertical] = cellCenter(point);
  context.fillStyle = fill;
  context.fillRect(horizontal - 19, vertical - 19, 38, 38);
  context.fillStyle = context.strokeStyle = accent;
  context.lineWidth = 1.5;
  context.strokeRect(horizontal - 19, vertical - 19, 38, 38);
  context.font = "650 8px ui-monospace, monospace";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(label, horizontal, vertical + 15);
}

function paintTrace(context, frames, directions, targetTick, fraction, feedbackProgress = 1, mode = "episode") {
  const frame = frames[fraction === 1 ? targetTick : Math.max(0, targetTick - 1)];
  const floor = floorPlan(frame.layout);
  const robot = vehiclePose(frames, targetTick, fraction, "robot", directions.robot);
  context.drawImage(floorLayerFor(frame.layout), 0, 0, mapSize, mapSize);
  context.lineCap = "round";
  context.lineJoin = "round";
  if (frame.charge != null) {
    drawStation(context, floor.charger, "CHARGE", "#354f50", "#b8e4e6");
  }
  if (frame.pack_tick !== undefined) {
    drawStation(context, floor.packing_station, "PACK", "#574631", "#ffcc98");
    drawStation(context, floor.dock, "STAGE", "#46573a", mapLime);
  }
  if (frame.order) {
    for (const [item, [bay, point]] of Object.entries(floor.pick_bays)) {
      const highlighted = item === frame.order;
      drawStation(context, point, `PICK ${bay}`, highlighted ? "#46573a" : "#3c5145", highlighted ? mapLime : "#b0c2b3");
    }
  }
  if (frame.scripted_robot) {
    drawStation(context, world.shared_aisles.parking, "PARK", "#2c4652", mapBlue);
    drawStation(context, world.shared_aisles.replenishment_bay, "REFILL", "#2c4652", mapBlue);
  }
  if (frame.fleet) {
    world.fleet.chargers.forEach((point, index) =>
      drawStation(context, point, `CHARGE ${index + 1}`, "#354f50", "#b8e4e6"));
    const service = frame.shift?.service_left;
    drawStation(context, floor.packing_station, service ? `PACK ${service}` : "PACK", "#574631", "#ffcc98");
    drawStation(context, floor.dock, "STAGE", "#46573a", mapLime);
    if (frame.shift) {
      world.fulfillment.queue_bays.forEach((point, index) =>
        drawStation(context, point, `WAIT ${index + 1}`, "#333951", "#c4c9fc"));
    }
    for (const [item, [bay, point]] of Object.entries(floor.pick_bays)) {
      const color = frame.shift ? "#b0c2b3" : item === frame.fleet[0].order ? mapLime : mapBlue;
      drawStation(context, point, `PICK ${bay}`, "#3c5145", color);
    }
  }
  if (previewFrames.has(frames) || (mode === "reference" && !frame.fleet)) {
    context.beginPath();
    context.moveTo(...robot.position);
    for (let index = targetTick; index < frames.length; index += 1) context.lineTo(...cellCenter(frames[index].robot));
    context.setLineDash([3, 6]);
    context.strokeStyle = "#a0b26e";
    context.lineWidth = 2;
    context.stroke();
    context.setLineDash([]);
  }
  if (targetTick && !frame.fleet) {
    context.beginPath();
    context.moveTo(...cellCenter(frames[0].robot));
    for (let index = 1; index < targetTick; index += 1) context.lineTo(...cellCenter(frames[index].robot));
    context.lineTo(...robot.position);
    context.strokeStyle = "#afc56a";
    context.lineWidth = 3;
    context.stroke();
  }
  const arrived = completed(frame) || frame.tick === frame.delivery_tick;
  const failed = frame.outcome === "depleted";
  const [horizontal, vertical] = robot.position;
  if (arrived || failed || frame.blocked || frame.primary_denied) {
    const color = failed ? "#ff8c7c" : arrived ? mapLime : mapOrange;
    context.strokeStyle = color;
    context.lineWidth = 1.5;
    context.beginPath();
    context.roundRect(horizontal - 19, vertical - 17, 38, 34, 7);
    context.stroke();
    if (feedbackProgress < 1) {
      const radius = 19 + 23 * (1 - (1 - feedbackProgress) ** 3);
      context.globalAlpha = 0.85 * (1 - feedbackProgress);
      context.beginPath();
      context.arc(horizontal, vertical, radius, 0, Math.PI * 2);
      context.stroke();
      context.globalAlpha = 1;
    }
  }
  if (frame.scripted_robot) {
    const scripted = vehiclePose(frames, targetTick, fraction, "scripted_robot", directions.scripted_robot);
    drawRobot(context, scripted, !frame.replenished, frame.script_parked, mapBlue);
    if (frame.scripted_denied) {
      const [column, row] = scripted.position;
      context.strokeStyle = mapOrange;
      context.lineWidth = 1.5;
      context.beginPath();
      context.roundRect(column - 19, row - 17, 38, 34, 7);
      context.stroke();
    }
  }
  if (frame.fleet) {
    paintFleetRobots(context, frames, directions, targetTick, fraction, frame);
  } else {
    drawRobot(context, robot, frame.order ? frame.cargo != null : frame.delivery_tick == null, arrived);
  }
}

function paintFleetRobots(context, frames, directions, targetTick, fraction, frame) {
  frame.fleet.forEach((robot, index) => {
    if (!frames[targetTick].fleet[index].present) return;
    const vehicle = index ? "second_robot" : "robot";
    const color = index ? mapBlue : mapLime;
    const pose = vehiclePose(frames, targetTick, fraction, vehicle, directions[vehicle]);
    drawRobot(context, pose, robot.cargo != null, robot.outcome === "delivered", color);
    if (robot.denied) {
      const [horizontal, vertical] = pose.position;
      context.strokeStyle = mapOrange;
      context.lineWidth = 1.5;
      context.beginPath();
      context.roundRect(horizontal - 19, vertical - 17, 38, 34, 7);
      context.stroke();
    }
  });
}

function paintChart() {
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  if (!history.length || !width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  chart.width = Math.round(width * ratio);
  chart.height = Math.round(height * ratio);
  const context = chart.getContext("2d");
  context.scale(ratio, ratio);
  const style = getComputedStyle(chart);
  const fontSize = parseFloat(style.fontSize) * 0.8;
  context.font = `${fontSize}px ${style.fontFamily}`;
  context.textBaseline = "middle";

  const lowest = Math.floor(Math.min(-100, ...history.map((result) => result.reward)) / 50) * 50;
  const highest = Math.max(100, Math.ceil(Math.max(...history.map((result) => result.reward)) / 50) * 50);
  const ticks = [lowest, 0, highest];
  const left = Math.ceil(Math.max(...ticks.map((value) => context.measureText(signed(value)).width))) + 8;
  const right = width - 5;
  const top = fontSize;
  const bottom = height - fontSize * 3.5;
  if (right <= left || bottom <= top) return;
  const coordinates = (episode, reward) => [
    left + (right - left) * episode / total,
    bottom - (bottom - top) * (reward - lowest) / (highest - lowest),
  ];
  context.fillStyle = style.getPropertyValue("--muted").trim();
  context.textAlign = "right";
  for (const value of ticks) {
    const [, vertical] = coordinates(0, value);
    context.strokeStyle = style.getPropertyValue(value === 0 ? "--chart-zero" : "--line").trim();
    context.setLineDash(value === 0 ? [4, 3] : []);
    context.beginPath();
    context.moveTo(left, vertical);
    context.lineTo(right, vertical);
    context.stroke();
    context.fillText(signed(value), left - 8, vertical);
  }
  context.setLineDash([]);
  context.textAlign = "left";
  context.fillText("0", left, bottom + fontSize);
  context.textAlign = "right";
  context.fillText(number(total, 0), right, bottom + fontSize);
  context.textAlign = "center";
  const middleEpisode = Math.floor(total / 2);
  context.fillText(number(middleEpisode, 0), coordinates(middleEpisode, 0)[0], bottom + fontSize);
  context.fillText("Training episode", (left + right) / 2, bottom + fontSize * 2.5);

  const dotRadius = history.length <= 200 ? 2.5 : 1.5;
  context.fillStyle = style.getPropertyValue("--chart-dot").trim();
  context.globalAlpha = 0.8;
  for (const result of history) {
    const [horizontal, vertical] = coordinates(result.episode, result.reward);
    context.beginPath();
    context.arc(horizontal, vertical, dotRadius, 0, Math.PI * 2);
    context.fill();
  }
  context.globalAlpha = 1;
  context.beginPath();
  averages.forEach((reward, index) => {
    const point = coordinates(index + 1, reward);
    if (index === 0) context.moveTo(...point);
    else context.lineTo(...point);
  });
  context.strokeStyle = style.getPropertyValue("--orange").trim();
  context.lineWidth = 2.25;
  context.lineJoin = "round";
  context.stroke();
  const selected = episodeGrid.selected?.episode;
  if (selected) {
    const [horizontal, vertical] = coordinates(selected.episode, selected.reward);
    context.beginPath();
    context.moveTo(horizontal, top);
    context.lineTo(horizontal, bottom);
    context.lineWidth = 1;
    context.strokeStyle = style.getPropertyValue("--green").trim();
    context.stroke();
    context.beginPath();
    context.arc(horizontal, vertical, 5, 0, Math.PI * 2);
    context.fillStyle = context.strokeStyle;
    context.fill();
    context.lineWidth = 2;
    context.strokeStyle = style.getPropertyValue("--surface").trim();
    context.stroke();
  }
}

function refreshCurveSelection() {
  const result = episodeGrid.selected?.episode;
  const selection = byId("curve-selection");
  selection.hidden = !result;
  selection.textContent = result ? `Episode ${number(result.episode, 0)} · Return ${signed(result.reward)}` : "";
  paintChart();
}

function refreshMetrics() {
  const count = history.length;
  const latest = history.at(-1);
  const recent = history.slice(-25);
  const success = latest?.released != null
    ? recent.reduce((total, row) => total + row.orders_completed, 0) / recent.reduce((total, row) => total + row.released, 0)
    : recent.filter(completed).length / recent.length;
  byId("completion-label").textContent = hasShift(runConfig?.environment) ? "Orders staged" : "Completion rate";
  const target = document.createElement("small");
  target.textContent = `/ ${number(total, 0)}`;
  byId("episode-stat").replaceChildren(`${number(count, 0)} `, target);
  byId("success-stat").textContent = count ? `${number(success * 100, 0)}%` : "—";
  byId("reward-stat").textContent = count ? signed(averages.at(-1)) : "—";
  const epsilonStat = byId("epsilon-stat");
  epsilonStat.textContent = "—";
  if (count) {
    epsilonStat.textContent = latest.epsilon == null ? "N/A" : `${number(latest.epsilon * 100)}%`;
  }
  byId("progress").max = total;
  byId("progress").value = count;
  byId("progress-label").textContent = `${number(count, 0)} of ${number(total, 0)} episodes`;
  byId("chart-empty").hidden = Boolean(count);
  byId("chart-figure").hidden = !count;
  if (count) {
    chart.setAttribute("aria-label", `Returns for ${number(count, 0)} training episodes. Latest episode return ${signed(latest.reward)}. Latest rolling average ${signed(averages.at(-1))}.`);
  }
  setLabeledIcon(byId("outcome"), count ? outcomeLabel(latest) : "—", outcomeIcons[latest?.outcome]);
  byId("outcome").dataset.tone = completed(latest) ? "success"
    : latest?.outcome === "depleted" ? "failure" : latest ? "active" : "";
  byId("steps").textContent = count ? latest.steps : "—";
  byId("energy").textContent = count ? number(latest.energy, 2) : "—";
  const shared = latest?.release_tick != null;
  const fleet = latest?.orders_completed != null;
  const shift = latest?.released != null;
  for (const id of ["primary-denial-metric", "scripted-denial-metric"]) byId(id).hidden = !shared;
  byId("stall-metric").hidden = !shared && !fleet;
  if (shared) {
    byId("primary-denials").textContent = latest.primary_denials;
    byId("scripted-denials").textContent = latest.scripted_denials;
  }
  if (fleet || shared) byId("stall-ticks").textContent = latest.stall_ticks;
  for (const id of ["fleet-orders-metric", "fleet-waits-metric", "fleet-denials-metric"]) byId(id).hidden = !fleet;
  if (fleet) {
    byId("fleet-orders").textContent = `${latest.orders_completed}/${latest.released ?? 2}`;
    byId("fleet-waits").textContent = `${latest.first_waits} / ${latest.second_waits}`;
    byId("fleet-denials").textContent = `${latest.first_denials} / ${latest.second_denials}`;
  }
  for (const [id, field] of [["throughput", "throughput"], ["queue", "queue_wait_ticks"], ["backlog", "backlog"]]) {
    byId(`shift-${id}-metric`).hidden = !shift;
    if (shift) byId(`shift-${id}`).textContent = number(latest[field], 2);
  }
  paintChart();
}

function describeFleet(frame, location) {
  return frame.fleet.map((robot, index) => {
    const state = robot.outcome === "depleted" ? "Battery depleted"
      : robot.denied ? "Move denied"
      : robot.delivery_tick === frame.tick ? "Order staged"
      : frame.shift && robot.delivery_tick != null ? "Returning to charger"
      : frame.shift && robot.order_id === frame.shift.packing_id && robot.order_id != null ? "In packing service"
      : frame.shift?.queue.includes(robot.order_id) ? "Waiting for packing"
      : !robot.present ? "Exited through staging"
      : robot.pack_tick === frame.tick ? "Packed carton"
      : robot.pickup_tick === frame.tick ? "Picked up item"
      : robot.charged ? `Charged +${number(robot.charged)}`
      : robot.cargo ? robot.pack_tick == null ? "Carrying tote" : "Carrying packed carton" : "Tote empty";
    const [bay] = floorPlan(frame.layout).pick_bays[robot.order] ?? [];
    const job = robot.order ? `${robot.order_id ? `#${robot.order_id} ` : ""}${robot.order} at bay ${bay}` : "Available";
    const action = robot.action ? ` · ${robot.action}` : "";
    const status = `AMR ${index + 1} · ${job}${action} · ${state} · ${batteryStatusText(robot.charge, robot.charge_capacity)} · ${robot.waits} stationary · ${robot.denials} denied`;
    byId(index ? "fleet-second-status" : "fleet-first-status").textContent = status;
    return `${status}. ${robot.present ? `At ${location(robot.robot)}. ` : ""}`;
  }).join("");
}

function describeShift(shift) {
  byId("shift-panel").hidden = !shift;
  if (!shift) return;
  byId("shift-orders").textContent = `Released ${shift.released} · Staged ${shift.orders_completed} · Backlog ${shift.backlog} (${shift.unassigned} unassigned)`;
  const packing = shift.packing_id == null ? "Packing idle" : `Packing #${shift.packing_id} · ${shift.service_left} ticks left`;
  const queue = shift.queue.length ? shift.queue.map((id) => `#${id}`).join(", ") : "Empty";
  byId("shift-packing").textContent = `${packing} · FIFO queue ${queue} · ${shift.queue_wait_ticks} queue ticks`;
  const stock = Object.entries(shift.stock).map(([item, count]) => `${item} ${count} (${shift.reserved[item]} reserved)`);
  byId("shift-stock").textContent = `Rack stock · ${stock.join(" · ")}`;
  byId("shift-order-list").replaceChildren(...shift.orders.map((order) => {
    const stage = order.delivery_tick != null ? `Staged at tick ${order.delivery_tick}`
      : order.stranded_tick != null ? `Stranded at tick ${order.stranded_tick}`
      : order.pack_tick != null ? "Packed"
      : order.pack_start_tick != null ? "In packing"
      : order.queue_tick != null ? "Queued"
      : order.pickup_tick != null ? "Picked"
      : order.robot != null ? "Reserved" : "Awaiting assignment";
    const entry = document.createElement("li");
    const assigned = order.robot == null ? "" : ` · AMR ${order.robot}`;
    entry.textContent = `#${order.id} ${order.item} · Released ${order.release_tick}${assigned} · ${stage}`;
    return entry;
  }));
}

function transitionReward(frame) {
  return Object.values(frame.rewards).reduce((sum, value) => sum + value, 0);
}

function describeTick() {
  const frame = trace[tick];
  if (!frame) return;
  const floor = floorPlan(frame.layout);
  scrub.value = tick;
  scrub.setAttribute("aria-valuetext", `Tick ${frame.tick} of ${trace.at(-1).tick}`);
  byId("trace-limit").textContent = `${tick} / ${trace.length - 1}`;
  const droppedOff = frame.outcome === "running" && frame.tick === frame.delivery_tick;
  const action = frame.action === "Wait" ? "Wait" : frame.action ? `Move ${frame.action.toLowerCase()}`
    : frame.fleet && tick ? "Both AMR requests resolved" : "Episode start";
  const pickedUp = frame.order && frame.tick === frame.pickup_tick;
  const packed = frame.tick === frame.pack_tick;
  const replenished = frame.replenished && !trace[tick - 1]?.replenished;
  const parked = frame.script_parked && !trace[tick - 1]?.script_parked;
  const staged = frame.fleet && frame.outcome === "running" && frame.fleet.some((robot) => robot.delivery_tick === tick);
  const events = [[action, frame.action === "Wait" ? "pause" : frame.action?.toLowerCase() ?? "play"],
    [frame.blocked && "Blocked move", "blocked", "warning"],
    [conflictLabels[frame.conflict], "blocked", "warning"],
    [frame.primary_denied && "Order AMR denied", "blocked", "warning"],
    [frame.scripted_denied && "Replenishment AMR denied", "blocked", "warning"],
    [replenished && "Bay replenished", "parcel-check", "success"],
    [parked && "Replenishment AMR parked", "home-check", "success"],
    [pickedUp && `Picked up ${frame.order}`, "parcel-check", "success"],
    [packed && `Packed ${frame.order}`, "parcel-check", "success"],
    [frame.charged > 0 && `Charged +${number(frame.charged)}`, "bolt", "success"],
    [droppedOff && "Parcel dropped off", "parcel-check", "success"],
    [staged && "One order staged", "parcel-check", "success"],
    [outcomeLabel(frame), outcomeIcons[frame.outcome], completed(frame) ? "success" : "failure"],
  ].filter(([label]) => label);
  byId("event").replaceChildren(...events.map(([label, symbol, tone = ""]) => {
    const chip = document.createElement("span");
    chip.className = "event-chip";
    chip.dataset.tone = tone;
    chip.append(icon(symbol), label);
    return chip;
  }));
  eventReadout.dataset.tone = completed(frame) || droppedOff ? "success" : outcomeIcons[frame.outcome] ? "failure"
    : frame.blocked || frame.conflict ? "warning" : "";
  byId("step-reward").textContent = tick ? signed(transitionReward(frame)) : "—";
  byId("cumulative-reward").textContent = signed(cumulativeRewards[tick]);
  for (const output of document.querySelectorAll("[data-term]")) {
    output.textContent = tick ? signed(frame.rewards[output.dataset.term] ?? 0) : "—";
  }
  const location = ([column, row]) => `column ${String.fromCharCode(65 + column)}, row ${row + 1}`;
  const aisleStatus = byId("aisle-status");
  aisleStatus.hidden = !frame.scripted_robot;
  byId("scripted-robot-key").hidden = !frame.scripted_robot;
  byId("second-robot-key").hidden = !frame.fleet;
  byId("fleet-first-status").hidden = byId("fleet-second-status").hidden = !frame.fleet;
  describeShift(frame.shift);
  let scripted = "";
  if (frame.scripted_robot) {
    const stage = frame.script_parked ? "Parked" : frame.replenished ? "Returning to parking"
      : tick <= frame.release_tick ? `Waiting to depart after tick ${frame.release_tick}` : "Carrying replenishment tote";
    const request = frame.script_action ? ` · Requested ${frame.script_action.toLowerCase()}` : "";
    aisleStatus.textContent = `${stage}${request} · Denials ${frame.primary_denials} order / ${frame.scripted_denials} replenishment · Stall ticks ${frame.stall_ticks} · ${batteryStatusText(frame.script_charge, frame.charge_capacity)}`;
    scripted = ` Replenishment AMR at ${location(frame.scripted_robot)}. ${aisleStatus.textContent}.`;
  }
  const orderStatus = byId("order-status");
  orderStatus.hidden = !frame.order;
  let order = "";
  if (frame.order) {
    const [bay, point] = floor.pick_bays[frame.order];
    const stock = Object.entries(frame.stock).map(([item, count]) => `${floor.pick_bays[item][0]} ${item} ×${count}`);
    const cargo = frame.cargo && frame.pack_tick != null ? `Carton ${frame.cargo} packed` : `Tote ${frame.cargo ?? "empty"}`;
    orderStatus.textContent = `Order ${frame.order} at bay ${bay} · ${cargo} · Stock ${stock.join(", ")}`;
    order = ` Pick bay ${bay} at ${location(point)}. ${orderStatus.textContent}.`;
  }
  const batteryStatus = byId("battery-status");
  batteryStatus.hidden = frame.charge == null;
  let battery = "";
  if (frame.charge != null) {
    batteryStatus.textContent = `${batteryStatusText(frame.charge, frame.charge_capacity)} · Charging ticks ${frame.charge_ticks}`;
    battery = ` Charging dock at ${location(floor.charger)}. ${batteryStatus.textContent}.`;
  }
  const packing = frame.pack_tick === undefined ? "" :
    ` Packing station at ${location(floor.packing_station)}. Outbound staging at ${location(floor.dock)}.`;
  const robots = frame.fleet ? describeFleet(frame, location) : `Robot at ${location(frame.robot)}.`;
  const cargo = usesPhaseMap(frame) ? "" : frame.delivery_tick == null ? " Carrying the parcel." : " Parcel at the dock.";
  map.setAttribute("aria-label", `${floor.name} floor. Tick ${frame.tick}. ${robots}${scripted}${order}${battery}${packing}${cargo} ${events.map(([label]) => label).join(". ")}.`);
}

function suspendPlaybackFrames() {
  cancelAnimationFrame(playbackFrame);
  playbackFrame = 0;
  animationStart = null;
}

function queuePlaybackFrame() {
  if (playing && playbackVisible && !document.hidden && !playbackFrame && !configDialog.open && !analysisSheet.open) {
    playbackFrame = requestAnimationFrame(animate);
  }
}

function stopPlayback() {
  playing = false;
  suspendPlaybackFrames();
  setLabeledIcon(play, "Play trace", "play");
}

function setTrace(frames, label, autoplay, duration = 270, mode = "episode", result = null) {
  stopPlayback();
  if (!frames?.length) return;
  byId("jump-outcome-status").textContent = "";
  byId("jump-to-outcome").hidden = mode === "preview" || frames.length < 2;
  player.querySelector(".preview-settings").hidden = mode !== "preview";
  byId("follow").hidden = mode !== "preview" && mode !== "episode";
  if (mode !== "grid") {
    episodeGrid.clearSelection();
    refreshCurveSelection();
  }
  const evaluation = mode === "policy" || mode === "reference";
  const comparisonButton = byId("reference");
  comparisonButton.hidden = !evaluation || !replayComparison?.reference.frames?.length;
  if (!comparisonButton.hidden) {
    const reference = replayComparison.reference;
    setLabeledIcon(
      comparisonButton,
      mode === "reference" ? "Back to policy replay" : `Play ${reference.name.toLowerCase()}`,
      mode === "reference" ? "replay" : "reference",
    );
  }
  byId("replay-evaluation").hidden = !evaluation || byId("policy-evaluation").hidden;
  const metrics = byId("selected-episode-metrics");
  metrics.hidden = !result;
  metrics.textContent = result ? `Energy used ${number(result.energy, 2)}` : "";
  byId("floor-heading").textContent = ({
    grid: "Episode preview", episode: "Latest training episode", preview: "Warehouse map",
    policy: "Trained policy replay", reference: "Reference route",
  })[mode];
  trace = frames;
  let reward = 0;
  cumulativeRewards = frames.map((frame, index) => {
    if (index > 0) reward += transitionReward(frame);
    return reward;
  });
  traceMode = mode;
  if (usesPhaseMap(frames[0])) headings = vehicleHeadings(frames);
  tick = 0;
  stepProgress = 0;
  traceDuration = duration;
  scrub.max = frames.length - 1;
  scrub.disabled = frames.length < 2;
  play.disabled = frames.length < 2;
  byId("trace-title").textContent = label;
  byId("map-key-return").hidden = mode === "reference" || !frames.some((frame) => frame.delivery_tick != null && frame.tick > frame.delivery_tick);
  byId("map-key-outbound").hidden = mode === "reference";
  byId("map-key-reference").hidden = mode !== "reference" || Boolean(frames[0].fleet);
  byId("map-key-preview").hidden = mode !== "preview" || (usesPhaseMap(frames[0]) && !previewFrames.has(frames));
  describeTick();
  paintMap(0);
  if (autoplay) startPlayback();
}

function positionConfiguration() {
  const anchor = configure.getBoundingClientRect();
  configDialog.style.setProperty("--dialog-top", `${anchor.bottom + 8}px`);
  configDialog.style.setProperty("--dialog-edge", `${anchor.right}px`);
}

function openConfiguration() {
  if (configDialog.open) return;
  closeAnalysis();
  positionConfiguration();
  configure.focus({ preventScroll: true });
  configDialog.showModal();
  suspendPlaybackFrames();
}

function openAnalysis(region, title) {
  if (!mobileLayout.matches || analysisSheet.open) return;
  byId("analysis-sheet-heading").textContent = title;
  analysisRegion = region;
  analysisSheet.append(region);
  analysisSheet.showModal();
  suspendPlaybackFrames();
}

function restoreAnalysis() {
  if (!analysisRegion) return;
  if (analysisRegion.id === "learning-region") analysisPane.prepend(analysisRegion);
  else analysisPane.append(analysisRegion);
  analysisRegion = null;
}

function closeAnalysis() {
  if (analysisSheet.open) analysisSheet.close();
  restoreAnalysis();
}

function inspectGridTrace({ episode, frames }) {
  following = false;
  queuedTrace = null;
  setTrace(frames, trainingTraceLabel(episode), false, 270, "grid", episode);
  refreshCurveSelection();
  if (analysisSheet.open) {
    closeAnalysis();
    byId("floor-heading").focus({ preventScroll: true });
  }
}

function terminalFeedback() {
  const frame = trace[tick];
  return tick === trace.length - 1 && (completed(frame) || frame?.outcome === "depleted") && !motion.matches;
}

function paintCurrentMap() {
  if (stepProgress && tick < trace.length - 1 && !motion.matches) {
    const eased = stepProgress ** 2 * (3 - 2 * stepProgress);
    paintMap(tick + 1, eased);
  } else {
    paintMap(tick, 1, playing && terminalFeedback() ? stepProgress : 1);
  }
}

function finishPlayback() {
  stopPlayback();
  paintMap(tick);
  if (following && queuedTrace) {
    const nextTrace = queuedTrace;
    queuedTrace = null;
    setTrace(nextTrace.frames, nextTrace.label, true, 110, "episode", nextTrace.result);
  }
}

function previewMission(environment) {
  following = false;
  queuedTrace = null;
  if (hasShift(environment)) {
    setTrace(world.fulfillment.preview, "Dispatch preview · burst workload · carton first", false, 270, "preview");
    return;
  }
  if (hasFleet(environment)) {
    setTrace(world.fleet.preview, "Joint reference preview · AMR 1 carton · both full charge", false, 270, "preview");
    return;
  }
  if (hasSharedAisles(environment)) {
    const choice = byId("aisle-preview");
    const scenario = choice.value;
    const charge = byId("charge-preview").value;
    const preview = world.shared_aisles.previews[scenario];
    byId("charge-preview-setting").hidden = scenario !== "carton";
    if (scenario === "carton") {
      previewFrames.add(preview[charge]);
      setTrace(preview[charge], `Shared aisles · carton route · ${charge} starting charge`, false, 270, "preview");
    } else {
      setTrace(preview, `Shared aisles · ${choice.selectedOptions[0].text}`, false, 270, "preview");
    }
    return;
  }
  if (hasBattery(environment)) {
    const charge = byId("charge-preview").value;
    const layout = hasLayouts(environment) ? byId("preview-floor").value : "original";
    const demos = hasPacking(environment) ? world.floor_plans[layout].demos : world.charging_demos;
    const label = hasPacking(environment) ? "Pack and stage preview" : "Shortest-path preview";
    const suffix = hasLayouts(environment) ? layoutSuffix({ layout }) : "";
    previewFrames.add(demos[charge]);
    setTrace(demos[charge], `${label}${suffix} · ${charge} starting charge`, false, 270, "preview");
    return;
  }
  const stocked = environment === "stocked_racks";
  const frames = stocked ? world.stocked_racks_demo : world.navigation_demo;
  const mission = stocked ? "pick and deliver" : "dock delivery";
  previewFrames.add(frames);
  setTrace(frames, `Shortest-path preview · ${mission}`, false, 270, "preview");
}

function previewWarehouse() {
  previewMission(byId("environment").value);
}

function animate(timestamp) {
  playbackFrame = 0;
  if (!playing) return;
  const settling = terminalFeedback();
  const duration = settling ? feedbackDuration : traceDuration;
  animationStart ??= timestamp - stepProgress * duration;
  stepProgress = Math.min(1, (timestamp - animationStart) / duration);
  if (stepProgress === 1) {
    stepProgress = 0;
    if (tick === trace.length - 1) {
      finishPlayback();
      return;
    }
    tick += 1;
    animationStart = timestamp;
    describeTick();
    if (tick === trace.length - 1 && !terminalFeedback()) {
      finishPlayback();
      return;
    }
    paintCurrentMap();
  } else if (!motion.matches) {
    paintCurrentMap();
  }
  queuePlaybackFrame();
}

function startPlayback() {
  if (trace.length < 2) return;
  if (tick === trace.length - 1) {
    tick = 0;
    stepProgress = 0;
    describeTick();
    paintMap(0);
  }
  playing = true;
  setLabeledIcon(play, "Pause trace", "pause");
  queuePlaybackFrame();
}

function scheduleBatch(delay = 130) {
  clearTimeout(trainingTimer);
  if (status === "Training") trainingTimer = setTimeout(advance, delay);
}

async function advance() {
  if (status !== "Training" || pending) return;
  pending = true;
  refreshControls();
  try {
    const result = await request("advance", { run_id: runId, cursor: history.length });
    for (const episode of result.episodes) {
      history.push(episode);
      const recent = history.slice(-25);
      averages.push(recent.reduce((sum, item) => sum + item.reward, 0) / recent.length);
    }
    if (result.frames) {
      const latest = history.at(-1);
      latestTrace = { frames: result.frames, label: trainingTraceLabel(latest), result: latest };
      if (following && !playing) setTrace(latestTrace.frames, latestTrace.label, !motion.matches, 110, "episode", latest);
      else if (following) queuedTrace = latestTrace;
      episodeGrid.record(latest, result.frames, result.complete);
    }
    if (result.episodes.length) clearEvaluation();
    if (result.complete) status = "Complete";
    refreshMetrics();
  } catch (error) {
    status = "Paused";
    showError(`Training paused. ${error.message}`);
  } finally {
    pending = false;
    refreshControls();
    scheduleBatch();
  }
}

const presetSelect = byId("saved-presets");
const presetName = byId("preset-name");
const presetStatus = byId("preset-status");
const presetLoad = byId("load-preset");
const presetPhase = byId("environment");
const presetStoragePrefix = () => `warehouse-rl-lab:presets:v1:${presetPhase.value}:`;

function presetFields() {
  return [...document.querySelectorAll('#setup input[type="number"], #settings select, #monitor-settings select')]
    .filter((field) => field !== presetPhase);
}

function canSavePresetField(field) {
  return !field.matches(":disabled") && !field.closest("[hidden]");
}

function refreshPresets(selected = "") {
  byId("preset-phase").textContent = `Saved for ${presetPhase.selectedOptions[0].label}`;
  const options = [];
  try {
    const prefix = presetStoragePrefix();
    for (let index = 0; index < localStorage.length; index++) {
      const key = localStorage.key(index);
      if (!key?.startsWith(prefix)) continue;
      try {
        const { name, values } = JSON.parse(localStorage.getItem(key));
        if (typeof name === "string" && values && typeof values === "object") options.push(new Option(name, key));
      } catch {
        continue;
      }
    }
    options.sort((first, second) => first.text.localeCompare(second.text));
    presetSelect.replaceChildren(new Option(options.length ? "Choose a configuration" : "No saved configurations", ""), ...options);
    if (options.some((option) => option.value === selected)) presetSelect.value = selected;
    byId("save-preset").disabled = false;
  } catch {
    presetSelect.replaceChildren(new Option("Browser storage unavailable", ""));
    byId("save-preset").disabled = true;
  }
  presetSelect.disabled = !options.length || byId("save-preset").disabled;
  presetLoad.disabled = !presetSelect.value;
}

byId("save-preset").addEventListener("click", () => {
  const name = presetName.value.trim();
  if (!name) {
    presetStatus.textContent = "Enter a name for this configuration.";
    presetName.focus();
    return;
  }
  const fields = presetFields().filter(canSavePresetField);
  const invalid = fields.find((field) => !field.validity.valid);
  if (invalid) {
    presetStatus.textContent = "Correct the highlighted setting before saving.";
    invalid.reportValidity();
    return;
  }
  const key = `${presetStoragePrefix()}${name.toLowerCase()}`;
  try {
    if (localStorage.getItem(key) !== null) {
      presetStatus.textContent = "This phase already has a configuration with that name.";
      presetName.focus();
      return;
    }
    const values = Object.fromEntries(fields.map((field) => [field.id, field.value]));
    localStorage.setItem(key, JSON.stringify({ name, values }));
  } catch {
    presetStatus.textContent = "Could not save this configuration in browser storage.";
    return;
  }
  presetName.value = "";
  refreshPresets(key);
  presetStatus.textContent = `Saved “${name}” in this browser.`;
});

presetName.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.isComposing) return;
  event.preventDefault();
  byId("save-preset").click();
});

presetSelect.addEventListener("change", () => {
  presetLoad.disabled = !presetSelect.value;
  presetStatus.textContent = "";
});

presetLoad.addEventListener("click", () => {
  try {
    const { name, values } = JSON.parse(localStorage.getItem(presetSelect.value));
    const remaining = new Map(Object.entries(values));
    const apply = (field) => {
      const value = remaining.get(field.id);
      if (typeof value !== "string") return;
      const previous = field.value;
      field.value = value;
      if (field.value !== value || !field.validity.valid || field.selectedOptions?.[0]?.matches(":disabled")) {
        field.value = previous;
        return;
      }
      remaining.delete(field.id);
      field.dispatchEvent(new Event("input", { bubbles: true }));
      field.dispatchEvent(new Event("change", { bubbles: true }));
    };
    const algorithm = byId("algorithm");
    if (canSavePresetField(algorithm)) apply(algorithm);
    for (const field of presetFields()) {
      if (canSavePresetField(field)) apply(field);
    }
    presetStatus.textContent = remaining.size
      ? `Loaded “${name}”. Some saved settings are unavailable in this version.`
      : `Loaded “${name}” for the next run.`;
  } catch {
    presetStatus.textContent = "Could not load this saved configuration.";
    refreshPresets();
  }
});

presetPhase.addEventListener("change", () => {
  presetName.value = "";
  presetStatus.textContent = "";
  refreshPresets();
});
window.addEventListener("storage", (event) => {
  if (event.key === null || event.key.startsWith(presetStoragePrefix())) refreshPresets(presetSelect.value);
});
refreshPresets();

setup.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (pending || status === "Training") return;
  const config = {
    episodes: byId("episodes").valueAsNumber,
    seed: byId("seed").valueAsNumber,
    environment: byId("environment").value,
    algorithm: byId("algorithm").value,
    reward_weights: numericFieldValues(rewardWeightFields),
    ...numericFieldValues(hyperparameterFields),
  };
  if (hasLayouts(config.environment)) config.layout_training = byId("layout-training").value;
  if (usesBatteryProtocol(config.environment)) config.battery_protocol = byId("battery-protocol").value;
  if (usesWarmStart(config.environment, config.algorithm)) config.warm_start = byId("warm-start").value === "warm";
  const previousStatus = status;
  configDialog.close();
  pending = true;
  status = "Starting";
  refreshControls();
  showError("");
  try {
    const result = await request("start", config);
    runId = result.run_id;
    runConfig = result.config;
    tunedEvaluation = undefined;
    renderTuningResults();
    if (hasFleet(config.environment)) configureFleetCases(config.environment);
    history.length = 0;
    averages.length = 0;
    total = runConfig.target_episodes ?? config.episodes;
    latestTrace = null;
    byId("run-name").value = "";
    byId("run-notes").value = "";
    setRunSaveStatus("");
    clearEvaluation();
    status = "Training";
    episodeGrid.reset(total);
    previewWarehouse();
    following = true;
    refreshRunSummary();
    refreshMetrics();
  } catch (error) {
    status = previousStatus;
    showError(error.message);
  } finally {
    pending = false;
    refreshControls();
    if (event.submitter === byId("start") && status === "Training" && document.activeElement === document.body) {
      byId("pause").focus({ preventScroll: true });
    }
    scheduleBatch(0);
  }
});

byId("pause").addEventListener("click", () => {
  status = status === "Training" ? "Paused" : "Training";
  if (status === "Training") {
    showError("");
  }
  refreshControls();
  scheduleBatch(0);
});

byId("algorithm").addEventListener("change", () => {
  const environment = byId("environment").value;
  const algorithm = byId("algorithm").value;
  selectedAlgorithms.set(environment, algorithm);
  byId("warm-start-setting").hidden = !usesWarmStart(environment, algorithm);
  updateEnvironmentNote(environment, algorithm);
  showHyperparameters();
});
byId("environment").addEventListener("change", () => {
  const environment = byId("environment").value;
  updateEnvironmentSettings();
  if (traceMode === "preview" || environment !== runConfig?.environment) previewWarehouse();
});
byId("battery-protocol").addEventListener("change", () => {
  const protocol = byId("battery-protocol").value;
  selectedBatteryProtocols.set(byId("environment").value, protocol);
  byId("charge-preview").value = protocol;
  if (traceMode === "preview") previewWarehouse();
});
byId("warm-start").addEventListener("change", () => {
  selectedTrainingStarts.set(byId("environment").value, byId("warm-start").value);
  updateEnvironmentNote(byId("environment").value, byId("algorithm").value);
});
byId("charge-preview").addEventListener("change", previewWarehouse);
byId("preview-floor").addEventListener("change", previewWarehouse);
byId("aisle-preview").addEventListener("change", previewWarehouse);
byId("evaluation-floor").addEventListener("change", clearEvaluation);
byId("fleet-case").addEventListener("change", clearEvaluation);
byId("fleet-policy-mode").addEventListener("change", clearEvaluation);
byId("reset-reward-weights").addEventListener("click", () => {
  rewardWeightEdits.delete(byId("environment").value);
  showRewardWeights();
});
rewardWeightSettings.addEventListener("invalid", () => {
  byId("reward-settings").open = true;
}, true);
byId("reset-hyperparameters").addEventListener("click", () => {
  hyperparameterEdits.delete(hyperparameterKey());
  showHyperparameters();
});
hyperparameterSettings.addEventListener("invalid", () => {
  byId("advanced-settings").open = true;
}, true);
setup.addEventListener("invalid", openConfiguration, true);
setup.addEventListener("change", refreshRunSummary);

configure.addEventListener("click", openConfiguration);
byId("monitor-setup-link").addEventListener("click", openConfiguration);
byId("close-config").addEventListener("click", () => configDialog.close());
byId("open-episodes").addEventListener("click", () => openAnalysis(byId("episodes-region"), "Episodes"));
byId("open-outcomes").addEventListener("click", () => openAnalysis(byId("learning-region"), "Learning outcomes"));
byId("close-analysis").addEventListener("click", closeAnalysis);

for (const dialog of [configDialog, analysisSheet]) {
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener("close", () => {
    if (dialog === analysisSheet) restoreAnalysis();
    queuePlaybackFrame();
  });
}

function clearEvaluation() {
  byId("policy-evaluation").hidden = true;
  byId("replay-evaluation").hidden = true;
  byId("replay-evaluation").open = false;
  byId("reference").hidden = true;
  replayComparison = null;
}

byId("evaluate-tuning").addEventListener("click", async () => {
  const key = tuningKey(runConfig);
  pending = true;
  refreshControls();
  showError("");
  try {
    const evaluation = await request("evaluate", { run_id: runId });
    if (tuningBaselines.has(key)) tunedEvaluation = evaluation;
    else tuningBaselines.set(key, { ...evaluation, config: runConfig });
    renderTuningResults();
  } catch (error) {
    showError(error.message);
  } finally {
    pending = false;
    refreshControls();
  }
});

byId("clear-tuning").addEventListener("click", () => {
  tuningBaselines.delete(tuningKey(runConfig));
  tunedEvaluation = undefined;
  renderTuningResults();
  refreshControls();
});

function configureFleetCases(environment) {
  const menu = byId("fleet-case");
  const shift = hasShift(environment);
  const cases = shift ? world.fulfillment.cases : world.fleet.cases.filter(([, firstCharge, secondCharge]) =>
    firstCharge === runConfig.battery_protocol && secondCharge === runConfig.battery_protocol);
  menu.replaceChildren(...cases.map(([first, second, third], index) => new Option(
    shift ? `${workloadLabels[first]} · ${second.toLowerCase()} first` : `AMR 1 ${first.toLowerCase()} · charge ${second} / ${third}`,
    index,
  )));
  menu.selectedIndex = shift ? 2 : 0;
}

function showReplayComparison(mode) {
  const { frames, title, result } = replayComparison[mode];
  following = false;
  queuedTrace = null;
  setTrace(frames, title, !motion.matches, 270, mode, result);
  byId("floor-heading").focus({ preventScroll: true });
}

byId("reference").addEventListener("click", () => {
  if (replayComparison) showReplayComparison(traceMode === "reference" ? "policy" : "reference");
});

byId("replay").addEventListener("click", async () => {
  pending = true;
  refreshControls();
  showError("");
  try {
    const replay = await request("replay", {
      run_id: runId,
      ...(hasLayouts(runConfig.environment) && { layout: byId("evaluation-floor").value }),
      ...(hasFleet(runConfig.environment) && {
        fleet_case: Number(byId("fleet-case").value), policy_mode: byId("fleet-policy-mode").value,
      }),
    });
    const result = replay.result;
    const missions = replay.evaluation;
    const successes = missions.filter(completed);
    const fastest = successes.filter((mission) => mission.steps === mission.optimal_steps);
    const shared = result.release_tick != null;
    const chargeScope = runConfig?.battery_protocol === "low" ? "low-charge" : "full-charge";
    const scope = shared ? `orders, ${chargeScope} starts, and release times`
      : result.battery_case ? `orders with ${chargeScope} starts`
      : result.order ? "stocked-rack orders" : "the static floor";
    const evaluation = byId("policy-evaluation");
    const depletions = missions.filter((mission) => mission.outcome === "depleted").length;
    const batterySummary = result.battery_case ? ` Battery depletions ${depletions}/${missions.length}.` : "";
    const floor = result.layout ? world.floor_plans[result.layout] : null;
    const provenance = replay.seen_in_training ? "seen in training" : "unseen in training";
    const floorSummary = floor ? `${floor.name} (${provenance}). ` : "";
    const parked = shared ? ` Replenishment AMR parked in ${missions.filter((mission) => mission.script_parked).length}/${missions.length}.` : "";
    if (hasShift(runConfig.environment)) {
      const group = missions.filter((mission) => mission.workload === result.workload);
      const mean = (field) => number(group.reduce((total, mission) => total + mission[field], 0) / group.length, 2);
      const mode = byId("fleet-policy-mode").value === "sampled" ? "Sampled" : "Greedy";
      evaluation.textContent = `${mode} · ${workloadLabels[result.workload]} workload · ${group.length} trials. Mean ${mean("throughput")} orders per 100 ticks, ${mean("backlog")} orders in end backlog, ${mean("queue_wait_ticks")} order queue ticks. Replay staged ${result.orders_completed}/${result.released}. Dispatch reference staged ${result.reference_orders}/${result.released}.`;
    } else if (hasFleet(runConfig.environment)) {
      const sum = (field) => missions.reduce((total, mission) => total + mission[field], 0);
      const mode = byId("fleet-policy-mode").value === "sampled" ? "Sampled" : "Greedy";
      evaluation.textContent = `${mode} policy completed both orders in ${successes.length}/${missions.length} trials. ${fastest.length}/${missions.length} matched the minimum time. Staged ${sum("orders_completed")}/${2 * missions.length} orders. Mean stationary ticks per AMR ${number(sum("first_waits") / missions.length)} / ${number(sum("second_waits") / missions.length)}. Denied moves ${sum("first_denials")} / ${sum("second_denials")}. Stall ticks ${sum("stall_ticks")}. Replay ${result.steps} ticks · joint reference ${result.optimal_steps} ticks.`;
    } else {
      evaluation.textContent = `${floorSummary}Completed ${successes.length}/${missions.length} across ${scope}. ${fastest.length}/${missions.length} matched the minimum time.${batterySummary}${parked} The replay took ${result.steps} ticks. The fastest completion takes ${result.optimal_steps}.`;
    }
    evaluation.hidden = false;
    const scenario = replayScenario(result);
    const referenceName = hasShift(runConfig.environment) ? "Dispatch reference"
      : hasFleet(runConfig.environment) ? "Fastest joint route" : "Fastest route";
    const referenceTitle = hasShift(runConfig.environment) ? "Centralized dispatch reference" : referenceName;
    replayComparison = {
      policy: {
        frames: replay.frames,
        title: `Policy replay · ${scenario} · ${outcomeLabel(result)} · Return ${signed(result.reward)}`,
        result,
      },
      reference: {
        frames: replay.reference,
        name: referenceName,
        title: `${referenceTitle} · ${scenario} · ${(replay.reference?.length ?? 1) - 1} ticks`,
      },
    };
    showReplayComparison("policy");
  } catch (error) {
    showError(error.message);
  } finally {
    pending = false;
    refreshControls();
  }
});

play.addEventListener("click", () => {
  if (playing) {
    following = false;
    queuedTrace = null;
    stopPlayback();
    paintCurrentMap();
  } else {
    startPlayback();
  }
});

byId("follow").addEventListener("click", () => {
  if (!latestTrace) return;
  following = !motion.matches;
  queuedTrace = null;
  setTrace(latestTrace.frames, latestTrace.label, following, 110, "episode", latestTrace.result);
  byId("floor-heading").focus({ preventScroll: true });
});

motion.addEventListener("change", () => {
  if (!motion.matches) return;
  following = false;
  queuedTrace = null;
  stopPlayback();
  stepProgress = 0;
  paintMap(tick);
});

function seekTrace(targetTick) {
  following = false;
  queuedTrace = null;
  stopPlayback();
  tick = targetTick;
  stepProgress = 0;
  byId("jump-outcome-status").textContent = "";
  describeTick();
  paintMap(tick);
}

scrub.addEventListener("input", () => seekTrace(Number(scrub.value)));

mobileLayout.addEventListener("change", () => {
  if (!mobileLayout.matches) closeAnalysis();
});
window.addEventListener("resize", () => {
  if (configDialog.open) positionConfiguration();
});

byId("jump-to-outcome").addEventListener("click", () => {
  seekTrace(trace.length - 1);
  byId("jump-outcome-status").textContent = `${outcomeLabel(trace[tick])} at tick ${number(tick, 0)}.`;
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) suspendPlaybackFrames();
  else queuePlaybackFrame();
});

new IntersectionObserver(([entry]) => {
  playbackVisible = entry.isIntersecting;
  if (playbackVisible) queuePlaybackFrame();
  else suspendPlaybackFrames();
}).observe(map.closest(".floor-panel"));

byId("export").addEventListener("click", () => {
  const fields = ["episode", "outcome", "reward", "steps", "delivery_tick", "energy", "blocked", "waits", "epsilon"];
  if (runConfig.environment !== "navigation") fields.push("order", "pickup_tick");
  if (hasBattery(runConfig.environment)) {
    fields.push("battery_case", "initial_charge", "end_charge", "charge_ticks", "charge_added");
  }
  if (hasPacking(runConfig.environment)) fields.push("pack_tick");
  if (hasLayouts(runConfig.environment)) fields.push("layout");
  if (hasSharedAisles(runConfig.environment)) {
    fields.push("release_tick", "primary_denials", "scripted_denials", "stall_ticks", "replenished", "script_parked");
  }
  if (hasFleet(runConfig.environment)) {
    fields.push("orders_completed", "first_denials", "second_denials", "first_waits", "second_waits", "stall_ticks");
    if (hasShift(runConfig.environment)) {
      fields.push("workload", "first_item", "released", "backlog", "unassigned", "throughput",
        "queue_wait_ticks", "mean_cycle_ticks", "peak_queue", "packing_ticks", "depletions");
    } else {
      fields.push("battery_case", "pack_tick", "second_order", "second_battery_case",
        "second_pickup_tick", "second_pack_tick", "second_delivery_tick");
    }
  }
  const terms = ["Delivery", "Time", "Energy", "Blocked", "Failure"];
  const { reward_weights: rewardWeights, ...settings } = runConfig;
  const configKeys = [...Object.keys(settings), ...Object.keys(rewardWeights).map((weight) => `weight_${weight}`)];
  const headings = [...fields, ...terms.map((term) => `reward_${term.toLowerCase()}`), ...configKeys];
  const rows = history.map((result) => [
    ...fields.map((field) => result[field]), ...terms.map((term) => result.breakdown[term]),
    ...Object.values(settings), ...Object.values(rewardWeights),
  ].join(","));
  const file = new Blob([[headings.join(","), ...rows].join("\r\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = `warehouse-${runConfig.algorithm}-seed-${runConfig.seed}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

byId("save-run").addEventListener("click", saveCompletedRun);
byId("run-name").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    saveCompletedRun();
  }
});

new ResizeObserver(paintChart).observe(chart);
curvePanel.addEventListener("toggle", paintChart);
new ResizeObserver(() => {
  const previousWidth = map.width;
  warehouseMap?.resize(map);
  if (previousWidth !== map.width) floorLayers.clear();
  paintCurrentMap();
}).observe(map);

Promise.all([request("warehouse"), request("hyperparameters")]).then(([data, schema]) => {
  world = data;
  warehouseMap = new WarehouseMap(data);
  warehouseMap.resize(map);
  for (const key of document.querySelectorAll("[data-map-key]")) warehouseMap.drawLegend(key);
  hyperparameterSchema = schema;
  for (const [layout, floor] of Object.entries(world.floor_plans)) {
    byId("preview-floor").add(new Option(floor.name, layout));
    byId("evaluation-floor").add(new Option(
      floor.held_out ? `${floor.name} (held out)` : floor.name, layout, floor.held_out, floor.held_out,
    ));
  }
  updateEnvironmentSettings();
  byId("reward-settings").hidden = false;
  byId("advanced-settings").hidden = false;
  status = "Ready";
  previewWarehouse();
  refreshRunSummary();
  refreshMetrics();
  refreshControls();
}).catch((error) => {
  status = "Disconnected";
  refreshControls();
  const recovery = window.warehouseRequest ? "Check your connection and reload the page." : "Reload the page after starting the local Python server.";
  showError(`Could not load the warehouse. ${recovery} ${error.message}`);
});
