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
const previewFrames = new WeakSet();
const chart = byId("chart");
const curvePanel = byId("curve-panel");
const curveStatus = byId("curve-status");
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
const feedbackDuration = 440;
const history = [];
const averages = [];
let savedRunComparison;
let rerunSettingsMatch = false;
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
const usesChargeBands = (environment, algorithm) => hasBattery(environment) && algorithm !== "dqn";
const usesLocalPeerState = (environment, algorithm) => hasShift(environment) && ["q_learning", "sarsa"].includes(algorithm);
const usesCompactObservation = (environment) => hasLayouts(environment) || hasSharedAisles(environment)
  || environment === "two_learning_robots";
const usesOperationsPanels = (environment) => hasPacking(environment) || environment === "two_learning_robots";
const usesGeneratedFloors = (protocol) => ["generated", "generated_offset"].includes(protocol);
const usesVariedCharge = (environment) => hasBattery(environment) || environment === "two_learning_robots";
const usesIndividualRewards = (environment, algorithm) => environment === "two_learning_robots"
  || usesLocalPeerState(environment, algorithm);
const usesSarsaUpdateSteps = (environment, algorithm) => hasShift(environment) && algorithm === "sarsa";
const previewBattery = (protocol) => protocol === "low" ? "low" : "full";
const selectedBatteryProtocols = new Map();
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
const episodeGrid = new EpisodeGrid({
  paint: paintGridTrace,
  inspect: inspectGridTrace,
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
let studyEvaluation;
let total = byId("episodes").valueAsNumber;
let status = "Loading";
let pending = false;
let trainingTimer;
let trace = [];
let cumulativeRewards = [];
let traceMode = "episode";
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
  if (layout && world.generated_floors?.[layout]) return world.generated_floors[layout];
  return {
    name: "Original",
    cells: world.layout,
    charger: world.start,
    dock: world.dock,
    packing_station: world.packing_station,
    pick_bays: world.pick_bays,
  };
}

function runArchive(name, replay, provenance, policy, replayConfig) {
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
    study_panel: studyEvaluation?.evaluation.panel,
    summary: {
      episodes: history.length,
      successes,
      completion_rate: history.length ? successes / history.length : 0,
      mean_return: history.length ? totalReturn / history.length : 0,
      last_episode: history.at(-1),
    },
    history,
    policy,
    replay: {
      result: replay.result,
      evaluation: replay.evaluation,
      reference: replay.reference,
      frames: replay.frames,
      seen_in_training: replay.seen_in_training,
      policy_mode: replayConfig.policy_mode ?? "greedy",
      fleet_case: replayConfig.fleet_case,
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
  setRunSaveStatus("Saving the trained policy and its results…");
  try {
    const replayConfig = configuredReplayPayload();
    const [replay, provenance, policy] = await Promise.all([
      request("replay", replayConfig),
      runLibraryRequest("/provenance.json"),
      request("checkpoint", { run_id: runId }),
    ]);
    const saved = await runLibraryRequest("/api/runs", { archive: runArchive(name, replay, provenance, policy, replayConfig) });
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

function showSarsaSettings(environment, algorithm) {
  const available = usesSarsaUpdateSteps(environment, algorithm);
  byId("sarsa-values-setting").hidden = !available;
  byId("sarsa-values").disabled = !available;
  const multiStep = available && byId("sarsa-values").value !== "factored";
  byId("sarsa-update-setting").hidden = !multiStep;
  byId("sarsa-update-steps").disabled = !multiStep;
  const checkpoint = available && !multiStep;
  byId("v7-checkpoint-setting").hidden = !checkpoint;
  byId("v7-checkpoint").disabled = !checkpoint;
}

byId("sarsa-values").addEventListener("change", () => {
  showSarsaSettings(byId("environment").value, byId("algorithm").value);
});

function showLayoutCheckpoint(environment) {
  const enabled = hasLayouts(environment) && usesGeneratedFloors(byId("layout-training").value);
  byId("layout-checkpoint-setting").hidden = !enabled;
  byId("layout-checkpoint").disabled = !enabled;
}

byId("layout-training").addEventListener("change", () => {
  if (usesGeneratedFloors(byId("layout-training").value)) byId("compact-observation").value = "compact";
  showLayoutCheckpoint(byId("environment").value);
});

function showHyperparameters() {
  const algorithm = byId("algorithm").value;
  const environment = byId("environment").value;
  const chargeBands = usesChargeBands(environment, algorithm);
  byId("charge-bucket-setting").hidden = !chargeBands;
  byId("charge-bucket").disabled = !chargeBands;
  const compact = usesCompactObservation(environment);
  byId("compact-observation-setting").hidden = !compact;
  byId("compact-observation").disabled = !compact;
  showLayoutCheckpoint(environment);
  byId("layout-ppo-setting").hidden = !hasLayouts(environment) || algorithm !== "ppo";
  byId("local-peer-setting").hidden = !usesLocalPeerState(environment, algorithm);
  byId("reward-assignment-setting").hidden = !usesIndividualRewards(environment, algorithm);
  byId("fleet-checkpoint-setting").hidden = environment !== "two_learning_robots";
  showSarsaSettings(environment, algorithm);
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
  if (environment !== "navigation") {
    terms.push(["pickup_reward", "Correct pickup reward", "Once when an AMR picks up the assigned item."]);
  }
  if (!["navigation", "stocked_racks", "charging_dock"].includes(environment)) {
    terms.push(["packing_reward", "Packing completion reward", "Once when the order finishes packing."]);
  }
  if (shift) {
    terms.push(["queue_reward", "Packing queue arrival reward", "Once when a picked order joins the packing queue."]);
    terms.push(["return_reward", "Return to charger reward", "Once when an AMR returns after staging an order."]);
  }
  if (hasBattery(environment) || fleet) {
    terms.push(["charge_reward", "Battery recharge reward", "Per unit of battery charge actually restored."]);
  }
  if (hasBattery(environment) || environment === "two_learning_robots") {
    terms.push(["top_up_reward", "Battery top-up reward", "Per unit above the highest charge previously reached in the episode."]);
  }
  const edits = rewardWeightEdits.get(environment) ?? {};
  rewardWeightEdits.set(environment, edits);
  const fields = terms.map(([name, label, description]) => ({
    name, label, description, min, max, default: defaults[environment][name],
  }));
  showNumericFields(rewardWeightFields, "reward-weight", fields, edits);
}

function updateEnvironmentNote(environment) {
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
  note.textContent = environmentNotes[environment] ?? "";
}

function updateEnvironmentSettings() {
  const environment = byId("environment").value;
  const charging = hasBattery(environment);
  const layouts = hasLayouts(environment);
  const shared = hasSharedAisles(environment);
  const defaultAlgorithm = layouts || shared ? "dqn" : "q_learning";
  byId("algorithm").value = selectedAlgorithms.get(environment) ?? defaultAlgorithm;
  const protocol = byId("battery-protocol");
  protocol.querySelector('option[value="mixed"]').disabled = !charging;
  protocol.querySelector('option[value="varied"]').disabled = !usesVariedCharge(environment);
  protocol.querySelector('option[value="varied_low"]').disabled = !layouts;
  protocol.value = selectedBatteryProtocols.get(environment) ?? "full";
  if (usesBatteryProtocol(environment)) byId("charge-preview").value = previewBattery(protocol.value);
  updateEnvironmentNote(environment);
  byId("layout-training-setting").hidden = !layouts;
  byId("battery-protocol-setting").hidden = !usesBatteryProtocol(environment);
  byId("shift-charge-setting").hidden = !hasShift(environment);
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
  byId("load-study-config").disabled = settings.disabled;
  byId("study-evaluation").hidden = status !== "Complete";
  byId("evaluate-study").disabled = pending || status !== "Complete";
  byId("export-study").disabled = pending || !studyEvaluation;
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
  curveStatus.hidden = !runId;
  if (runId) {
    const label = `${status} · ${number(history.length, 0)} / ${number(total, 0)} episodes`;
    if (curveStatus.textContent !== label) curveStatus.textContent = label;
  }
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
    config.compact_observation, config.individual_rewards, config.select_fleet_checkpoint,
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

function floorPlan(layout) {
  return warehouseMap.floorPlan(layout);
}

function paintMap(targetTick, fraction = 1, feedbackProgress = 1) {
  if (!warehouseMap || !trace.length) return;
  const routeMode = traceMode === "preview" && !previewFrames.has(trace) ? "episode" : traceMode;
  warehouseMap.draw(mapContext, trace, targetTick - 1 + fraction, routeMode, false, feedbackProgress);
}

function paintGridTrace(context, frames, position) {
  warehouseMap.draw(context, frames, position, "episode", true);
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
  let episodeLimit = 50;
  while (episodeLimit < history.length) episodeLimit *= 2;
  episodeLimit = Math.min(episodeLimit, total);
  const coordinates = (episode, reward) => [
    left + (right - left) * episode / episodeLimit,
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
  context.fillText(number(episodeLimit, 0), right, bottom + fontSize);
  context.textAlign = "center";
  const middleEpisode = Math.floor(episodeLimit / 2);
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
  const [latestX, latestY] = coordinates(history.at(-1).episode, averages.at(-1));
  context.beginPath();
  context.arc(latestX, latestY, 3, 0, Math.PI * 2);
  context.fillStyle = context.strokeStyle;
  context.fill();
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

function setSavedRunComparison(record, href, simulatorStatus) {
  const { archive } = record;
  const { seed, ...settings } = collectTrainingSettings();
  const metrics = summarizeTrainingWindow(archive.history);
  savedRunComparison = {
    seed, settings, simulatorStatus, metrics, count: archive.history.length,
  };
  const link = byId("saved-comparison-link");
  link.href = href;
  link.textContent = `Review ${record.name ?? archive.name ?? "saved run"}`;
  byId("compare-completion-label").textContent = trainingCompletionLabel(settings.environment);
  byId("compare-saved-count").textContent = number(savedRunComparison.count, 0);
  byId("compare-saved-return").textContent = formatTrainingReturn(metrics.meanReturn);
  byId("compare-saved-completion").textContent = formatTrainingCompletion(metrics.completion);
  byId("saved-comparison-status").textContent = `Saved seed ${seed}. ${simulatorStatus}. Start training to compare results.`;
  byId("saved-comparison").hidden = false;
}

function setRerunComparison(config) {
  if (!savedRunComparison) return;
  const { seed, ...settings } = config;
  rerunSettingsMatch = JSON.stringify(settings) === JSON.stringify(savedRunComparison.settings);
  const seedStatus = seed === savedRunComparison.seed
    ? `Same seed (${seed})`
    : `Different seeds (saved ${savedRunComparison.seed}, rerun ${seed})`;
  const settingsStatus = rerunSettingsMatch ? "Training settings match" : "Training settings changed";
  byId("saved-comparison-status").textContent = `${settingsStatus}. ${seedStatus}. ${savedRunComparison.simulatorStatus}.`;
}

function refreshSavedRunComparison(recent) {
  if (!savedRunComparison || !runConfig || !history.length) {
    for (const id of ["compare-rerun-count", "compare-rerun-return", "compare-rerun-completion",
      "compare-return-change", "compare-completion-change"]) byId(id).textContent = "—";
    return;
  }
  const { count: savedCount, metrics: baseline, settings } = savedRunComparison;
  const count = Math.min(history.length, savedCount);
  const rerun = count === history.length ? recent : summarizeTrainingWindow(history, count);
  const sameEnvironment = runConfig.environment === settings.environment;
  const aligned = rerunSettingsMatch && count === savedCount && count > 0;
  const returnChange = aligned && baseline.meanReturn != null ? rerun.meanReturn - baseline.meanReturn : null;
  const completionChange = aligned && rerun.completion != null && baseline.completion != null
    ? 100 * (rerun.completion - baseline.completion) : null;
  byId("compare-rerun-count").textContent = number(count, 0);
  byId("compare-rerun-return").textContent = formatTrainingReturn(sameEnvironment ? rerun.meanReturn : null);
  byId("compare-rerun-completion").textContent = formatTrainingCompletion(sameEnvironment ? rerun.completion : null);
  byId("compare-return-change").textContent = formatTrainingReturn(returnChange);
  byId("compare-completion-change").textContent = completionChange == null ? "—" : `${formatTrainingReturn(completionChange)} pp`;
}

function refreshMetrics() {
  const count = history.length;
  const latest = history.at(-1);
  const recent = summarizeTrainingWindow(history);
  byId("completion-label").textContent = trainingCompletionLabel(runConfig?.environment);
  byId("completion-window").textContent = trainingWindowLabel(recent.count);
  byId("return-window").textContent = trainingWindowLabel(recent.count);
  const target = document.createElement("small");
  target.textContent = `/ ${number(total, 0)}`;
  byId("episode-stat").replaceChildren(`${number(count, 0)} `, target);
  byId("success-stat").textContent = formatTrainingCompletion(recent.completion);
  byId("reward-stat").textContent = formatTrainingReturn(recent.meanReturn);
  if (savedRunComparison) refreshSavedRunComparison(recent);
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
    const shiftTerm = output.closest("[data-shift-reward]");
    if (shiftTerm) shiftTerm.hidden = !frame.shift;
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
  const cargo = frame.order || frame.charge != null || frame.fleet ? ""
    : frame.delivery_tick == null ? " Carrying the parcel." : " Parcel at the dock.";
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
  episodeGrid.setMapView(false);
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
  tick = 0;
  stepProgress = 0;
  traceDuration = duration;
  scrub.max = frames.length - 1;
  scrub.disabled = frames.length < 2;
  play.disabled = frames.length < 2;
  byId("trace-title").textContent = label;
  const firstFrame = frames[0];
  const fleet = Boolean(firstFrame.fleet);
  byId("map-key-parcel").hidden = fleet || Boolean(firstFrame.order);
  byId("map-key-home").hidden = fleet || firstFrame.charge != null;
  byId("map-key-dock-label").textContent = fleet || firstFrame.pack_tick !== undefined ? "Outbound staging" : "Delivery dock";
  byId("map-key-return").hidden = fleet || mode === "reference" || !frames.some((frame) =>
    frame.delivery_tick != null && frame.tick > frame.delivery_tick);
  byId("map-key-outbound").hidden = fleet || mode === "reference";
  byId("map-key-reference").hidden = fleet || mode !== "reference";
  byId("map-key-preview").hidden = fleet || mode !== "preview" || !previewFrames.has(frames);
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

function inspectGridTrace({ episode, frames }, fromMap) {
  following = false;
  queuedTrace = null;
  setTrace(frames, trainingTraceLabel(episode), false, 270, "grid", episode);
  refreshCurveSelection();
  const fromSheet = analysisSheet.open;
  if (fromSheet) closeAnalysis();
  const heading = byId("floor-heading");
  if (fromMap || fromSheet) heading.focus({ preventScroll: true });
  heading.scrollIntoView({ block: mobileLayout.matches ? "start" : "nearest" });
}

function openRouteMaps(focusTarget) {
  following = false;
  queuedTrace = null;
  stopPlayback();
  episodeGrid.clearSelection();
  refreshCurveSelection();
  episodeGrid.setMapView(true);
  focusTarget?.focus();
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
    const firstResults = !history.length && result.episodes.length > 0;
    for (const episode of result.episodes) {
      history.push(episode);
      averages.push(summarizeTrainingWindow(history).meanReturn);
    }
    episodeGrid.appendResults(result.episodes);
    if (result.frames) {
      const latest = history.at(-1);
      latestTrace = { frames: result.frames, label: trainingTraceLabel(latest), result: latest };
      const waitingForFirstGroup = !episodeGrid.group;
      episodeGrid.record(latest, result.frames, result.complete);
      if (following && waitingForFirstGroup && episodeGrid.group) {
        const traceHasFocus = document.activeElement.closest(".floor");
        openRouteMaps(traceHasFocus ? byId("route-map-title") : null);
      } else if (following && !playing) {
        setTrace(latestTrace.frames, latestTrace.label, !motion.matches, 110, "episode", latest);
      } else if (following) {
        queuedTrace = latestTrace;
      }
    }
    if (result.episodes.length) clearEvaluation();
    if (result.complete) status = "Complete";
    if (firstResults) curvePanel.open = true;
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
    const availableAlgorithms = new Set(Array.from(byId("algorithm").options, (option) => option.value));
    for (let index = 0; index < localStorage.length; index++) {
      const key = localStorage.key(index);
      if (!key?.startsWith(prefix)) continue;
      try {
        const { name, values } = JSON.parse(localStorage.getItem(key));
        if (typeof name === "string" && values && typeof values === "object") {
          if (Object.hasOwn(values, "algorithm") && !availableAlgorithms.has(values.algorithm)) continue;
          if (Object.hasOwn(values, "warm-start")) {
            delete values["warm-start"];
            localStorage.setItem(key, JSON.stringify({ name, values }));
          }
          options.push(new Option(name, key));
        }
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

function collectTrainingSettings() {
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
  if (usesChargeBands(config.environment, config.algorithm) && byId("charge-bucket").valueAsNumber) {
    config.charge_bucket = byId("charge-bucket").valueAsNumber;
  }
  if (usesCompactObservation(config.environment) && byId("compact-observation").value === "compact") {
    config.compact_observation = true;
  }
  if (usesGeneratedFloors(config.layout_training) && byId("layout-checkpoint").value === "development") {
    config.select_layout_checkpoint = true;
  }
  if (hasLayouts(config.environment) && config.algorithm === "ppo" && byId("layout-ppo").value === "factored") {
    config.factored_layout_ppo = true;
  }
  if (usesLocalPeerState(config.environment, config.algorithm) && byId("local-peer-state").value === "adjacent") {
    config.local_peer_state = true;
  }
  if (usesIndividualRewards(config.environment, config.algorithm) && byId("reward-assignment").value === "individual") {
    config.individual_rewards = true;
  }
  if (config.environment === "two_learning_robots" && byId("fleet-checkpoint").value === "development") {
    config.select_fleet_checkpoint = true;
  }
  if (hasShift(config.environment) && byId("shift-charge").value === "varied") config.varied_shift_charge = true;
  if (usesSarsaUpdateSteps(config.environment, config.algorithm)) {
    if (byId("sarsa-values").value === "factored") {
      config.factored_sarsa = true;
      if (byId("v7-checkpoint").value === "development") config.select_v7_checkpoint = true;
    }
    else if (byId("sarsa-update-steps").valueAsNumber !== 1) {
      config.sarsa_update_steps = byId("sarsa-update-steps").valueAsNumber;
    }
  }
  return config;
}

async function loadStudySettings(json, { fromSavedRun = false } = {}) {
  const feedback = byId("study-config-status");
  try {
    const input = JSON.parse(json);
    const config = input?.config ?? input;
    if (!config || typeof config !== "object" || Array.isArray(config)) {
      throw new Error("Use a training configuration object.");
    }
    const environment = byId("environment");
    const algorithm = byId("algorithm");
    const panel = byId("study-panel");
    const studyPanel = input.evaluation?.panel;
    if (!Array.from(environment.options).some((option) => option.value === config.environment)
      || !Array.from(algorithm.options).some((option) => option.value === config.algorithm)
      || (Object.hasOwn(config, "training_protocol") && config.training_protocol !== "scratch")
      || (Object.hasOwn(config, "round_trip") && config.round_trip !== false)
      || !Number.isInteger(config.seed) || !Number.isInteger(config.episodes)) {
      throw new Error("Use a supported scratch training configuration with a seed and episode count.");
    }
    const hyperparameters = hyperparameterFieldsFor(config.environment, config.algorithm);
    const supported = new Set([
      "environment", "algorithm", "seed", "episodes", "reward_weights", "round_trip", "training_protocol",
      ...hyperparameters.map(({ name }) => name),
    ]);
    if (hasLayouts(config.environment)) {
      supported.add("layout_training");
      supported.add("select_layout_checkpoint");
      if (config.algorithm === "ppo") supported.add("factored_layout_ppo");
    }
    if (hasShift(config.environment)) supported.add("varied_shift_charge");
    if (usesSarsaUpdateSteps(config.environment, config.algorithm)) {
      supported.add("sarsa_update_steps");
      supported.add("factored_sarsa");
      supported.add("select_v7_checkpoint");
    }
    if (usesBatteryProtocol(config.environment)) supported.add("battery_protocol");
    if (usesChargeBands(config.environment, config.algorithm)) supported.add("charge_bucket");
    if (usesCompactObservation(config.environment)) supported.add("compact_observation");
    if (usesLocalPeerState(config.environment, config.algorithm)) supported.add("local_peer_state");
    if (usesIndividualRewards(config.environment, config.algorithm)) supported.add("individual_rewards");
    if (config.environment === "two_learning_robots") supported.add("select_fleet_checkpoint");
    if (hasBattery(config.environment) || hasFleet(config.environment)) supported.add("battery_capacity");
    const unknown = Object.keys(config).filter((name) => !supported.has(name));
    if (unknown.length) throw new Error(`Unsupported training settings: ${unknown.join(", ")}.`);
    for (const [name, selector] of [["layout_training", "layout-training"], ["battery_protocol", "battery-protocol"]]) {
      if (Object.hasOwn(config, name) && !Array.from(byId(selector).options).some((option) => option.value === config[name])) {
        throw new Error(`Invalid value for ${name}.`);
      }
    }
    if (config.battery_protocol === "mixed" && !hasBattery(config.environment)
      || config.battery_protocol === "varied" && !usesVariedCharge(config.environment)
      || config.battery_protocol === "varied_low" && !hasLayouts(config.environment)) {
      throw new Error("This starting-charge protocol is unavailable in this environment.");
    }
    if (Object.hasOwn(config, "charge_bucket") && (!Number.isInteger(config.charge_bucket)
      || config.charge_bucket < 0 || config.charge_bucket > world.charge_bucket_max)) {
      throw new Error("Invalid battery charge band width.");
    }
    if (Object.hasOwn(config, "local_peer_state") && typeof config.local_peer_state !== "boolean") {
      throw new Error("Invalid peer position setting.");
    }
    if (Object.hasOwn(config, "compact_observation") && typeof config.compact_observation !== "boolean") {
      throw new Error("Invalid policy observation setting.");
    }
    if (usesGeneratedFloors(config.layout_training) && !config.compact_observation) {
      throw new Error("Generated training floors require the compact policy observation.");
    }
    if (Object.hasOwn(config, "select_layout_checkpoint") && (typeof config.select_layout_checkpoint !== "boolean"
      || config.select_layout_checkpoint && !usesGeneratedFloors(config.layout_training))) {
      throw new Error("Layout checkpoint selection requires generated training floors.");
    }
    if (Object.hasOwn(config, "factored_layout_ppo") && (typeof config.factored_layout_ppo !== "boolean"
      || config.factored_layout_ppo && !config.compact_observation)) {
      throw new Error("Factored layout preferences require the compact policy observation.");
    }
    if (Object.hasOwn(config, "individual_rewards") && typeof config.individual_rewards !== "boolean") {
      throw new Error("Invalid reward assignment setting.");
    }
    if (Object.hasOwn(config, "select_fleet_checkpoint") && typeof config.select_fleet_checkpoint !== "boolean") {
      throw new Error("Invalid fleet checkpoint setting.");
    }
    if (Object.hasOwn(config, "varied_shift_charge") && typeof config.varied_shift_charge !== "boolean") {
      throw new Error("Invalid training shift starting battery setting.");
    }
    if (Object.hasOwn(config, "sarsa_update_steps") && (!Number.isInteger(config.sarsa_update_steps)
      || config.sarsa_update_steps < 1 || config.sarsa_update_steps > world.sarsa_max_update_steps)) {
      throw new Error("Invalid number of SARSA update steps.");
    }
    if (Object.hasOwn(config, "factored_sarsa") && typeof config.factored_sarsa !== "boolean") {
      throw new Error("Invalid factored action value setting.");
    }
    if (config.factored_sarsa && (config.sarsa_update_steps ?? 1) !== 1) {
      throw new Error("Factored SARSA uses one-step updates.");
    }
    if (Object.hasOwn(config, "select_v7_checkpoint")
      && (typeof config.select_v7_checkpoint !== "boolean" || config.select_v7_checkpoint && !config.factored_sarsa)) {
      throw new Error("Development checkpoint selection requires factored SARSA.");
    }
    if (Object.hasOwn(config, "battery_capacity") && config.battery_capacity !== world.battery_capacity) {
      throw new Error("The configured battery capacity differs from this simulator.");
    }
    const rewardWeights = config.reward_weights;
    if (!rewardWeights || typeof rewardWeights !== "object" || Array.isArray(rewardWeights)) {
      throw new Error("Include the study reward weights.");
    }
    const rewardDefaults = world.reward_settings.defaults[config.environment];
    const unsupportedWeights = Object.keys(rewardWeights).filter((name) => !Object.hasOwn(rewardDefaults, name)
      || (name === "pickup_reward" && config.environment === "navigation" && rewardWeights[name] !== 0)
      || (name === "packing_reward" && ["navigation", "stocked_racks", "charging_dock"].includes(config.environment)
        && rewardWeights[name] !== 0)
      || (name === "charge_reward" && !hasBattery(config.environment) && !hasFleet(config.environment)
        && rewardWeights[name] !== 0)
      || (name === "top_up_reward" && !hasBattery(config.environment) && config.environment !== "two_learning_robots"
        && rewardWeights[name] !== 0));
    if (unsupportedWeights.length) throw new Error(`Unsupported reward weights: ${unsupportedWeights.join(", ")}.`);
    if (studyPanel !== undefined && !Array.from(panel.options).some((option) => option.value === studyPanel)) {
      throw new Error("The study evaluation panel is unavailable.");
    }
    if (studyPanel?.startsWith("charging-") && config.environment !== "charging_dock") {
      throw new Error("The additional charging validation cases are available in V2.");
    }
    if (studyPanel?.startsWith("operations-") && !usesOperationsPanels(config.environment)) {
      throw new Error("The operations study panels are available in V3–V6.");
    }
    if (studyPanel === "traffic-validation" && !hasSharedAisles(config.environment)) {
      throw new Error("The reserved traffic validation cases are available in V5.");
    }
    if (["layout-validation", "offset-transfer"].includes(studyPanel) && !hasLayouts(config.environment)) {
      throw new Error("The reserved layout validation cases are available in V4.");
    }
    let simulatorChanged = false;
    if (input.provenance?.simulator_sha256 !== undefined) {
      const response = await fetch("/provenance.json");
      if (!response.ok) throw new Error("Could not verify the simulator version.");
      const current = await response.json();
      simulatorChanged = input.provenance.simulator_sha256 !== current.simulator_sha256;
      if (simulatorChanged && !fromSavedRun) {
        throw new Error("These settings were recorded with a different simulator version.");
      }
      if (pending || status === "Training") throw new Error("Finish the current training action and try again.");
    }
    environment.value = config.environment;
    environment.dispatchEvent(new Event("change"));
    algorithm.value = config.algorithm;
    algorithm.dispatchEvent(new Event("change"));
    byId("episodes").value = config.episodes;
    byId("seed").value = config.seed;
    byId("charge-bucket").value = config.charge_bucket ?? 0;
    byId("compact-observation").value = config.compact_observation ? "compact" : "standard";
    byId("local-peer-state").value = config.local_peer_state ? "adjacent" : "full";
    byId("reward-assignment").value = config.individual_rewards ? "individual" : "team";
    byId("fleet-checkpoint").value = config.select_fleet_checkpoint ? "development" : "final";
    byId("shift-charge").value = config.varied_shift_charge ? "varied" : "full";
    byId("sarsa-values").value = config.factored_sarsa ? "factored" : "single";
    byId("v7-checkpoint").value = config.select_v7_checkpoint ? "development" : "final";
    byId("sarsa-update-steps").value = config.sarsa_update_steps ?? 1;
    showSarsaSettings(config.environment, config.algorithm);
    if (hasLayouts(config.environment)) {
      byId("layout-training").value = config.layout_training ?? "original";
      byId("layout-checkpoint").value = config.select_layout_checkpoint ? "development" : "final";
      byId("layout-ppo").value = config.factored_layout_ppo ? "factored" : "single";
      showLayoutCheckpoint(config.environment);
    }
    if (usesBatteryProtocol(config.environment)) {
      const battery = byId("battery-protocol");
      battery.value = config.battery_protocol ?? "full";
      battery.dispatchEvent(new Event("change"));
    }
    const loadNumbers = (container, values) => {
      for (const field of container.querySelectorAll("input")) {
        if (!Object.hasOwn(values, field.name)) throw new Error(`The configuration is missing ${field.name}.`);
        field.value = values[field.name];
        if (!field.validity.valid) throw new Error(`Invalid value for ${field.name}.`);
        field.dispatchEvent(new Event("input"));
      }
    };
    loadNumbers(rewardWeightFields, {
      pickup_reward: 0, packing_reward: 0, queue_reward: 0, return_reward: 0, charge_reward: 0, top_up_reward: 0,
      ...rewardWeights,
    });
    const importedParameters = config.algorithm === "ppo" && !hasFleet(config.environment)
      ? { ...Object.fromEntries(hyperparameters.map(({ name, default: value }) => [name, value])), ...config }
      : config;
    loadNumbers(hyperparameterFields, importedParameters);
    if (!byId("episodes").validity.valid || !byId("seed").validity.valid) throw new Error("Check the episode count and seed.");
    if (studyPanel !== undefined) panel.value = studyPanel;
    feedback.textContent = `Loaded the settings for seed ${config.seed}. ${simulatorChanged
      ? "This simulator version differs from the saved run. Training results may differ."
      : "Start training to reproduce this policy."}`;
    refreshRunSummary();
    if (simulatorChanged) return "Simulator version differs";
    return input.provenance?.simulator_sha256 === undefined ? "Saved simulator version unavailable" : "Simulator version matches";
  } catch (error) {
    feedback.textContent = `Could not load study settings. ${error.message}`;
  }
}

byId("load-study-config").addEventListener("click", () => loadStudySettings(byId("study-config").value));

async function loadSavedStudyRun(savedId, isPublic) {
  try {
    if (!/^[a-f0-9]{32}$/.test(savedId)) throw new Error("Open the run again from Saved Runs.");
    const library = isPublic ? "public-runs" : "runs";
    const record = await runLibraryRequest(`/api/${library}/${savedId}`);
    const { archive } = record;
    const configInput = byId("study-config");
    configInput.value = JSON.stringify({
      config: archive.config,
      provenance: archive.provenance,
      evaluation: archive.study_panel ? { panel: archive.study_panel } : undefined,
    }, null, 2);
    const simulatorStatus = await loadStudySettings(configInput.value, { fromSavedRun: true });
    if (simulatorStatus) {
      setSavedRunComparison(record, `/runs.html?${isPublic ? "public" : "run"}=${savedId}`, simulatorStatus);
    }
  } catch (error) {
    const runLabel = isPublic ? "published" : "saved";
    byId("study-config-status").textContent = `Could not load the ${runLabel} run. ${error.message}`;
  }
}

setup.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (pending || status === "Training") return;
  const config = collectTrainingSettings();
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
    setRerunComparison(config);
    const panel = byId("study-panel");
    for (const option of panel.querySelectorAll('option[value^="charging-"]')) {
      option.hidden = runConfig.environment !== "charging_dock";
      if (option.hidden && panel.value === option.value) panel.value = "replication";
    }
    for (const option of panel.querySelectorAll('option[value^="operations-"]')) {
      option.hidden = !usesOperationsPanels(runConfig.environment);
      if (option.hidden && panel.value === option.value) panel.value = "replication";
    }
    const trafficValidation = panel.querySelector('option[value="traffic-validation"]');
    trafficValidation.hidden = !hasSharedAisles(runConfig.environment);
    if (trafficValidation.hidden && panel.value === trafficValidation.value) panel.value = "replication";
    const layoutValidation = panel.querySelector('option[value="layout-validation"]');
    layoutValidation.hidden = !hasLayouts(runConfig.environment);
    if (layoutValidation.hidden && panel.value === layoutValidation.value) panel.value = "replication";
    const offsetTransfer = panel.querySelector('option[value="offset-transfer"]');
    offsetTransfer.hidden = !hasLayouts(runConfig.environment);
    if (offsetTransfer.hidden && panel.value === offsetTransfer.value) panel.value = "replication";
    const shiftDevelopment = panel.querySelector('option[value="shift-development"]');
    shiftDevelopment.hidden = !hasShift(runConfig.environment);
    if (shiftDevelopment.hidden && panel.value === shiftDevelopment.value) panel.value = "replication";
    clearStudyEvaluation();
    tunedEvaluation = undefined;
    renderTuningResults();
    if (hasFleet(config.environment)) configureFleetCases(config.environment);
    history.length = 0;
    averages.length = 0;
    total = config.episodes;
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
  byId("charge-preview").value = previewBattery(protocol);
  if (traceMode === "preview") previewWarehouse();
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

function clearStudyEvaluation() {
  studyEvaluation = undefined;
  byId("study-status").textContent = "";
  byId("export-study").hidden = true;
}

byId("study-panel").addEventListener("change", clearStudyEvaluation);
byId("evaluate-study").addEventListener("click", async () => {
  const panel = byId("study-panel");
  pending = panel.disabled = true;
  clearStudyEvaluation();
  refreshControls();
  const feedback = byId("study-status");
  feedback.textContent = "Evaluating the frozen policy…";
  try {
    const [evaluation, provenance] = await Promise.all([
      request("study-evaluate", { run_id: runId, panel: panel.value }),
      fetch("/provenance.json").then((response) => response.json()),
    ]);
    studyEvaluation = { config: runConfig, provenance, evaluation };
    byId("export-study").hidden = false;
    const checkpoint = evaluation.checkpoint_episode;
    const policy = checkpoint === undefined ? "" : ` using the policy from episode ${checkpoint}`;
    feedback.textContent = `Seed ${evaluation.training_seed} passed ${evaluation.passes} of ${evaluation.trials.length} cases${policy}.`;
  } catch (error) {
    feedback.textContent = error.message;
  } finally {
    pending = panel.disabled = false;
    refreshControls();
  }
});

byId("export-study").addEventListener("click", () => {
  if (!studyEvaluation) return;
  const { phase, panel, training_seed: seed } = studyEvaluation.evaluation;
  downloadFile(JSON.stringify(studyEvaluation, null, 2), "application/json", `warehouse-${phase}-${panel}-seed-${seed}.json`);
});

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
    runConfig.battery_protocol === "varied"
    || firstCharge === runConfig.battery_protocol && secondCharge === runConfig.battery_protocol);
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
    const chargeScope = {
      low: "low-charge", full: "full-charge", mixed: "mixed-charge", varied: "standard high- and low-charge",
      varied_low: "varied high- and mostly low-charge",
    }[runConfig.battery_protocol];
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

function showLatestEpisode() {
  if (!latestTrace) return;
  following = !motion.matches;
  queuedTrace = null;
  setTrace(latestTrace.frames, latestTrace.label, following, 110, "episode", latestTrace.result);
  byId("floor-heading").focus({ preventScroll: true });
}

byId("follow").addEventListener("click", showLatestEpisode);
byId("monitor-view").addEventListener("click", () => {
  if (episodeGrid.showMaps) showLatestEpisode();
  else openRouteMaps(episodeGrid.selectionButton());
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
  const terms = ["Delivery", "Time", "Energy", "Blocked", "Failure", "Pickup", "Packing"];
  if (hasShift(runConfig.environment)) terms.push("Queue", "Return");
  if (hasBattery(runConfig.environment) || hasFleet(runConfig.environment)) terms.push("Charge");
  const { reward_weights: rewardWeights, ...settings } = runConfig;
  const configKeys = [...Object.keys(settings), ...Object.keys(rewardWeights).map((weight) => `weight_${weight}`)];
  const headings = [...fields, ...terms.map((term) => `reward_${term.toLowerCase()}`), ...configKeys];
  const rows = history.map((result) => [
    ...fields.map((field) => result[field]), ...terms.map((term) => result.breakdown[term] ?? 0),
    ...Object.values(settings), ...Object.values(rewardWeights),
  ].join(","));
  downloadFile([headings.join(","), ...rows].join("\r\n"), "text/csv;charset=utf-8",
    `warehouse-${runConfig.algorithm}-seed-${runConfig.seed}.csv`);
});

function downloadFile(content, type, name) {
  const file = new Blob([content], { type });
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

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
  warehouseMap?.resize(map);
  paintCurrentMap();
}).observe(map);

Promise.all([request("warehouse"), request("hyperparameters")]).then(async ([data, schema]) => {
  world = data;
  byId("episodes").max = data.max_episodes;
  byId("charge-bucket").max = data.charge_bucket_max;
  byId("sarsa-update-steps").max = data.sarsa_max_update_steps;
  warehouseMap = new WarehouseMap({
    ...data,
    floor_plans: { ...data.floor_plans, ...data.generated_floors },
  });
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
  const search = new URLSearchParams(location.search);
  const publicId = search.get("reproduce-public");
  const savedId = publicId ?? search.get("reproduce");
  if (savedId !== null) await loadSavedStudyRun(savedId, publicId !== null);
  status = "Ready";
  previewWarehouse();
  refreshRunSummary();
  refreshMetrics();
  refreshControls();
  if (savedId !== null) {
    byId("study-config-section").open = true;
    openConfiguration();
    byId("study-config-status").focus();
  }
}).catch((error) => {
  status = "Disconnected";
  refreshControls();
  const recovery = window.warehouseRequest ? "Check your connection and reload the page." : "Reload the page after starting the local Python server.";
  showError(`Could not load the warehouse. ${recovery} ${error.message}`);
});
