"use strict";

class EpisodeGrid {
  constructor({ paint, inspect, describe, setLabel, motion }) {
    this.paint = paint;
    this.inspect = inspect;
    this.describe = describe;
    this.setLabel = setLabel;
    this.motion = motion;
    this.heading = document.getElementById("route-map-title");
    this.mapHeading = document.getElementById("route-map-heading");
    this.mapRange = document.getElementById("route-map-range");
    this.mapStatus = document.getElementById("route-map-status");
    this.mapGroup = document.getElementById("route-map-group");
    this.traceHeading = document.getElementById("trace-heading");
    this.panel = this.mapGroup.closest(".floor-panel");
    this.range = document.getElementById("monitor-range");
    this.status = document.getElementById("monitor-status");
    this.setupLink = document.getElementById("monitor-setup-link");
    this.progress = document.getElementById("monitor-progress");
    this.control = document.getElementById("monitor-play");
    this.view = document.getElementById("monitor-view");
    this.table = document.getElementById("monitor-table");
    this.rows = document.getElementById("monitor-rows");
    this.rowTemplate = document.getElementById("monitor-row");
    this.jump = document.getElementById("monitor-latest");
    this.jump.addEventListener("click", () => {
      this.table.focus({ preventScroll: true });
      this.followHistory = true;
      this.scrollHistory();
    });
    this.table.addEventListener("scroll", () => {
      if (!this.table.clientHeight) return;
      this.followHistory = this.table.scrollHeight - this.table.scrollTop - this.table.clientHeight <= 2;
      this.jump.hidden = this.followHistory;
    });
    new ResizeObserver(() => this.scrollHistory()).observe(this.table);
    this.cards = document.getElementById("monitor-cards");
    this.template = document.getElementById("monitor-card");
    this.tiles = [];
    this.visible = false;
    this.showMaps = false;
    this.control.addEventListener("click", () => this.toggle());
    this.motion.addEventListener("change", () => {
      if (!this.group) return;
      if (this.motion.matches) this.draw(1);
      else if (this.live) this.draw(0);
      this.syncPlayback();
      this.refresh();
    });
    document.addEventListener("visibilitychange", () => this.syncPlayback());
    new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      this.syncPlayback();
    }).observe(this.cards);
  }

  reset(total) {
    this.stop();
    this.total = total;
    this.batchSize = Number(document.getElementById("monitor-batch").value);
    this.interval = Number(document.getElementById("monitor-interval").value);
    this.limit = Number(document.getElementById("monitor-limit").value);
    this.live = true;
    this.complete = false;
    this.group = null;
    this.latest = null;
    this.selected = null;
    this.showMaps = false;
    this.samples = [];
    this.trained = 0;
    this.batchStart = 0;
    this.startedAt = performance.now();
    this.pausedAt = null;
    this.progress.value = 0;
    this.rows.replaceChildren();
    this.table.hidden = true;
    this.jump.hidden = true;
    this.followHistory = true;
    this.range.textContent = "All training episodes";
    this.refresh();
  }

  scrollHistory() {
    if (this.followHistory && this.table.clientHeight) {
      this.table.scrollTop = this.table.scrollHeight;
      this.jump.hidden = true;
    }
  }

  fillResult(item, label) {
    const outcome = item.querySelector(".monitor-outcome");
    this.setLabel(outcome, label.outcome, label.icon);
    outcome.dataset.tone = label.tone;
    const context = item.querySelector(".monitor-context");
    context.textContent = label.context;
    context.hidden = !label.context;
    for (const metric of item.querySelectorAll("[data-metric]")) {
      metric.textContent = label.metrics[metric.dataset.metric];
    }
  }

  appendResults(episodes) {
    if (!episodes.length) return;
    const batch = document.createDocumentFragment();
    for (const episode of episodes) {
      const row = this.rowTemplate.content.firstElementChild.cloneNode(true);
      const label = this.describe(episode);
      row.cells[0].textContent = label.title;
      this.fillResult(row, label);
      batch.append(row);
    }
    this.rows.append(batch);
    this.table.hidden = false;
    this.trained = episodes.at(-1).episode;
    this.range.textContent = `Episodes 1–${this.trained.toLocaleString()}`;
    this.scrollHistory();
  }

  setTrainingPaused(paused) {
    if (paused && this.pausedAt === null) {
      this.pausedAt = performance.now();
    } else if (!paused && this.pausedAt != null) {
      this.startedAt += performance.now() - this.pausedAt;
      this.pausedAt = null;
    }
    if (this.total) {
      this.syncPlayback();
      this.refresh();
    }
  }

  record(episode, frames, complete) {
    const now = performance.now();
    this.complete = complete;
    const end = Math.min(this.total, this.batchStart + this.batchSize);
    const boundary = this.trained === end;
    if (boundary || (this.trained - this.batchStart) % this.interval === 0) {
      this.samples.push({ episode, frames });
    }

    if (!boundary) {
      this.refresh();
      return;
    }

    const samples = [...(this.latest?.samples ?? []), ...this.samples].slice(-this.limit);
    this.latest = {
      samples,
      ticks: Math.max(...samples.map(({ frames }) => frames.length - 1)),
      duration: Math.max(350, (this.pausedAt ?? now) - this.startedAt),
    };
    this.samples = [];
    this.batchStart = end;
    this.startedAt = now;
    if (this.pausedAt !== null) this.pausedAt = now;

    if (this.live || !this.group) {
      this.showLatest();
    } else {
      this.refresh();
    }
  }

  showLatest() {
    this.stop();
    if (!this.latest) return;
    this.group = this.latest;
    const { samples } = this.group;
    const firstSample = samples[0].episode.episode.toLocaleString();
    const lastSample = samples.at(-1).episode.episode.toLocaleString();
    this.mapRange.textContent = samples.length === 1 ? `1 sampled episode · ${lastSample}`
      : `${samples.length} sampled episodes · ${firstSample}–${lastSample}`;
    this.cards.style.setProperty("--map-count", samples.length);
    for (const tile of this.tiles) {
      if (tile.row) {
        tile.row.onclick = null;
        tile.row.cells[0].textContent = tile.rowButton.textContent;
        tile.row = null;
      }
    }
    samples.forEach((sample, index) => {
      const tile = this.tiles[index] ?? this.addTile();
      const label = this.describe(sample.episode);
      tile.sample = sample;
      tile.position = -1;
      tile.button.hidden = false;
      tile.button.querySelector(".monitor-episode").textContent = label.title;
      this.fillResult(tile.button, label);
      tile.row = this.rows.rows[sample.episode.episode - 1];
      tile.rowButton.textContent = label.title;
      tile.row.cells[0].replaceChildren(tile.rowButton);
      tile.row.onclick = () => tile.inspect(false);
      const { steps, return: reward } = label.metrics;
      const description = [label.title, label.outcome, `Return ${reward}`, `Steps ${steps}`, label.context]
        .filter(Boolean).join(", ");
      tile.rowButton.setAttribute("aria-label", `Inspect ${description}`);
      tile.button.setAttribute("aria-label", `Replay ${description}`);
    });
    for (const tile of this.tiles.slice(this.group.samples.length)) {
      tile.sample = null;
      tile.button.hidden = true;
    }
    this.updateSelection();
    this.draw(this.live && !this.motion.matches ? 0 : 1);
    this.syncPlayback();
    this.refresh();
  }

  addTile() {
    const button = this.template.content.firstElementChild.cloneNode(true);
    const rowButton = document.createElement("button");
    rowButton.type = "button";
    rowButton.className = "monitor-row-button";
    const canvas = button.querySelector("canvas");
    const tile = { button, rowButton, context: canvas.getContext("2d") };
    this.tiles.push(tile);
    this.cards.append(button);
    tile.inspect = (fromMap) => {
      this.selected = tile.sample;
      this.live = false;
      this.updateSelection();
      this.syncPlayback();
      this.refresh();
      this.inspect(tile.sample, fromMap);
    };
    button.addEventListener("click", () => tile.inspect(true));
    return tile;
  }

  updateSelection() {
    for (const tile of this.tiles) {
      const selected = Boolean(this.selected && this.selected === tile.sample);
      tile.button.setAttribute("aria-pressed", selected);
      tile.rowButton.setAttribute("aria-pressed", selected);
    }
  }

  clearSelection() {
    if (!this.selected) return;
    this.selected = null;
    this.updateSelection();
    this.refresh();
  }

  selectionButton() {
    const tile = this.tiles.find((item) => this.selected && item.sample === this.selected);
    return tile?.button ?? this.heading;
  }

  setMapView(showMaps) {
    if (this.showMaps === showMaps) return;
    this.showMaps = showMaps;
    this.refresh();
    this.draw(this.position);
    this.syncPlayback();
  }

  draw(position) {
    this.position = position;
    this.progress.value = position;
    if (!this.showMaps) return;
    for (const tile of this.tiles) {
      if (tile.button.hidden) continue;
      const tick = Math.min(tile.sample.frames.length - 1, position * this.group.ticks);
      if (tile.position === tick) continue;
      tile.position = tick;
      this.paint(tile.context, tile.sample.frames, tick);
    }
  }

  syncPlayback() {
    if (!this.isWatching() || !this.visible || document.hidden || this.pausedAt !== null) {
      this.stop();
      return;
    }
    if (this.frame) return;
    const { duration } = this.group;
    let start;
    const render = (now) => {
      start ??= now - (this.position === 1 ? 0 : this.position * duration);
      const position = Math.min(1, (now - start) / duration);
      this.draw(position);
      if (position === 1 && this.complete) {
        this.frame = 0;
        this.refresh();
      } else {
        if (position === 1) start = undefined;
        this.frame = requestAnimationFrame(render);
      }
    };
    this.frame = requestAnimationFrame(render);
  }

  stop() {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
  }

  isWatching() {
    return this.group && this.showMaps && this.live && !this.motion.matches && (!this.complete || this.position < 1);
  }

  toggle() {
    if (this.isWatching()) {
      this.live = false;
    } else {
      this.live = true;
      if (this.group !== this.latest || (this.complete && this.position === 1)) {
        this.showLatest();
        return;
      }
    }
    this.syncPlayback();
    this.refresh();
  }

  refresh() {
    const hasGroup = Boolean(this.group);
    const showingMaps = hasGroup && this.showMaps;
    const latestAvailable = hasGroup && this.group !== this.latest;
    this.view.hidden = !hasGroup;
    const viewLabel = showingMaps ? "Latest episode" : this.selected ? "Back to route maps" : "Route maps";
    this.setLabel(this.view, viewLabel, showingMaps ? "latest" : "grid");
    this.mapGroup.hidden = !showingMaps;
    this.mapHeading.hidden = !showingMaps;
    this.traceHeading.hidden = showingMaps;
    this.panel.setAttribute("aria-labelledby", showingMaps ? "route-map-title" : "floor-heading");
    this.setupLink.hidden = this.trained > 0 || this.pausedAt === null;
    const training = `Trained ${this.trained.toLocaleString()} of ${this.total.toLocaleString()} episodes`;
    this.status.textContent = `${training}${this.pausedAt !== null ? " · Training paused" : ""}`;
    if (!hasGroup) return;

    const watching = this.isWatching();
    this.control.disabled = this.motion.matches && !latestAvailable;
    let action = "Pause grid";
    if (this.motion.matches) action = latestAvailable ? "Show latest group" : "Autoplay off";
    else if (!watching && !this.complete) action = "Follow training";
    else if (!watching) action = latestAvailable ? "Show latest group" : "Replay group";
    const icon = action === "Autoplay off" || watching ? "pause"
      : action === "Replay group" ? "replay" : action === "Show latest group" ? "latest" : "play";
    this.setLabel(this.control, action, icon);

    let playback = "Playing recorded episodes";
    if (this.motion.matches) playback = "Showing final positions";
    else if (!this.live) playback = "Grid paused";
    else if (this.complete) playback = this.position < 1 ? "Playing final group" : "Playback complete";
    else if (this.pausedAt !== null) playback = "Training paused";
    this.mapStatus.textContent = `${training} · ${playback}`;
  }
}
