"use strict";

class EpisodeGrid {
  constructor({ paint, inspect, dismiss, describe, setLabel, motion }) {
    this.paint = paint;
    this.inspect = inspect;
    this.dismiss = dismiss;
    this.describe = describe;
    this.setLabel = setLabel;
    this.motion = motion;
    this.heading = document.getElementById("monitor-heading");
    this.range = document.getElementById("monitor-range");
    this.status = document.getElementById("monitor-status");
    this.setupLink = document.getElementById("monitor-setup-link");
    this.progress = document.getElementById("monitor-progress");
    this.control = document.getElementById("monitor-play");
    this.view = document.getElementById("monitor-view");
    this.table = document.getElementById("monitor-table");
    this.rows = document.getElementById("monitor-rows");
    this.rowTemplate = document.getElementById("monitor-row");
    this.cards = document.getElementById("monitor-cards");
    this.template = document.getElementById("monitor-card");
    this.tiles = [];
    this.visible = false;
    this.showMaps = false;
    this.control.addEventListener("click", () => this.toggle());
    this.view.addEventListener("click", () => {
      this.showMaps = !this.showMaps;
      this.refresh();
      this.draw(this.position);
      this.syncPlayback();
    });
    this.motion.addEventListener("change", () => {
      if (this.selected) {
        if (this.motion.matches) this.draw(1);
        this.refresh();
        return;
      }
      this.live = !this.motion.matches;
      this.showLatest();
    });
    document.addEventListener("visibilitychange", () => this.syncPlayback());
    new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      this.syncPlayback();
    }).observe(this.cards.closest(".episode-monitor"));
  }

  reset(total) {
    this.stop();
    this.total = total;
    this.batchSize = Number(document.getElementById("monitor-batch").value);
    this.interval = Number(document.getElementById("monitor-interval").value);
    this.limit = Number(document.getElementById("monitor-limit").value);
    this.live = !this.motion.matches;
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
    this.range.textContent = `First group at episode ${Math.min(total, this.batchSize).toLocaleString()}`;
    this.refresh();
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
    this.trained = episode.episode;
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

    const count = Math.min(this.limit, this.samples.length);
    const samples = Array.from({ length: count }, (_, index) =>
      this.samples[Math.ceil((index + 1) * this.samples.length / count) - 1]);
    this.latest = {
      start: this.batchStart + 1,
      end,
      samples,
      ticks: Math.max(...samples.map(({ frames }) => frames.length - 1)),
      duration: Math.max(350, (this.pausedAt ?? now) - this.startedAt),
    };
    this.samples = [];
    this.batchStart = end;
    this.startedAt = now;
    if (this.pausedAt !== null) this.pausedAt = now;

    if (this.live || !this.group || (this.motion.matches && !this.selected)) {
      this.showLatest();
    } else {
      this.refresh();
    }
  }

  showLatest() {
    this.stop();
    if (!this.latest) return;
    this.group = this.latest;
    this.range.textContent = `Viewing episodes ${this.group.start.toLocaleString()}–${this.group.end.toLocaleString()}`;
    this.cards.style.setProperty("--map-count", this.group.samples.length);
    this.group.samples.forEach((sample, index) => {
      const tile = this.tiles[index] ?? this.addTile();
      const label = this.describe(sample.episode);
      tile.sample = sample;
      tile.position = -1;
      tile.button.hidden = false;
      tile.row.hidden = false;
      tile.button.querySelector(".monitor-episode").textContent = label.title;
      tile.rowButton.textContent = label.title;
      for (const item of [tile.button, tile.row]) {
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
      const { steps, return: reward } = label.metrics;
      const name = [`Inspect ${label.title}`, label.outcome, `Return ${reward}`, `Steps ${steps}`, label.context]
        .filter(Boolean).join(", ");
      tile.rowButton.setAttribute("aria-label", name);
      tile.button.setAttribute("aria-label", name);
    });
    for (const tile of this.tiles.slice(this.group.samples.length)) {
      tile.sample = null;
      tile.button.hidden = true;
      tile.row.hidden = true;
    }
    this.updateSelection();
    this.draw(this.live ? 0 : 1);
    this.syncPlayback();
    this.refresh();
  }

  addTile() {
    const button = this.template.content.firstElementChild.cloneNode(true);
    const row = this.rowTemplate.content.firstElementChild.cloneNode(true);
    const rowButton = row.querySelector("button");
    const canvas = button.querySelector("canvas");
    const tile = { button, row, rowButton, context: canvas.getContext("2d") };
    this.tiles.push(tile);
    this.cards.append(button);
    this.rows.append(row);
    const inspect = () => {
      this.selected = tile.sample;
      this.live = false;
      this.updateSelection();
      this.syncPlayback();
      this.refresh();
      this.inspect(tile.sample);
    };
    button.addEventListener("click", inspect);
    row.addEventListener("click", inspect);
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
    return tile ? (this.showMaps ? tile.button : tile.rowButton) : this.heading;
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
    return this.group && this.showMaps && this.live && (!this.complete || this.position < 1);
  }

  toggle() {
    if (!this.showMaps) {
      if (this.selected) this.dismiss();
      this.live = !this.motion.matches;
      this.showLatest();
      return;
    }
    if (this.isWatching()) {
      this.live = false;
    } else {
      if (this.selected) this.dismiss();
      this.live = !this.motion.matches;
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
    const latestAvailable = hasGroup && this.group !== this.latest;
    this.view.hidden = !hasGroup;
    this.setLabel(this.view, this.showMaps ? "Episode table" : "Route maps", "grid");
    this.table.hidden = !hasGroup || this.showMaps;
    this.cards.hidden = !hasGroup || !this.showMaps;
    const offerFollow = latestAvailable || (!this.complete && !this.live && !this.motion.matches);
    this.control.hidden = !hasGroup || (!this.showMaps && !offerFollow);
    this.progress.hidden = !hasGroup || !this.showMaps;
    this.setupLink.hidden = hasGroup || this.pausedAt === null;
    if (!hasGroup) {
      const firstGroup = Math.min(this.total, this.batchSize).toLocaleString();
      const paused = this.pausedAt === null ? "" : " · Training paused";
      this.status.textContent = `${this.trained.toLocaleString()} of ${firstGroup} episodes trained${paused}`;
      return;
    }

    const watching = this.isWatching();
    this.control.disabled = this.motion.matches && !latestAvailable;
    let action = "Pause grid";
    if (this.motion.matches) action = latestAvailable ? "Show latest group" : "Autoplay off";
    else if (!watching && !this.complete) action = "Follow training";
    else if (!watching) action = latestAvailable ? "Show latest group" : "Replay group";
    if (!this.showMaps) action = this.complete || this.motion.matches ? "Show latest group" : "Follow training";
    const icon = action === "Autoplay off" || watching ? "pause"
      : action === "Replay group" ? "replay" : action === "Show latest group" ? "latest" : "play";
    this.setLabel(this.control, action, icon);

    const training = `Trained ${this.trained.toLocaleString()} of ${this.total.toLocaleString()} episodes`;
    let playback = "Playing recorded episodes";
    if (this.motion.matches) playback = "Showing final positions";
    else if (!this.live) playback = "Grid paused";
    else if (this.complete) playback = this.position < 1 ? "Playing final group" : "Playback complete";
    else if (this.pausedAt !== null) playback = "Training paused";
    this.status.textContent = this.showMaps ? `${training} · ${playback}`
      : `${training}${this.pausedAt !== null ? " · Training paused" : ""}`;
  }
}
