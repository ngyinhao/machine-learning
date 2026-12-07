"use strict";

const WarehouseMap = (() => {
  const size = 500;
  const inset = 30;
  const palette = {
    floor: "#19241f", aisle: "#304239", tile: "#26362e", rack: "#788d7e",
    pale: "#d5e2d6", lime: "#e5f787", returning: "#b9d6a3", reference: "#b6d5e8",
    preview: "#899c76", amber: "#ffac73", parcel: "#eee2b8", home: "#9bc9c4",
    blue: "#a1dbf2", depleted: "#ff8c7c",
    wall: "#46514d", joint: "#35413c", outer: "#586660", lip: "#303d37", edge: "#84938a",
  };
  const routes = {
    outbound: [palette.lime, 3, []],
    returning: [palette.returning, 2.6, [3, 6]],
    reference: [palette.reference, 3, [12, 6]],
    preview: [palette.preview, 2, [2, 6]],
  };
  const moves = { Up: [0, -1], Right: [1, 0], Down: [0, 1], Left: [-1, 0] };
  const vehicles = ["robot", "scripted_robot", "second_robot"];
  const sameCell = (first, second) => first && second && first.every((coordinate, axis) => coordinate === second[axis]);
  const direction = (before, after) => Math.atan2(after[1] - before[1], after[0] - before[0]);

  function stroke(context, points, color, width, dash = []) {
    if (points.length < 2) return;
    context.beginPath();
    context.moveTo(...points[0]);
    for (const point of points.slice(1)) context.lineTo(...point);
    context.strokeStyle = color;
    context.lineWidth = width;
    context.lineCap = "round";
    context.lineJoin = "round";
    context.setLineDash(dash);
    context.stroke();
    context.setLineDash([]);
  }

  function box(context, left, top, width, height, radius, fill, outline) {
    context.beginPath();
    context.roundRect(left, top, width, height, radius);
    if (fill) {
      context.fillStyle = fill;
      context.fill();
    }
    if (outline) {
      context.strokeStyle = outline;
      context.lineWidth = 1.6;
      context.stroke();
    }
  }

  function wall(context, left, top, span, thickness) {
    const lip = thickness * .16;
    context.save();
    context.translate(left, top);
    context.beginPath();
    context.rect(0, 0, span, span);
    context.rect(thickness, thickness, span - thickness * 2, span - thickness * 2);
    context.fillStyle = palette.wall;
    context.fill("evenodd");
    for (let side = 0; side < 4; side += 1) {
      for (let joint = 1; joint < 5; joint += 1) {
        const offset = span * joint / 5;
        stroke(context, [[offset, 1], [offset, thickness - lip]], palette.joint, 1.4);
      }
      context.translate(span, 0);
      context.rotate(Math.PI / 2);
    }
    context.lineWidth = 1;
    context.strokeStyle = palette.outer;
    context.strokeRect(.5, .5, span - 1, span - 1);
    const bevel = thickness - lip / 2;
    context.lineWidth = lip;
    context.strokeStyle = palette.lip;
    context.strokeRect(bevel, bevel, span - bevel * 2, span - bevel * 2);
    const inner = thickness - .8;
    context.lineWidth = 1.6;
    context.strokeStyle = palette.edge;
    context.strokeRect(inner, inner, span - inner * 2, span - inner * 2);
    context.restore();
  }

  function glyph(context, name, position, scale = 1, angle = 0, compact = false, color = palette.lime) {
    context.save();
    context.translate(...position);
    context.rotate(angle);
    context.scale(scale, scale);
    switch (name) {
      case "loaded":
      case "unloaded":
        box(context, -10, -13, 17, 26, 3, palette.floor);
        box(context, -13, -10, 26, 20, [4, 8, 8, 4], color, palette.floor);
        stroke(context, [[6, -4], [10, 0], [6, 4]], palette.floor, 2);
        box(context, -9, -5.5, 10, 11, 1, name === "loaded" ? palette.parcel : null, palette.floor);
        if (!compact && name === "loaded") stroke(context, [[-4, -5], [-4, 4]], palette.floor, 1.4);
        break;
      case "parcel":
        box(context, -7, -7, 14, 14, 1, palette.parcel, palette.floor);
        stroke(context, [[0, -6], [0, 5]], palette.floor, 1.5);
        break;
      case "home":
        box(context, -12, -12, 24, 24, 4, null, palette.home);
        stroke(context, [[-7, -1], [0, -7], [7, -1]], palette.home, 2);
        stroke(context, [[-5, -1], [-5, 6], [5, 6], [5, -1]], palette.home, 1.6);
        break;
      case "dock":
        stroke(context, [[-10, -10], [-10, 10], [10, 10], [10, -10]], palette.lime, 2);
        stroke(context, [[-4, 5], [4, 5]], palette.lime, 1.8);
        break;
      case "shelf":
        box(context, -12, -11, 24, 22, 1, palette.rack);
        for (const row of [-8, 2]) {
          box(context, -9, row, 18, 6, 1, palette.floor);
          stroke(context, [[0, row], [0, row + 6]], palette.rack, 2);
        }
        break;
      case "wall":
        context.beginPath();
        context.rect(-13, -13, 26, 26);
        context.clip();
        wall(context, -13, -13, 60, 9);
        break;
      case "wait":
      case "blocked":
      case "delivery":
      case "returned":
      case "timeout":
      case "depleted":
        badge(context, name);
        break;
      default:
        stroke(context, [[-14, 0], [14, 0]], ...routes[name]);
    }
    context.restore();
  }

  function badge(context, name) {
    const success = name === "delivery" || name === "returned";
    const color = success ? palette.lime : name === "wait" ? palette.pale
      : name === "depleted" ? palette.depleted : palette.amber;
    if (name === "returned") {
      context.beginPath();
      context.moveTo(-8, -2);
      context.lineTo(0, -9);
      context.lineTo(8, -2);
      context.lineTo(6, -2);
      context.lineTo(6, 7);
      context.lineTo(-6, 7);
      context.lineTo(-6, -2);
      context.closePath();
      context.fillStyle = palette.floor;
      context.fill();
      context.strokeStyle = color;
      context.lineWidth = 1.6;
      context.stroke();
    } else {
      box(context, -8, -8, 16, 16, name === "blocked" || name === "delivery" ? 2 : 8, palette.floor, color);
    }
    switch (name) {
      case "wait":
        stroke(context, [[-2, -3.5], [-2, 3.5]], color, 1.8);
        stroke(context, [[2, -3.5], [2, 3.5]], color, 1.8);
        break;
      case "blocked":
        stroke(context, [[-4, 0], [4, 0]], color, 2);
        break;
      case "timeout":
        stroke(context, [[0, -4], [0, 0], [3, 1.5]], color, 1.8);
        break;
      case "depleted":
        stroke(context, [[-3, -3], [3, 3]], color, 1.8);
        stroke(context, [[-3, 3], [3, -3]], color, 1.8);
        break;
      default:
        stroke(context, [[-4, 0], [-1.5, 3], [4, -3]], color, 1.8);
    }
  }

  return class WarehouseMap {
    constructor(world) {
      this.world = world;
      this.cellSize = (size - inset * 2) / world.layout.length;
      this.layers = new Map();
      this.thumbnails = new Map();
      this.traces = new WeakMap();
    }

    floorPlan(layout) {
      return layout === "fulfillment" ? this.world.fulfillment.floor : this.world.floor_plans[layout ?? "original"];
    }

    center(point) {
      return point.map((coordinate) => inset + (coordinate + .5) * this.cellSize);
    }

    resize(canvas) {
      const pixels = Math.round(canvas.clientWidth * Math.min(devicePixelRatio || 1, 2));
      if (!pixels || pixels === canvas.width) return;
      canvas.width = canvas.height = pixels;
      this.layers.clear();
    }

    floorLayer(floor, pixels, compact) {
      const layers = compact ? this.thumbnails : this.layers;
      if (!layers.has(floor)) {
        const canvas = document.createElement("canvas");
        this.buildLayer(canvas, floor, pixels, compact);
        layers.set(floor, canvas);
      }
      return layers.get(floor);
    }

    buildLayer(canvas, { cells: layout, charger, dock }, pixels, compact) {
      const cell = this.cellSize;
      canvas.width = canvas.height = pixels;
      const context = canvas.getContext("2d");
      context.setTransform(pixels / size, 0, 0, pixels / size, 0, 0);
      context.fillStyle = palette.floor;
      context.fillRect(0, 0, size, size);
      wall(context, inset, inset, cell * layout.length, cell);
      context.font = "650 13px ui-monospace, monospace";
      context.textAlign = "center";
      context.textBaseline = "middle";
      for (const [row, tiles] of layout.entries()) {
        if (!compact) {
          const [labelX, labelY] = this.center([row, row]);
          context.fillStyle = palette.pale;
          context.fillText(String.fromCharCode(65 + row), labelX, 16);
          context.fillText(String(row + 1).padStart(2, "0"), 15, labelY);
        }
        for (const [column, tile] of [...tiles].entries()) {
          const perimeter = row === 0 || column === 0 || row === layout.length - 1 || column === tiles.length - 1;
          if (perimeter) continue;
          const point = this.center([column, row]);
          context.fillStyle = row === charger[1] && row === dock[1] ? palette.aisle : palette.tile;
          context.fillRect(point[0] - cell / 2 + .5, point[1] - cell / 2 + .5, cell - 1, cell - 1);
          if (tile === "#") glyph(context, "shelf", point, cell / 35);
          if (tile === "S") glyph(context, "home", point, cell / 33);
          if (tile === "D") glyph(context, "dock", point, cell / 33);
        }
      }
    }

    drawLegend(canvas) {
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, canvas.width, canvas.height);
      const key = canvas.dataset.mapKey;
      const position = [canvas.width / 2, canvas.height / 2];
      if (key === "secondary") {
        glyph(context, "unloaded", position, canvas.width / 34, 0, false, palette.blue);
      } else {
        glyph(context, key, position, canvas.width / 34);
      }
    }

    prepare(frames) {
      if (this.traces.has(frames)) return this.traces.get(frames);
      const trace = {
        points: frames.map((frame) => this.center(frame.robot)),
        headings: Object.fromEntries(vehicles.filter((vehicle) => frames[0][vehicle]).map((vehicle) => {
          let angle = 0;
          return [vehicle, frames.map((frame, index) => {
            const before = frames[index - 1]?.[vehicle];
            const after = frame[vehicle];
            if (before && after && !sameCell(before, after)) angle = direction(before, after);
            return angle;
          })];
        })),
      };
      this.traces.set(frames, trace);
      return trace;
    }

    pose(frames, tick, fraction, vehicle, headings) {
      const previous = Math.max(0, tick - 1);
      const destination = frames[tick][vehicle];
      const origin = frames[previous][vehicle] ?? destination;
      const position = this.center(destination.map((coordinate, axis) => origin[axis] + (coordinate - origin[axis]) * fraction));
      const turn = headings[tick] - headings[previous];
      const angle = headings[previous] + Math.atan2(Math.sin(turn), Math.cos(turn)) * fraction;
      return { position, angle };
    }

    draw(context, frames, position, mode = "episode", compact = false, feedback = 1) {
      const target = Math.ceil(position);
      const fraction = position % 1 || 1;
      const settled = Math.floor(position);
      const frame = frames[settled];
      const floor = this.floorPlan(frame.layout);
      const trace = this.prepare(frames);
      const scale = context.canvas.width / size;
      const vehicleScale = this.cellSize / (compact ? 29 : 32);
      context.save();
      context.setTransform(scale, 0, 0, scale, 0, 0);
      context.drawImage(this.floorLayer(floor, context.canvas.width, compact), 0, 0, size, size);
      this.drawStations(context, floor, frame);

      if (frame.fleet) {
        frame.fleet.forEach((robot, index) => {
          if (!frames[target].fleet[index].present) return;
          const vehicle = index ? "second_robot" : "robot";
          const pose = this.pose(frames, target, fraction, vehicle, trace.headings[vehicle]);
          const color = index ? palette.blue : palette.lime;
          glyph(context, robot.cargo != null ? "loaded" : "unloaded", pose.position, vehicleScale, pose.angle, compact, color);
          this.drawEvent(context, robot, this.center(frame[vehicle]), frame.tick, compact, feedback);
        });
      } else {
        const robot = this.pose(frames, target, fraction, "robot", trace.headings.robot);
        this.drawRoute(context, trace.points, settled, frame.delivery_tick, robot.position, mode);
        if (frame.scripted_robot) {
          const scripted = this.pose(frames, target, fraction, "scripted_robot", trace.headings.scripted_robot);
          glyph(context, frame.replenished ? "unloaded" : "loaded", scripted.position,
            vehicleScale, scripted.angle, compact, palette.blue);
          if (frame.scripted_denied) glyph(context, "blocked", this.center(frame.scripted_robot), compact ? 1.2 : 1);
        }
        const carrying = frame.order ? frame.cargo != null : frame.delivery_tick == null;
        glyph(context, carrying ? "loaded" : "unloaded", robot.position, vehicleScale, robot.angle, compact);
        if (!frame.order && frame.delivery_tick != null) {
          const [dockX, dockY] = this.center(floor.dock);
          glyph(context, "parcel", [dockX, dockY + this.cellSize * .31], this.cellSize / 62);
        }
        this.drawEvent(context, frame, this.center(frame.robot), frame.tick, compact, feedback);
      }
      context.restore();
    }

    drawStation(context, point, label, fill, accent, dock = false) {
      const [horizontal, vertical] = this.center(point);
      const radius = this.cellSize * .42;
      box(context, horizontal - radius, vertical - radius, radius * 2, radius * 2, 4, fill, accent);
      if (dock) glyph(context, "dock", [horizontal, vertical - 5]);
      context.fillStyle = accent;
      context.font = "650 9px ui-monospace, monospace";
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(label, horizontal, vertical + 13, radius * 2 - 4);
    }

    drawStations(context, floor, frame) {
      if (frame.fleet) {
        this.world.fleet.chargers.forEach((point, index) =>
          this.drawStation(context, point, `CHARGE ${index + 1}`, "#354f50", "#b8e4e6"));
      } else if (frame.charge != null) {
        this.drawStation(context, floor.charger, "CHARGE", "#354f50", "#b8e4e6");
      }
      if (frame.fleet || frame.pack_tick !== undefined) {
        const service = frame.shift?.service_left;
        this.drawStation(context, floor.packing_station, service ? `PACK ${service}` : "PACK", "#574631", "#ffcc98");
        this.drawStation(context, floor.dock, "STAGE", "#46573a", palette.lime, true);
      }
      if (frame.shift) {
        this.world.fulfillment.queue_bays.forEach((point, index) =>
          this.drawStation(context, point, `WAIT ${index + 1}`, "#333951", "#c4c9fc"));
      }
      if (frame.order || frame.fleet) {
        for (const [item, [bay, point]] of Object.entries(floor.pick_bays)) {
          const active = !frame.shift && item === (frame.fleet?.[0].order ?? frame.order);
          const accent = active ? palette.lime : frame.fleet && !frame.shift ? palette.blue : palette.pale;
          this.drawStation(context, point, `PICK ${bay}`, active ? "#46573a" : "#3c5145", accent);
        }
      }
      if (frame.scripted_robot) {
        this.drawStation(context, this.world.shared_aisles.parking, "PARK", "#2c4652", palette.blue);
        this.drawStation(context, this.world.shared_aisles.replenishment_bay, "REFILL", "#2c4652", palette.blue);
      }
    }

    drawRoute(context, points, settled, delivered, position, mode) {
      if (mode === "preview" || mode === "reference") {
        const faint = mode === "reference" ? ["#627b86", 2, routes.reference[2]] : routes.preview;
        stroke(context, [position, ...points.slice(settled + 1)], ...faint);
      }
      const returning = delivered != null && settled >= delivered;
      const route = points.slice(0, (returning ? delivered : settled) + 1);
      if (!returning) route.push(position);
      stroke(context, route, ...routes[mode === "reference" ? "reference" : "outbound"]);
      if (returning) {
        const leg = [...points.slice(delivered, settled + 1), position].map(([x, y]) => [x + 3, y + 5]);
        stroke(context, leg, ...routes[mode === "reference" ? "reference" : "returning"]);
      }
    }

    drawEvent(context, frame, [x, y], tick, compact, feedback) {
      const docked = frame.delivery_tick === tick;
      const badgeScale = compact ? 1.2 : 1;
      if (frame.outcome === "timeout" || frame.outcome === "depleted") {
        glyph(context, frame.outcome, [x + 16, y - 16], badgeScale);
      } else if (docked || frame.outcome === "delivered" || frame.outcome === "returned") {
        glyph(context, frame.outcome === "returned" ? "returned" : "delivery", [x + 16, y - 16], badgeScale);
      } else if (frame.primary_denied || frame.denied) {
        glyph(context, "blocked", [x + 16, y - 16], badgeScale);
      } else if (frame.action === "Wait") {
        glyph(context, "wait", [x + 16, y - 16], badgeScale);
      }
      if (frame.blocked && !frame.primary_denied && !frame.denied && moves[frame.action]) {
        const [dx, dy] = moves[frame.action];
        const badgePoint = [x + dx * this.cellSize, y + dy * this.cellSize];
        stroke(context, [[x + dx * 17, y + dy * 17], badgePoint], palette.amber, 1.8, [2, 4]);
        glyph(context, "blocked", badgePoint, badgeScale);
      }
      if (feedback < 1) {
        context.globalAlpha = .45 * (1 - feedback);
        const spread = 23 + feedback * 7;
        const color = frame.outcome === "depleted" ? palette.depleted : palette.lime;
        box(context, x - spread, y - spread, spread * 2, spread * 2, 6, null, color);
        context.globalAlpha = 1;
      }
    }
  };
})();
