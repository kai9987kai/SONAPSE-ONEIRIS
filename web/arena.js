(() => {
  const el = (id) => document.getElementById(id);
  const tab = document.querySelector('[data-tab="arena"]');
  const names = {
    manual: "Manual",
    reactive: "Reactive",
    planner: "Planner",
    forecast: "Observed",
  };
  const colors = {
    manual: "#d5a6e8",
    reactive: "#9de4ce",
    planner: "#9cbffc",
    forecast: "#9de4ce",
  };
  const actions = ["coast", "east", "west", "south", "north"];
  let run,
    running = false,
    pending = false,
    timer;

  function line(ctx, points, color, width = 2, dash = []) {
    if (!points.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    for (const p of points.slice(1)) ctx.lineTo(...p);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function map() {
    const ctx = el("arenaMap").getContext("2d");
    const side = 436,
      left = 102,
      top = 22;
    const xy = ([x, y]) => [
      left + ((x + 1) * side) / 2,
      top + ((y + 1) * side) / 2,
    ];
    ctx.clearRect(0, 0, 640, 490);
    ctx.font = "14px monospace";
    for (const v of [-1, -0.5, 0, 0.5, 1]) {
      line(ctx, [xy([v, -1]), xy([v, 1])], "#283941", 1);
      line(ctx, [xy([-1, v]), xy([1, v])], "#283941", 1);
      ctx.fillStyle = "#9baeb8";
      ctx.textAlign = "center";
      ctx.fillText(String(v), xy([v, 1])[0], 480);
      ctx.textAlign = "right";
      ctx.fillText(String(v), left - 9, xy([0, v])[1] + 4);
    }
    const [gx, gy] = xy(run.goal);
    ctx.beginPath();
    ctx.arc(gx, gy, (0.14 * side) / 2, 0, 2 * Math.PI);
    ctx.fillStyle = "rgba(244,197,142,.08)";
    ctx.fill();
    ctx.strokeStyle = "#a38361";
    ctx.stroke();
    line(
      ctx,
      [
        [gx - 5, gy],
        [gx + 5, gy],
      ],
      "#f4c58e",
    );
    line(
      ctx,
      [
        [gx, gy - 5],
        [gx, gy + 5],
      ],
      "#f4c58e",
    );
    const f = run.branches;
    if (f) {
      for (let i = 0; i < 5; i++) {
        const points = [f.start, ...f.path.map((step) => step[i])].map(xy);
        line(
          ctx,
          points,
          i === f.chosen ? "#c0d6ff" : "#647889",
          i === f.chosen ? 2.5 : 1.5,
          [4, 4],
        );
      }
    }
    if (run.forecast) {
      line(
        ctx,
        [run.forecast.start, ...run.forecast.path].map(xy),
        "#c0d6ff",
        2,
        [4, 4],
      );
      const last = run.history.at(-1).forecast;
      line(ctx, [last.forecast, last.observed].map(xy), "#f4c58e", 1.5);
    }
    const [sx, sy] = xy(run.start);
    ctx.strokeStyle = "#b6c6cf";
    ctx.strokeRect(sx - 5, sy - 5, 10, 10);
    for (const name of run.lanes) {
      const trail = [
        run.start,
        ...run.history.map((row) => row[name].observed),
      ].map(xy);
      line(ctx, trail, colors[name]);
      const [x, y] = trail.at(-1);
      if (run.tick) {
        ctx.fillStyle = colors[name];
        ctx.beginPath();
        ctx.arc(x, y, name === "reactive" ? 7 : 4, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }

  function plot(series, end, axis) {
    const ctx = el("arenaPlot").getContext("2d");
    ctx.clearRect(0, 0, 440, 175);
    const max = Math.max(0.01, ...series.flatMap((s) => s.values));
    ctx.font = "13px monospace";
    for (let i = 0; i < 3; i++) {
      const y = 14 + i * 61;
      line(
        ctx,
        [
          [47, y],
          [423, y],
        ],
        "#293a43",
        1,
      );
      ctx.fillStyle = "#aab9c1";
      ctx.fillText((max * (1 - i / 2)).toFixed(2), 4, y + 4);
    }
    ctx.fillText("1", 47, 160);
    if (end > 1) ctx.fillText(String(end), 404, 160);
    ctx.fillText(axis, 184, 160);
    for (const { values, color } of series) {
      const points = values.map((v, i) => [
        47 + (i * 376) / Math.max(1, end - 1),
        136 - (v * 122) / max,
      ]);
      line(ctx, points, color);
      for (const [x, y] of points) {
        ctx.fillStyle = color;
        ctx.fillRect(x - 1.8, y - 1.8, 3.6, 3.6);
      }
    }
  }

  function measurements() {
    const metric = el("arenaMetric").value;
    const calibration = metric === "calibration";
    if (calibration) {
      const leads = Array.from(
        { length: Math.min(run.tick, run.config.depth) },
        (_, i) =>
          run.history
            .map((row) => row.forecast)
            .filter((row) => row.lead === i + 1),
      );
      const series = [
        ["forecast_error", "#9cbffc"],
        ["baseline_error", "#f4c58e"],
      ].map(([key, color]) => ({
        color,
        values: leads.map(
          (rows) => rows.reduce((sum, r) => sum + r[key], 0) / rows.length,
        ),
      }));
      plot(series, run.config.depth, "Lead (ticks)");
    } else {
      plot(
        run.lanes.map((k) => ({
          color: colors[k],
          values: run.history.map((r) => r[k][metric]),
        })),
        run.tick,
        "Tick",
      );
    }
    const metrics = el("arenaMetrics");
    metrics.replaceChildren();
    for (const name of run.lanes) {
      const group = document.createElement("div");
      group.className = "arena-line";
      const label = document.createElement("strong");
      label.textContent = names[name];
      label.style.color = colors[name];
      const summary = document.createElement("span");
      const last = run.history.at(-1)?.[name];
      const hit = run.history.findIndex((row) => row[name].distance < 0.14);
      summary.textContent =
        calibration && last
          ? "Lead " +
            last.lead +
            " · model " +
            last.forecast_error.toFixed(3) +
            " · persistence " +
            last.baseline_error.toFixed(3)
          : last
            ? actions[last.action] +
              " · " +
              last[metric].toFixed(3) +
              " · " +
              (hit < 0 ? "no hit yet" : "first hit T" + (hit + 1))
            : "Awaiting first tick";
      group.append(label, summary);
      metrics.append(group);
    }
    el("arenaPlotNote").textContent = {
      calibration:
        "Mean position error by lead. Blue shows the frozen model forecast. Amber shows the position at the start of each window.",
      distance:
        "Distance in arena units at each tick. The target radius is 0.14.",
      error:
        "Distance between the one-step model prediction and observed position.",
      persistence_error:
        "Error from predicting that the previous observed position stays fixed.",
    }[metric];
  }

  function config() {
    return {
      seed: el("arenaSeed").valueAsNumber,
      mode: el("arenaMode").value,
      depth: +el("arenaDepth").value,
    };
  }

  function dirty() {
    return (
      run &&
      Object.entries(config()).some(([key, value]) => value !== run.config[key])
    );
  }

  function controls() {
    const locked = !run || dirty() || run.tick >= run.limit;
    el("arenaRun").textContent = running ? "Pause" : "Run";
    el("arenaRun").setAttribute("aria-pressed", String(running));
    el("arenaRun").disabled = !running && (pending || locked);
    el("arenaStep").disabled = pending || running || locked;
    el("arenaNew").disabled = pending || !run || running;
    el("arenaLoad").disabled = pending || !run || running;
    el("arenaSave").disabled = !run;
    for (const id of ["arenaSeed", "arenaMode", "arenaDepth"])
      el(id).disabled = pending || running;
    el("arenaDepth").disabled ||= !["paired", "planner", "forecast"].includes(
      el("arenaMode").value,
    );
  }

  function draw(state, syncConfig = false) {
    const changedMode = run?.config.mode !== state.config.mode;
    run = state;
    if (syncConfig) {
      el("arenaSeed").value = run.config.seed;
      el("arenaMode").value = run.config.mode;
      el("arenaDepth").value = run.config.depth;
    }
    el("arenaTick").textContent = "Tick " + run.tick + " / " + run.limit;
    el("arenaSeedLabel").textContent = "Seed " + run.config.seed;
    const forecasting = run.config.mode === "forecast";
    el("arenaSteering").hidden = !forecasting && run.config.mode !== "manual";
    el("arenaAction").disabled =
      forecasting && run.tick % run.config.depth !== 0;
    el("arenaMetric").querySelector('[value="calibration"]').hidden =
      !forecasting;
    if (changedMode)
      el("arenaMetric").value = forecasting ? "calibration" : "distance";
    if (forecasting && run.forecast && el("arenaAction").disabled)
      el("arenaAction").value = run.forecast.action;
    const legend = el("arenaLegend");
    legend.replaceChildren();
    const entries = run.lanes.map((k) => [
      forecasting ? "Observed path" : names[k] + " observed",
      colors[k],
    ]);
    entries.push(["Goal radius", "#f4c58e"]);
    if (run.lanes.includes("planner"))
      entries.push(["Imagined branches", "#a9bfd3"]);
    if (forecasting) entries.push(["Frozen forecast", "#c0d6ff"]);
    for (const [name, color] of entries) {
      const item = document.createElement("span");
      item.textContent = name;
      item.style.setProperty("--ink", color);
      if (name === "Imagined branches" || name === "Frozen forecast")
        item.className = "forecast";
      legend.append(item);
    }
    map();
    measurements();
    controls();
  }

  function pause() {
    clearTimeout(timer);
    running = false;
    controls();
  }

  async function request(path, data) {
    if (pending) return false;
    pending = true;
    controls();
    try {
      const options = data
        ? {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              run_id: run.run_id,
              tick: run.tick,
              ...data,
            }),
          }
        : {};
      const res = await fetch("/arena/" + path, options);
      const result = await res.json();
      if (!res.ok) {
        if (res.status === 409) draw(await api("arena/state"), true);
        throw Error(result.error);
      }
      draw(result, path !== "step");
      if (run.tick === run.limit) pause();
      el("arenaStatus").textContent =
        path === "replay"
          ? "Verified " + run.tick + " ticks against the checkpoint."
          : run.tick === run.limit
            ? "Run complete. Export the record or start a new run."
            : run.config.mode === "forecast"
              ? "Each window holds one action. The entire forecast is generated before its first observation."
              : run.config.mode === "paired"
                ? "Both controllers started from the same observed history and goal."
                : {
                    manual: "Steer the next observed action.",
                    reactive:
                      "Moves along the axis with the largest gap to the goal.",
                    planner:
                      "Scores five imagined paths and executes the first action of the lowest-cost path.",
                  }[run.config.mode];
      return true;
    } catch (err) {
      pause();
      el("arenaStatus").textContent = err.message;
      return false;
    } finally {
      pending = false;
      controls();
    }
  }

  const step = () => request("step", { action: +el("arenaAction").value });
  async function loop() {
    if ((await step()) && running)
      timer = setTimeout(loop, 1000 / +el("arenaSpeed").value);
  }
  el("arenaRun").onclick = () => {
    if (running) return pause();
    running = true;
    loop();
  };
  el("arenaStep").onclick = step;
  el("arenaConfig").onsubmit = (event) => {
    event.preventDefault();
    request("start", { config: config() });
  };
  el("arenaConfig").oninput = () => {
    controls();
    if (dirty())
      el("arenaStatus").textContent =
        "Start a new run to apply these settings.";
    else el("arenaStatus").textContent = "";
  };
  el("arenaMetric").onchange = () => {
    if (run) measurements();
  };
  el("arenaSave").onclick = () => {
    const receipt = {
      format: "oneiris-arena-v1",
      checkpoint: run.checkpoint,
      config: run.config,
      start: run.start,
      goal: run.goal,
      history: run.history,
    };
    const a = document.createElement("a");
    a.download =
      "oneiris-" +
      run.config.mode +
      "-" +
      run.config.seed +
      "-t" +
      run.tick +
      ".json";
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(receipt)], { type: "application/json" }),
    );
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  el("arenaLoad").onclick = () => el("arenaFile").click();
  el("arenaFile").onchange = async (event) => {
    try {
      const file = event.target.files[0];
      if (!file) return;
      if (file.size > 1000000)
        throw Error("Select an arena receipt smaller than 1 MB.");
      await request("replay", { receipt: JSON.parse(await file.text()) });
    } catch (err) {
      el("arenaStatus").textContent = err.message;
    } finally {
      event.target.value = "";
    }
  };
  document.querySelectorAll("[data-tab]").forEach((button) =>
    button.addEventListener("click", () => {
      if (button === tab) {
        pauseStudio();
        if (!running) request("state");
      } else pause();
    }),
  );
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  controls();
  tab.disabled = false;
  tab.removeAttribute("title");
  if (location.hash === "#arena") tab.click();
})();
