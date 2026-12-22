const get = (id) => document.getElementById(id);
const svgNamespace = "http://www.w3.org/2000/svg";
const colors = ["#7de0bf", "#83bafa", "#ffd18e", "#eaa7ee", "#ffaaa9"];
const formatDate = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeZone: "Asia/Shanghai" });
const stamp = (time) => time == null ? "—" : formatDate.format(new Date(time * 1000));
const time = (value) => value == null ? "—" : value.toFixed(3);
const speed = (value) => value == null ? "—" : `${value.toFixed(3)}×`;
const percent = (value) => value == null ? "—" : `${value > 0 ? "+" : ""}${value.toFixed(2)}%`;
const commitLabel = (commit) => [commit.short_sha, stamp(commit.committed_at), commit.subject].filter(Boolean).join(" · ");

function element(name, content, className) {
  const node = document.createElement(name);
  node.textContent = content;
  if (className) node.className = className;
  return node;
}

function svg(name, attributes, content) {
  const node = document.createElementNS(svgNamespace, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (content) node.textContent = content;
  return node;
}

function chart(title, commits, series, { format, reference, onSelect, selected } = {}) {
  const card = element("div", "", "trend-card");
  card.append(element("h3", title));
  const points = series.flatMap(({ points }) => points).filter(({ value }) => Number.isFinite(value));
  if (!points.length) {
    card.append(element("p", "暂无可绘制的测速结果。", "empty"));
    return card;
  }
  const values = points.map(({ value }) => value);
  if (reference != null) values.push(reference);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = (max - min) || Math.abs(max) || 1;
  const lo = Math.max(0, min - 0.08 * span);
  const hi = max + 0.13 * span;
  const plot = svg("svg", { viewBox: "0 0 620 184", role: "img", "aria-label": title, class: "trend-chart" });
  plot.append(svg("title", {}, title));
  const axis = { left: 66, right: 600, top: 15, bottom: 148 };
  const xpos = (i) => commits.length < 2 ? (axis.left + axis.right) / 2
    : axis.left + i * (axis.right - axis.left) / (commits.length - 1);
  const ypos = (value) => axis.bottom - (value - lo) / (hi - lo) * (axis.bottom - axis.top);
  const line = (y, css) => svg("line", { x1: axis.left, x2: axis.right, y1: y, y2: y, class: css });
  for (let tick = 0; tick <= 4; tick++) {
    const value = lo + (hi - lo) * tick / 4;
    const y = ypos(value);
    plot.append(line(y, "trend-gridline"),
      svg("text", { x: axis.left - 8, y: y + 4, "text-anchor": "end" }, format(value)));
  }
  if (reference != null) plot.append(line(ypos(reference), "trend-reference"));
  const indexes = new Map(commits.map((commit, i) => [commit.sha, i]));
  const tickIndexes = new Set(Array.from({ length: Math.min(5, commits.length) },
    (_, i, length = Math.min(5, commits.length)) => Math.round(i * (commits.length - 1) / Math.max(1, length - 1))));
  for (const i of tickIndexes) {
    plot.append(svg("text", { x: xpos(i), y: 171, "text-anchor": "middle" }, commits[i].short_sha.slice(0, 7)));
  }
  for (const { color, points } of series) {
    let path = "";
    let next = "M";
    const markers = [];
    for (const point of points) {
      const i = indexes.get(point.sha);
      if (i === undefined || !Number.isFinite(point.value)) {
        next = "M";
        continue;
      }
      const x = xpos(i);
      const y = ypos(point.value);
      path += `${next} ${x.toFixed(2)} ${y.toFixed(2)} `;
      next = "L";
      const marker = svg("circle", {
        cx: x, cy: y, r: point.sha === selected ? 5 : 3.5, stroke: color,
        class: `trend-point${point.official === false ? " provisional" : ""}${onSelect ? " selectable" : ""}`,
        fill: color,
      });
      const label = [commitLabel(commits[i]), point.case, format(point.value),
        point.official === false ? "未正式校验" : null, point.dirty ? "含本地改动" : null].filter(Boolean).join(" · ");
      marker.append(svg("title", {}, label));
      if (onSelect) marker.addEventListener("click", () => onSelect(point.sha));
      markers.push(marker);
    }
    plot.append(svg("path", { d: path.trim(), stroke: color, class: "trend-line" }), ...markers);
  }
  card.append(plot);
  return card;
}

async function request(path, signal) {
  const response = await fetch(path, { cache: "no-store", signal });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

export function initHistory() {
  const timeline = get("timeline-commit");
  const target = get("history-target");
  const base = get("diff-base");
  const head = get("diff-head");
  let commits = [];
  let diff = [];
  let sortField = "jittor_ms_delta_pct";
  let direction = 1;
  let refreshing = false;
  let platformFilter = "cuda";
  const withPlatform = (path) => {
    if (!platformFilter) return path;
    const sep = path.includes("?") ? "&" : "?";
    return `${path}${sep}platform=${encodeURIComponent(platformFilter)}`;
  };
  let historyRequest, diffRequest;

  function setCatalog(catalog) {
    const selected = target.value;
    const presets = element("optgroup", "");
    presets.label = "预设";
    const models = element("optgroup", "");
    models.label = "训练模型 · 各卡数与批量";
    for (const item of catalog) {
      presets.append(new Option(item.case, `case:${item.case}`));
    }
    const names = [...new Set(catalog.map((item) => item.training_model).filter(Boolean))].sort();
    models.append(...names.map((name) => new Option(name, `model:${name}`)));
    target.replaceChildren(presets, models);
    if ([...target.options].some((option) => option.value === selected)) target.value = selected;
    else if (catalog.some((item) => item.training_model === "gpt2")) target.value = "model:gpt2";
  }

  function showTimeline(sha) {
    timeline.value = sha;
    const commit = commits.find((entry) => entry.sha === sha);
    const details = get("commit-details");
    const trends = get("overall-trends");
    if (!commit) {
      details.textContent = "暂无带提交 SHA 的测速结果。";
      trends.replaceChildren();
      return;
    }
    details.title = commit.sha;
    const coverage = `本次 ${commit.presets_tested} 项 · 累计 ${commit.cumulative_official_count} 项已校验`;
    details.textContent = `${commitLabel(commit)} · ${coverage} · ${commit.cumulative_faster} 项更快 · ${speed(commit.cumulative_geomean_speedup)}`;
    const data = (field, color) => [{ color, points: commits.map((row) => ({ sha: row.sha, value: row[field] })) }];
    trends.replaceChildren(
      chart("累计加速比几何平均", commits, data("cumulative_geomean_speedup", colors[0]),
        { format: speed, reference: 1, onSelect: showTimeline, selected: sha }),
      chart("累计快于 PyTorch 的预设数", commits, data("cumulative_faster", colors[1]),
        { format: (value) => String(Math.round(value)), reference: 0, onSelect: showTimeline, selected: sha }),
    );
  }

  async function showHistory() {
    historyRequest?.abort();
    const requestId = new AbortController();
    historyRequest = requestId;
    const status = get("preset-history-status");
    const trends = get("preset-trends");
    const legend = get("preset-legend");
    trends.replaceChildren();
    legend.replaceChildren();
    if (!target.value) return;
    status.textContent = "正在读取预设历史…";
    const separator = target.value.indexOf(":");
    const field = target.value.slice(0, separator);
    const selection = target.value.slice(separator + 1);
    try {
      const rows = await request(withPlatform(`/api/history?${new URLSearchParams({ [field]: selection })}`), requestId.signal);
      if (requestId.signal.aborted) return;
      if (!rows.length) {
        status.textContent = "此预设暂无带提交 SHA 的测速结果。";
        return;
      }
      const coverage = [...new Map(rows.map((row) => [row.sha, row])).values()];
      const cases = [...new Set(rows.map((row) => row.case))];
      const series = (metric) => cases.map((key, i) => ({
        color: colors[i % colors.length],
        points: rows.filter((row) => row.case === key).map((row) => ({
          ...row, value: row[metric], official: Boolean(row.official),
        })),
      }));
      status.textContent = `${coverage.length} 次提交 · 空心数据点为未正式校验的记录`;
      trends.replaceChildren(
        chart("Jittor 耗时（ms）", coverage, series("jittor_ms"), { format: time }),
        chart("相对 PyTorch 的加速比", coverage, series("speedup"), { format: speed, reference: 1 }),
      );
      legend.replaceChildren(...cases.map((key, i) => {
        const name = element("span", key);
        name.style.setProperty("--series-color", colors[i % colors.length]);
        return name;
      }));
    } catch (error) {
      if (error.name !== "AbortError") status.textContent = `读取历史失败 · ${error.message}`;
    }
  }

  function open(key, kind = "case") {
    target.value = `${kind}:${key}`;
    showHistory();
    get("preset-history-section").scrollIntoView({ block: "start" });
    target.focus({ preventScroll: true });
  }

  function renderDiff() {
    const rows = [...diff].sort((a, b) => {
      const left = a[sortField];
      const right = b[sortField];
      if (left == null || right == null) return Number(left == null) - Number(right == null);
      const order = sortField === "case" ? left.localeCompare(right) : left - right;
      return direction * order || a.case.localeCompare(b.case);
    });
    const changeLabel = { improved: "更快", regressed: "回退", unchanged: "持平", unavailable: "缺少对照" };
    get("diff-rows").replaceChildren(...rows.map((row) => {
      const line = document.createElement("tr");
      const preset = document.createElement("td");
      const button = element("button", row.case, "model-button");
      button.type = "button";
      button.addEventListener("click", () => open(row.case));
      preset.append(button);
      const latencyColor = row.change === "improved" ? "faster" : row.change === "regressed" ? "failed" : "";
      const speedColor = row.vs_torch_delta > 0 ? "faster" : row.vs_torch_delta < 0 ? "failed" : "";
      const status = element("td", changeLabel[row.change], latencyColor);
      const notes = [];
      if (row.coverage !== "both") notes.push(row.coverage === "base-only" ? "仅 Base 测过" : "仅 Head 测过");
      else if (!row.base_official || !row.head_official) notes.push("含未正式校验记录");
      if (row.base_dirty || row.head_dirty) notes.push("含本地改动");
      if (notes.length) status.append(element("span", notes.join(" · "), "sub"));
      line.append(preset, element("td", time(row.base_jittor_ms)), element("td", time(row.head_jittor_ms)),
        element("td", percent(row.jittor_ms_delta_pct), latencyColor), element("td", speed(row.base_vs_torch)),
        element("td", speed(row.head_vs_torch)),
        element("td", percent(row.jittor_speedup_change_pct), speedColor), status);
      return line;
    }));
    for (const button of document.querySelectorAll("#diff-table [data-sort]")) {
      const column = button.closest("th");
      if (button.dataset.sort === sortField) column.setAttribute("aria-sort", direction > 0 ? "ascending" : "descending");
      else column.removeAttribute("aria-sort");
    }
  }

  async function showDiff() {
    diffRequest?.abort();
    const requestId = new AbortController();
    diffRequest = requestId;
    const status = get("diff-summary");
    const table = get("diff-table");
    table.hidden = true;
    if (!base.value || !head.value) {
      status.textContent = "暂无可供对照的提交。";
      return;
    }
    status.textContent = "正在对照提交…";
    try {
      const query = new URLSearchParams({ base: base.value, head: head.value });
      const result = await request(withPlatform(`/api/compare?${query}`), requestId.signal);
      if (requestId.signal.aborted) return;
      diff = result.rows;
      const totals = result.summary;
      status.textContent = `共同测试 ${totals.presets_tested_in_both} 项 · 两侧均正式校验 ${totals.official_pairs} 项 · ${totals.improved} 项更快 · ${totals.regressed} 项回退 · ${totals.unchanged} 项持平 · ${totals.unavailable} 项缺少对照`;
      renderDiff();
      table.hidden = !diff.length;
    } catch (error) {
      if (error.name !== "AbortError") status.textContent = `提交对照失败 · ${error.message}`;
    }
  }

  async function refresh() {
    if (refreshing) return;
    refreshing = true;
    try {
      commits = await request(withPlatform("/api/commits"));
      for (const select of [timeline, base, head]) {
        const selected = select.value;
        select.replaceChildren(...[...commits].reverse().map((commit) => new Option(commitLabel(commit), commit.sha)));
        select.disabled = !commits.length;
        const fallback = select === base && commits.length > 1 ? commits.at(-2) : commits.at(-1);
        select.value = commits.some((commit) => commit.sha === selected) ? selected : fallback?.sha ?? "";
      }
      showTimeline(timeline.value);
      await Promise.all([showHistory(), showDiff()]);
    } catch (error) {
      get("commit-details").textContent = `读取提交失败 · ${error.message}`;
    } finally {
      refreshing = false;
    }
  }

  target.addEventListener("change", showHistory);
  timeline.addEventListener("change", () => showTimeline(timeline.value));
  base.addEventListener("change", showDiff);
  head.addEventListener("change", showDiff);
  for (const button of document.querySelectorAll("#diff-table [data-sort]")) {
    button.addEventListener("click", () => {
      const field = button.dataset.sort;
      direction = sortField === field ? -direction : 1;
      sortField = field;
      renderDiff();
    });
  }
  return { setCatalog, setPlatform(p) { platformFilter = p || "cuda"; }, open, refresh };
}
