import { effectiveComparison, latestCaseRows, resultState as stateOf, scalingEfficiency, sortResultRows, summarize } from "./results.mjs";
import { initHistory } from "./history.mjs";
import { initOperators } from "./operators.mjs";

const byId = (id) => document.getElementById(id);
const controls = {
  run: byId("run"),
  group: byId("group"),
  status: byId("status"),
  search: byId("search"),
};
const groupNames = {
  cv: "计算机视觉", nlp: "NLP 与语言模型", multimodal: "多模态与生成",
  audio: "语音与音频", "graph-time": "图与时序",
  wan: "Wan 视频", stock: "兼容层工作负载", graphics: "3DGS 与图形学",
  ops: "算子微基准", runtime: "运行时开销", training: "训练矩阵",
};
const modeNames = { eager: "PyTorch eager", compiled: "PyTorch compiled", jittor: "Jittor" };
const jittorModeNames = { jittor_compiled: "Jittor compiled", jittor_eager: "Jittor eager" };
const states = {
  complete: "已校验", pending: "待补齐", mismatch: "校验未通过", failed: "运行失败",
  "torch-oom": "PyTorch OOM / Jittor 通过", oom: "显存不足 (OOM)",
  unverified: "待验证 GPU 独占", assets: "缺少权重", ok: "完成", "worker-timeout": "准备超时",
  "measurement-timeout": "计时超时", "invalid-input": "输入有误", "missing-assets": "缺少权重",
};
const dateFormat = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit",
});
const WEIGHTS_STORAGE_KEY = "jittor-benchmark:weights-enabled";
function loadWeightsEnabled() {
  try {
    return localStorage.getItem(WEIGHTS_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}
function saveWeightsEnabled(enabled) {
  try {
    localStorage.setItem(WEIGHTS_STORAGE_KEY, enabled ? "1" : "0");
  } catch {
    // ignore storage failures in restricted contexts
  }
}

let data = { catalog: [], runs: [], platforms: [] };
let activePlatform = new URLSearchParams(location.search).get("platform") || "";
let sort = 0;
let requesting = false;
let writes = Promise.resolve();
let pendingWrites = 0;
let weightVersion = 0;
let weightMessage = "";
let weightsEnabled = loadWeightsEnabled();
const tabs = ["inference", "training", "operators", "queue", "history"];
const commitHistory = initHistory();
const operatorsView = initOperators();
let activeTab = tabFromHash();

function tabFromHash() {
  const tab = location.hash.slice(1);
  return tabs.includes(tab) ? tab : "inference";
}

function textElement(tag, content, className) {
  const element = document.createElement(tag);
  element.textContent = content;
  if (className) element.className = className;
  return element;
}

function fillOptions(select, options) {
  const selected = select.value;
  const defaultText = select.options[0].textContent;
  select.replaceChildren(new Option(defaultText, ""), ...options.map(([value, text]) => new Option(text, value)));
  select.value = options.some(([value]) => value === selected) ? selected : "";
}

function formatSpec(row) {
  const s = row.spec || {};
  const parts = [];
  if (s.dtype) parts.push(s.dtype);
  if (s.batch_size) parts.push(`B=${s.batch_size}`);
  if (s.resolution) parts.push(`${s.resolution}`);
  if (s.seq_len) parts.push(`seq=${s.seq_len}`);
  if (s.prompt_len) parts.push(`prompt=${s.prompt_len}`);
  if (s.decode_steps) parts.push(`decode=${s.decode_steps}`);
  if (s.frames) parts.push(`${s.frames}f`);
  return parts.join(" · ");
}

function resultRows() {
  const catalog = new Map(data.catalog.map((item) => [item.case, item]));
  const selected = data.runs.find((run) => run.id === controls.run.value);
  if (selected) return selected.cases.map((row) => ({ ...catalog.get(row.case), ...row, run: selected }));
  const baseline = controls.run.value === "baseline";
  const included = new Set(data.baseline_progress?.run_ids ?? []);
  const latest = latestCaseRows(data.runs.filter((run) => !baseline || included.has(run.id)));
  return data.catalog.map((item) => ({ ...item, modes: {}, ...latest.get(item.case) }));
}

function rowTab(row) {
  if (row.group === "ops" || row.group === "runtime") return "operators";
  return row.workload_mode === "train" ? "training" : "inference";
}

function fillGroupOptions() {
  if (!["inference", "training", "operators"].includes(activeTab)) return;
  const byGroup = Map.groupBy(resultRows().filter((row) => rowTab(row) === activeTab), (row) => row.group);
  fillOptions(controls.group, [...byGroup].map(([group, rows]) => [
    group, (groupNames[group] ?? group) + " · " + formatSpeedup(summarize(rows).geomean),
  ]));
}

function selectTab(tab) {
  activeTab = tab;
  if (tabFromHash() !== tab) history.pushState(null, "", `#${tab}`);
  const showingResults = tab === "inference" || tab === "training" || tab === "operators";
  for (const id of ["metrics", "result-filters", "result-toolbar"]) {
    byId(id).hidden = !showingResults;
  }
  if (!showingResults) {
    byId("current").hidden = true;
    byId("empty").hidden = true;
  }
  for (const key of tabs) {
    const selected = key === tab;
    byId(key + "-tab").setAttribute("aria-selected", String(selected));
    byId(key + "-tab").tabIndex = selected ? 0 : -1;
    byId(key + "-panel").hidden = !selected;
  }
  fillGroupOptions();
  renderPriority();
  render();
  if (tab === "history" && data.catalog.length) commitHistory.refresh();
  if (tab === "operators") operatorsView.refresh();
}

function openHistory(key, kind) {
  selectTab("history");
  commitHistory.open(key, kind);
}

function linkHistoryRow(line, key, kind) {
  line.classList.add("history-row");
  line.addEventListener("click", (event) => {
    if (!event.target.closest("button, input, label, a, select")) openHistory(key, kind);
  });
}

function weightFor(model) {
  return data.priorities?.weights[model] ?? 0;
}

function renderPriority() {
  const bar = byId("priority");
  if (!weightsEnabled || activeTab === "history" || !data.priorities) {
    bar.hidden = true;
    bar.textContent = "";
    return;
  }
  const current = data.priorities.current;
  const message = current
    ? `当前处理权重 ${current.weight} · ${current.models.length} 个模型`
    : "全部模型已通过正式测速且快于 PyTorch";
  bar.textContent = [message, weightMessage].filter(Boolean).join(" · ");
  bar.hidden = false;
}

function saveWeight(model, input) {
  if (!input.reportValidity()) {
    input.value = weightFor(model);
    return;
  }
  const weight = input.valueAsNumber;
  if (weight === Number(input.defaultValue)) return;
  input.defaultValue = String(weight);
  pendingWrites++;
  weightVersion++;
  weightMessage = "正在保存权重";
  renderPriority();

  writes = writes.then(async () => {
    try {
      const response = await fetch("/api/priorities", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, weight, platform: activePlatform || undefined }),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      data.priorities = await response.json();
      weightMessage = `${model} 权重已保存`;
    } catch (error) {
      weightMessage = `${model} 权重保存失败（${error.message}）`;
      input.defaultValue = String(weightFor(model));
      input.value = input.defaultValue;
    } finally {
      pendingWrites--;
      if (pendingWrites) weightMessage = "正在保存权重";
      renderPriority();
      render();
    }
  });
}

function weightControl(model) {
  const label = textElement("label", "权重", "model-weight");
  const input = document.createElement("input");
  input.type = "number";
  input.min = "0";
  input.step = "any";
  input.required = true;
  input.inputMode = "decimal";
  input.defaultValue = String(weightFor(model));
  input.setAttribute("aria-label", `${model} 权重`);
  input.addEventListener("change", () => saveWeight(model, input));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") input.blur();
  });
  input.addEventListener("blur", () => setTimeout(render, 0));
  label.append(input);
  return label;
}

function trainingConfig(row) {
  if (row.workload_mode !== "train") return null;
  const cardLabel = row.ranks === 2 ? "双卡训练" : "单卡训练";
  const batch = row.batch_per_gpu;
  if (!batch) return { label: cardLabel };
  const globalBatch = row.ranks * batch;
  const label = `${cardLabel} · 每卡批量 ${batch} · 全局批量 ${globalBatch}`;
  return { globalBatch, label };
}

function showDetail(row) {
  const dialog = byId("detail");
  byId("detail-title").textContent = row.case;
  const jittorVer = row.jittor_version
    ? `Jittor ${row.jittor_version}${row.jittor_cuda_version ? ` (CUDA ${row.jittor_cuda_version})` : ""}`
    : "";
  const metadata = [
    row.run?.id, row.round ? `第 ${row.round} 轮` : "",
    row.torch_version ? `PyTorch ${row.torch_version}` : "",
    jittorVer,
    row.sha ? `SHA ${row.sha.slice(0, 12)}` : "",
    row.dirty ? "含本地改动" : "",
    row.statistic === "mean" ? "平均值" : row.statistic ? "中位数" : "",
    trainingConfig(row)?.label,
  ];
  byId("detail-meta").textContent = metadata.filter(Boolean).join(" · ");
  const limit = Math.max(1, ...Object.values(row.modes).map((mode) => mode.ms ?? 0));
  const labels = { ...modeNames };
  if (row.modes.jittor_compiled || row.modes.jittor_eager) {
    delete labels.jittor;
    for (const [key, label] of Object.entries(jittorModeNames)) {
      if (row.modes[key]) labels[key] = label;
    }
  }
  const modes = Object.entries(labels).map(([key, label]) => {
    const mode = row.modes[key];
    const block = textElement("div", "", "mode-detail");
    const title = textElement("div", "", "mode-head");
    const unit = row.workload_mode === "train" ? "ms/步" : "ms/次";
    const elapsed = mode?.ms != null ? `${mode.ms.toFixed(3)} ${unit}` : (states[mode?.status] ?? "待测速");
    title.append(textElement("strong", label), textElement("span", elapsed));
    block.append(title);
    if (mode?.ms != null) {
      const bar = textElement("span", "", `bar ${key.startsWith("jittor") ? "jittor" : key}`);
      bar.style.width = `${100 * mode.ms / limit}%`;
      bar.setAttribute("aria-hidden", "true");
      block.append(bar);
    }
    const detail = [
      mode?.execution, mode?.gpu,
      mode?.peak_vram_gb != null ? `峰值显存 ${mode.peak_vram_gb.toFixed(2)} GB` : "",
      mode?.compile_warmup_s != null ? `首编/预热 ${mode.compile_warmup_s.toFixed(2)} s` : "",
      mode?.graphs ? `${mode.graphs} 个编译图` : "", mode?.error,
    ];
    if ((key === "compiled" && row.compiled_parity === false) || mode?.comparable === false) detail.push("输出校验未通过");
    if (key === row.jittor_selected_mode && mode?.comparable === true) detail.push("用于速度对比");
    const details = detail.filter(Boolean).join(" · ");
    if (details) block.append(textElement("p", details));
    const check = mode?.parity_details;
    if (check?.same_inputs === false) block.append(textElement("p", "输入或初始权重校验不同"));
    if (check?.same_dependencies === false) block.append(textElement("p", "依赖版本不同"));
    if (check?.parity_error) block.append(textElement("p", check.parity_error));
    for (const loss of check?.loss_errors ?? []) {
      const message = loss.parity_error ??
        `第 ${loss.first_step + 1} 步损失首次超差，参考 ${loss.reference_loss.toPrecision(5)}，实测 ${loss.candidate_loss.toPrecision(5)}`;
      block.append(textElement("p", `Rank ${loss.rank} · ${message}`));
    }
    const entries = Object.entries(check?.output_errors ?? {});
    const mismatches = entries.filter(([, error]) => !error.parity);
    const shownErrors = mismatches.length ? mismatches : entries.slice(0, 2);
    for (const [field, error] of shownErrors.slice(0, 4)) {
      const parts = [];
      const absDiff = error.max_abs_diff ?? error.max_abs;
      if (absDiff != null) parts.push(`max_abs=${absDiff.toPrecision(4)}`);
      if (error.max_rel_diff != null) parts.push(`max_rel=${error.max_rel_diff.toPrecision(4)}`);
      if (error.cosine_similarity != null) parts.push(`cos=${error.cosine_similarity.toFixed(6)}`);
      if (error.elements_outside_tolerance != null && error.elements_outside_tolerance > 0) {
        parts.push(`超差 ${error.elements_outside_tolerance}/${error.elements}`);
      }
      const description = parts.length ? parts.join(" · ") : "形状或类型不同";
      block.append(textElement("p", `${field} · ${description}`));
    }
    if (mismatches.length > 4) {
      block.append(textElement("p", `还有 ${mismatches.length - 4} 个输出超差`));
    }
    return block;
  });
  byId("detail-modes").replaceChildren(...modes);
  dialog.showModal();
}

function modeCell(mode, training) {
  const label = mode?.ms != null ? mode.ms.toFixed(3) : (mode?.status === "oom" ? "OOM" : "—");
  const cell = textElement("td", label);
  if (mode?.error) cell.title = mode.error;
  else if (mode?.status && mode.status !== "ok") cell.title = states[mode.status] ?? mode.status;
  if (mode?.ms == null) cell.className = mode?.status === "oom" ? "failed" : "muted";
  if (training?.globalBatch > 0 && mode?.status === "ok" && mode.ms > 0) {
    const throughput = training.globalBatch * 1000 / mode.ms;
    cell.append(textElement("span", `${throughput.toFixed(1)} 样本/秒`, "sub"));
  }
  const extra = [];
  if (mode?.peak_vram_gb != null) extra.push(`${mode.peak_vram_gb.toFixed(2)} GB`);
  if (mode?.compile_warmup_s != null) extra.push(`预热 ${mode.compile_warmup_s.toFixed(1)}s`);
  if (extra.length) {
    cell.append(textElement("span", extra.join(" · "), "sub"));
  }
  return cell;
}

function formatSpeedup(speedup) {
  return speedup == null ? "—" : speedup.toFixed(2) + "×";
}

function speedupSpan(speedup) {
  return textElement("span", formatSpeedup(speedup),
    speedup == null ? "muted" : speedup > 1 ? "faster" : "slower");
}

function speedupLabel(row) {
  return speedupSpan(effectiveComparison(row)?.speedup);
}

function renderInferenceRow(row) {
  const status = stateOf(row);
  const line = document.createElement("tr");
  const model = document.createElement("td");
  const button = textElement("button", row.case, "model-button");
  button.type = "button";
  button.title = "查看提交历史";
  button.addEventListener("click", () => openHistory(row.case));
  linkHistoryRow(line, row.case);
  const group = groupNames[row.group] ?? row.group ?? "";
  const specText = formatSpec(row);
  const label = [group, specText, row.scope, row.round > 1 ? `第 ${row.round} 轮` : ""]
    .filter(Boolean).join(" · ");
  const sub = textElement("span", label, "sub");
  sub.title = label;
  const heading = textElement("div", "", "model-heading");
  heading.append(button);
  if (weightsEnabled) heading.append(weightControl(row.case));
  model.append(heading, sub);
  if (row.sha) {
    const revision = `Jittor ${row.sha.slice(0, 9)}${row.dirty ? " · 含本地改动" : ""}`;
    model.append(textElement("span", revision, "sub revision"));
  }
  const eager = modeCell(row.modes.eager);
  const compiled = modeCell(row.modes.compiled);
  const comparison = effectiveComparison(row);
  if (comparison?.baseline === "eager") eager.append(textElement("span", "PyTorch 最快基准", "sub"));
  if (comparison?.baseline === "compiled") compiled.append(textElement("span", "PyTorch 最快基准", "sub"));
  const ratio = document.createElement("td");
  ratio.append(speedupLabel(row));
  if (comparison) ratio.append(textElement("span", `对比 PyTorch ${comparison.baseline}`, "sub"));
  const state = document.createElement("td");
  const detail = textElement("button", states[status], `pill ${status} training-detail`);
  detail.type = "button";
  detail.setAttribute("aria-label", `${states[status]} · 查看 ${row.case} 的测速详情`);
  detail.addEventListener("click", () => showDetail(row));
  state.append(detail);
  line.append(model, eager, compiled, modeCell(row.modes.jittor), ratio, state);
  return line;
}

function trainingPairs(rows, separateRounds) {
  const pairs = new Map();
  for (const row of rows) {
    const model = row.training_model ?? row.case;
    const round = separateRounds ? row.round : null;
    const key = JSON.stringify([row.group, model, row.batch_per_gpu ?? null, round]);
    if (!pairs.has(key)) {
      pairs.set(key, { model, group: row.group, batch: row.batch_per_gpu, round, cases: {} });
    }
    pairs.get(key).cases[row.ranks] = row;
  }
  return [...pairs.values()];
}

function trainingCells(row, selectedRun, singleRow = null) {
  if (!row) {
    const cell = textElement("td", selectedRun ? "本批次暂无" : "待补测", "rank-start muted training-missing");
    cell.colSpan = 4;
    return [cell];
  }
  const training = trainingConfig(row);
  const eager = modeCell(row.modes.eager, training);
  eager.classList.add("rank-start");
  const compiled = modeCell(row.modes.compiled, training);
  const baseline = effectiveComparison(row)?.baseline;
  if (baseline === "eager") eager.append(textElement("span", "基准", "sub"));
  if (baseline === "compiled") compiled.append(textElement("span", "基准", "sub"));
  const summary = document.createElement("td");
  summary.append(speedupLabel(row));
  const metaParts = [];
  if (training.globalBatch) metaParts.push(`全局批量 ${training.globalBatch}`);
  if (row.strategy && row.ranks > 1) metaParts.push(row.strategy);
  if (metaParts.length) {
    summary.append(textElement("span", metaParts.join(" · "), "sub"));
  }
  if (row.ranks === 2 && singleRow) {
    const eff = scalingEfficiency(singleRow, row, "jittor");
    if (eff != null) {
      summary.append(textElement("span", `扩展效率 ${(eff * 100).toFixed(1)}%`, "sub"));
    }
  }
  if (row.sha) {
    const revision = `Jittor ${row.sha.slice(0, 9)}${row.dirty ? " · 含本地改动" : ""}`;
    summary.append(textElement("span", revision, "sub revision"));
  }
  const status = stateOf(row);
  const button = textElement("button", states[status], `pill ${status} training-detail`);
  button.type = "button";
  button.setAttribute("aria-label", `${training.label} · ${states[status]} · 查看记录`);
  button.addEventListener("click", () => showDetail(row));
  summary.append(button);
  const trend = textElement("button", "历史", "plain rank-history");
  trend.type = "button";
  trend.setAttribute("aria-label", `查看 ${row.case} 的提交历史`);
  trend.addEventListener("click", () => openHistory(row.case));
  summary.append(trend);
  return [eager, compiled, modeCell(row.modes.jittor, training), summary];
}

function renderTrainingRow(pair, selectedRun) {
  const line = document.createElement("tr");
  const model = document.createElement("td");
  const sampleRow = pair.cases[1] ?? pair.cases[2];
  const specText = sampleRow ? formatSpec(sampleRow) : "";
  const description = [
    groupNames[pair.group] ?? pair.group,
    specText,
    pair.batch ? `每卡批量 ${pair.batch}` : "",
    pair.round ? `第 ${pair.round} 轮` : "",
  ].filter(Boolean).join(" · ");
  const heading = textElement("div", "", "model-heading");
  const button = textElement("button", pair.model, "model-button");
  button.type = "button";
  button.title = "查看模型提交历史";
  button.addEventListener("click", () => openHistory(pair.model, "model"));
  linkHistoryRow(line, pair.model, "model");
  heading.append(button);
  if (weightsEnabled) heading.append(weightControl(pair.model));
  model.append(heading, textElement("span", description, "sub"));
  line.append(model, ...trainingCells(pair.cases[1], selectedRun), ...trainingCells(pair.cases[2], selectedRun, pair.cases[1]));
  return line;
}

function sortRows(rows, speedup, model) {
  return sortResultRows(rows, {
    sort,
    weightsEnabled,
    speedup,
    weightOf: (item) => weightFor(model(item)),
  });
}

function renderQueueTask(task) {
  const row = document.createElement("li");
  const model = textElement("div", "", "model-heading");
  model.append(textElement("strong", task.model));
  if (weightsEnabled) model.append(weightControl(task.model));
  const specs = textElement("div", "", "queue-specs");
  const remaining = task.pending_cases;
  specs.append(textElement("span", `${remaining.length}/${task.total_cases} 项规格待处理`, "queue-batch"));
  if (remaining.length > 1 || remaining[0] !== task.model) {
    const list = textElement("ul", "", "queue-cases");
    list.append(...remaining.map((preset) => textElement("li", preset)));
    specs.append(list);
  }
  row.append(model, specs);
  return row;
}

function renderQueue() {
  if (!data.priorities) return;
  if (!weightsEnabled) {
    const tasks = data.priorities.queue.flatMap((group) => group.models);
    if (!tasks.length) {
      byId("queue-tasks").replaceChildren(textElement("p", "没有待处理的模型。", "empty"));
      return;
    }
    const section = textElement("section", "", "queue-group");
    const heading = textElement("div", "", "queue-heading");
    heading.append(textElement("h2", "待处理模型"), textElement("span", `${tasks.length} 个模型`, "queue-batch"));
    const models = textElement("ul", "", "queue-models");
    for (const task of tasks) models.append(renderQueueTask(task));
    section.append(heading, models);
    byId("queue-tasks").replaceChildren(section);
    return;
  }
  const groups = data.priorities.queue.map((group, position) => {
    const section = textElement("section", "", "queue-group");
    const heading = textElement("div", "", "queue-heading");
    heading.append(textElement("h2", `权重 ${group.weight}`),
      textElement("span", `${position === 0 ? "当前批次 · " : ""}${group.models.length} 个模型`, "queue-batch"));
    const models = textElement("ul", "", "queue-models");
    for (const task of group.models) models.append(renderQueueTask(task));
    section.append(heading, models);
    return section;
  });
  byId("queue-tasks").replaceChildren(...(groups.length ? groups : [
    textElement("p", "没有待处理的模型。", "empty"),
  ]));
}

function render() {
  if (activeTab === "history") return;
  if (pendingWrites || document.activeElement?.matches(".model-weight input")) return;
  if (activeTab === "queue") {
    renderQueue();
    return;
  }
  const all = resultRows().filter((row) => rowTab(row) === activeTab);
  const query = controls.search.value.trim().toLocaleLowerCase();
  const matches = (row) => {
    const words = [row.case, row.training_model, row.scope, groupNames[row.group]]
      .filter(Boolean).join(" ").toLocaleLowerCase();
    const selectedStatus = controls.status.value;
    const statusMatches = !selectedStatus ||
      (selectedStatus === "slower" ? effectiveComparison(row)?.speedup <= 1 : stateOf(row) === selectedStatus);
    return (!controls.group.value || row.group === controls.group.value)
      && statusMatches && words.includes(query);
  };
  let rows;
  if (activeTab === "training") {
    const selectedRun = data.runs.some((run) => run.id === controls.run.value);
    const pairs = trainingPairs(all, selectedRun).filter((pair) => Object.values(pair.cases).some(matches));
    rows = sortRows(pairs, (pair) => {
      const speedups = Object.values(pair.cases).map((row) => effectiveComparison(row)?.speedup)
        .filter((speedup) => speedup != null);
      return speedups.length ? Math.min(...speedups) : null;
    }, (pair) => pair.model);
    byId("training-rows").replaceChildren(...rows.map((pair) => renderTrainingRow(pair, selectedRun)));
    byId("visible-rows").textContent = `${rows.length} 个训练配置 · ms/步`;
  } else if (activeTab === "operators") {
    rows = sortRows(all.filter(matches), (row) => effectiveComparison(row)?.speedup, (row) => row.case);
    byId("operators-rows").replaceChildren(...rows.map(renderInferenceRow));
    byId("operators-table-wrap").hidden = rows.length === 0;
    byId("visible-rows").textContent = `${rows.length} 项核心算子 / 运行时微基准 · ms/次`;
  } else {
    rows = sortRows(all.filter(matches), (row) => effectiveComparison(row)?.speedup, (row) => row.case);
    byId("inference-rows").replaceChildren(...rows.map(renderInferenceRow));
    byId("visible-rows").textContent = `${rows.length} 项推理 · ms/次`;
  }
  byId("empty").hidden = activeTab === "operators" || rows.length > 0;
  byId("empty").textContent = "当前筛选没有匹配的结果";
  const totals = summarize(all.filter((row) => !controls.group.value || row.group === controls.group.value));
  byId("count-models").textContent = totals.total;
  byId("count-faster").textContent = totals.faster;
  byId("count-slower").textContent = totals.slower;
  byId("count-pending").textContent = totals.pending;
  byId("geomean").textContent = formatSpeedup(totals.geomean);
  const envNode = byId("env-versions");
  if (envNode) {
    const selectedRunObj = data.runs.find((run) => run.id === controls.run.value)
      ?? data.runs.find((run) => run.versions?.torch || run.versions?.jittor);
    const v = selectedRunObj?.versions ?? {};
    const isAscend = (activePlatform || "").startsWith("ascend");
    const tLabel = v.torch
      ? (isAscend ? `torch_npu / PyTorch ${v.torch}` : `PyTorch ${v.torch}`)
      : (isAscend ? "torch_npu (未记录)" : "PyTorch 2.11.0+cu128");
    const jLabel = v.jittor
      ? `Jittor ${v.jittor}${v.jittor_cuda ? (isAscend ? ` (CANN ${v.jittor_cuda})` : ` (CUDA ${v.jittor_cuda})`) : ""}`
      : (isAscend ? "Jittor ACL (未记录)" : "Jittor 2.0.2 (CUDA 12.8)");
    envNode.textContent = `框架版本：${tLabel} · ${jLabel}`;
  }
  const current = byId("current");
  const progress = data.baseline_progress;
  const baseline = controls.run.value === "baseline";
  const active = data.runs.filter((run) => run.current && (
    !controls.run.value || run.id === controls.run.value || (baseline && progress?.run_ids.includes(run.id))
  ));
  const messages = active.map((run) => {
    const step = run.current;
    const label = step.jittor_mode ? jittorModeNames[`jittor_${step.jittor_mode}`]
      : modeNames[step.torch_mode ?? step.runtime] ?? step.runtime;
    const finished = run.finished_cases ?? 0;
    return textElement("div", `运行中 · ${run.name} · ${finished}/${run.planned?.length ?? 0} · ${step.case} · ${label}`);
  });
  if (progress && (!controls.run.value || baseline)) {
    messages.unshift(textElement("div", `CUDA 全量复测 ${progress.sha.slice(0, 9)} · 已有结果 ${progress.finished}/${progress.total} · 批次尚无结果 ${progress.not_started}`));
  }
  current.hidden = messages.length === 0;
  current.replaceChildren(...messages);
}

let refreshSeq = 0;
async function refresh() {
  const seq = ++refreshSeq;
  const reqPlatform = activePlatform;
  requesting = true;
  const connection = byId("connection");
  const label = connection.querySelector("span");
  try {
    const startedAt = weightVersion;
    const platQs = reqPlatform ? `?platform=${encodeURIComponent(reqPlatform)}` : "";
    const response = await fetch(`/api/results${platQs}`, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const snapshot = await response.json();
    if (seq !== refreshSeq) return;
    if (pendingWrites || weightVersion !== startedAt) snapshot.priorities = data.priorities;
    const timelineChanged = snapshot.runs.length !== data.runs.length ||
      snapshot.runs[0]?.updated !== data.runs[0]?.updated;
    if (JSON.stringify(snapshot.catalog) !== JSON.stringify(data.catalog)) commitHistory.setCatalog(snapshot.catalog);
    data = snapshot;
    if (snapshot.active_platform) activePlatform = snapshot.active_platform;
    commitHistory.setPlatform(activePlatform);
    operatorsView.setPlatform(activePlatform);
    const platSelect = byId("platform");
    if (platSelect && Array.isArray(snapshot.platforms) && snapshot.platforms.length) {
      const opts = snapshot.platforms.map((p) => new Option(
        `${p.label} (${p.run_count} 批次 · ${p.opinfo_count} OpInfo)`,
        p.id,
      ));
      platSelect.replaceChildren(...opts);
      platSelect.value = activePlatform;
    }
    const heading = byId("platform-heading");
    const subtitle = byId("platform-subtitle");
    if (heading && subtitle) {
      const isAscend = activePlatform.startsWith("ascend");
      heading.textContent = isAscend ? `${activePlatform.toUpperCase()} 模型性能` : "CUDA 模型性能";
      subtitle.textContent = isAscend
        ? "昇腾平台独立统计（严格与 CUDA 隔离），纳入通过 NPU 独占证明与零 fallback 校验的双框架对照结果。"
        : "正式统计只纳入三路校验通过并有 GPU 独占证明的结果。历史原始耗时可在表中查看。";
    }
    renderPriority();
    const runs = data.runs.map((run) => [
      run.id, `${run.name} · ${dateFormat.format(new Date(run.updated * 1000))}`,
    ]);
    if (data.baseline_progress) runs.unshift(["baseline", "本轮 CUDA 全量复测"]);
    fillOptions(controls.run, runs);
    fillGroupOptions();
    connection.classList.remove("disconnected");
    label.textContent = `更新于 ${dateFormat.format(new Date())}`;
    render();
    if (activeTab === "history" && timelineChanged) commitHistory.refresh();
    if (activeTab === "operators") operatorsView.refresh();
  } catch (error) {
    connection.classList.add("disconnected");
    label.textContent = "暂时无法刷新";
    label.title = error.message;
  } finally {
    requesting = false;
  }
}

const platformControl = byId("platform");
if (platformControl) {
  platformControl.addEventListener("change", () => {
    activePlatform = platformControl.value;
    commitHistory.setPlatform(activePlatform);
    operatorsView.setPlatform(activePlatform);
    refresh();
  });
}
for (const control of Object.values(controls)) {
  control.addEventListener(control.type === "search" ? "input" : "change", () => {
    if (control === controls.run) fillGroupOptions();
    render();
  });
}
for (const tab of tabs) {
  const button = byId(tab + "-tab");
  button.addEventListener("click", () => selectTab(tab));
  button.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const offset = event.key === "ArrowLeft" ? -1 : 1;
    const adjacent = (tabs.indexOf(tab) + offset + tabs.length) % tabs.length;
    const next = event.key === "Home" ? tabs[0] : event.key === "End" ? tabs.at(-1) : tabs[adjacent];
    selectTab(next);
    byId(next + "-tab").focus();
  });
}
byId("sort").addEventListener("click", () => {
  sort = sort === 1 ? -1 : 1;
  byId("sort").textContent = sort === 1 ? "加速比 ↓" : "加速比 ↑";
  render();
});
const weightsToggle = byId("toggle-weights");
weightsToggle.checked = weightsEnabled;
weightsToggle.addEventListener("change", () => {
  weightsEnabled = weightsToggle.checked;
  saveWeightsEnabled(weightsEnabled);
  renderPriority();
  render();
});
byId("refresh").addEventListener("click", refresh);
window.addEventListener("hashchange", () => selectTab(tabFromHash()));
selectTab(activeTab);
refresh();
setInterval(refresh, 15000);
