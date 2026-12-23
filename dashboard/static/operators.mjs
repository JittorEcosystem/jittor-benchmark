/**
 * OpInfo full-operator sweep view (230 Torch-compat operators across 26 domains).
 */

export function filterOpinfoRows(rows, { domain = "", status = "", query = "" } = {}) {
  const needle = query.trim().toLocaleLowerCase();
  return rows.filter((row) => {
    if (domain && row.domain !== domain) return false;
    if (status === "faster" && !(row.status === "ok" && row.speedup > 1)) return false;
    if (status === "slower" && !(row.status === "ok" && row.speedup != null && row.speedup <= 1)) return false;
    if (status === "mismatch" && !(row.status === "ok" && row.agree === false)) return false;
    if (status === "skipped" && row.status !== "skipped") return false;
    if (status === "error" && row.status !== "error") return false;
    if (needle) {
      const hay = [row.name, row.domain, row.shape, row.error, row.reason]
        .filter(Boolean).join(" ").toLocaleLowerCase();
      if (!hay.includes(needle)) return false;
    }
    return true;
  });
}

export function sortOpinfoRows(rows, sortKey = "speedup-asc") {
  const numVal = (v, fallback) => (typeof v === "number" && Number.isFinite(v) ? v : fallback);
  return [...rows].sort((a, b) => {
    if (sortKey === "speedup-asc") {
      return numVal(a.speedup, Infinity) - numVal(b.speedup, Infinity) || a.name.localeCompare(b.name);
    }
    if (sortKey === "speedup-desc") {
      return numVal(b.speedup, -Infinity) - numVal(a.speedup, -Infinity) || a.name.localeCompare(b.name);
    }
    if (sortKey === "torch-desc") {
      return numVal(b.torch_ms, -Infinity) - numVal(a.torch_ms, -Infinity) || a.name.localeCompare(b.name);
    }
    if (sortKey === "jittor-desc") {
      return numVal(b.jittor_ms, -Infinity) - numVal(a.jittor_ms, -Infinity) || a.name.localeCompare(b.name);
    }
    return a.name.localeCompare(b.name);
  });
}

function el(tag, text = "", className = "") {
  const node = document.createElement(tag);
  if (text !== "") node.textContent = text;
  if (className) node.className = className;
  return node;
}

function fmtMs(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value >= 100 ? `${value.toFixed(1)} ms` : value >= 1 ? `${value.toFixed(3)} ms` : `${value.toFixed(4)} ms`;
}

function fmtSpeedup(value) {
  return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(2)}×` : "—";
}

export function initOperators() {
  const byId = (id) => document.getElementById(id);
  const runSelect = byId("opinfo-run");
  const domainSelect = byId("opinfo-domain");
  const statusSelect = byId("opinfo-status");
  const sortSelect = byId("opinfo-sort");
  const searchInput = byId("opinfo-search");
  const metaLine = byId("opinfo-meta");
  const summaryGrid = byId("opinfo-summary");
  const domainBar = byId("opinfo-domains");
  const tbody = byId("opinfo-rows");
  const countNode = byId("opinfo-visible");
  const emptyNode = byId("opinfo-empty");
  const tableWrap = byId("opinfo-table-wrap");

  if (!runSelect || !tbody) {
    return { refresh: async () => {}, setPlatform() {} };
  }

  const dateFormat = new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit",
  });

  let runs = [];
  let loading = false;
  let platformFilter = "";

  function activeRun() {
    return runs.find((run) => run.id === runSelect.value) ?? runs[0] ?? null;
  }

  function renderRunOptions() {
    const previous = runSelect.value;
    if (!runs.length) {
      runSelect.replaceChildren(new Option("暂无 OpInfo 扫描记录", ""));
      runSelect.disabled = true;
      return;
    }
    runSelect.disabled = false;
    const options = runs.map((run) => {
      const shaText = run.sha ? run.sha.slice(0, 9) : "unknown";
      const when = run.updated ? dateFormat.format(new Date(run.updated * 1000)) : "";
      const label = `${run.name} · ${shaText} · ${when}`;
      return new Option(label, run.id);
    });
    runSelect.replaceChildren(...options);
    runSelect.value = runs.some((run) => run.id === previous) ? previous : runs[0].id;
  }

  function renderDomainOptions(run) {
    const previous = domainSelect.value;
    const domains = run?.summary?.domains ?? [];
    const options = [
      new Option(`全部域 (${domains.length})`, ""),
      ...domains.map((d) => new Option(
        `${d.domain} (${d.faster}/${d.compared} · ${fmtSpeedup(d.geomean_speedup)})`,
        d.domain,
      )),
    ];
    domainSelect.replaceChildren(...options);
    domainSelect.value = domains.some((d) => d.domain === previous) ? previous : "";
  }

  function renderSummary(run) {
    if (!run) {
      summaryGrid.replaceChildren();
      domainBar.replaceChildren();
      metaLine.textContent = "尚未导入 OpInfo 扫描记录。运行 python3 runners/run_all_and_update.py --suite opinfo 后即可在此查看全部 230 个算子对比。";
      return;
    }
    const s = run.summary ?? {};
    const v = run.versions ?? {};
    const bits = [
      run.sha ? `Jittor ${run.sha.slice(0, 9)}${run.dirty ? " (含本地改动)" : ""}` : null,
      run.gpu,
      run.device ? `${run.device} · ${run.dtype} · scale=${run.scale}` : null,
      run.execution_mode ? `模式 ${run.execution_mode}` : null,
      run.gpu_exclusive ? "GPU 独占已验证" : "未附带 GPU 独占证明",
      v.torch ? `PyTorch ${v.torch}` : null,
      v.jittor ? `Jittor ${v.jittor}${v.jittor_cuda ? ` (CUDA ${v.jittor_cuda})` : ""}` : null,
    ].filter(Boolean);
    metaLine.textContent = bits.join(" · ");

    const cards = [
      ["OpInfo 总数 / 已对比", `${s.total ?? 0} / ${s.compared ?? 0}`, ""],
      ["Jittor 更快", String(s.faster ?? 0), "faster"],
      ["较慢或持平", String(s.slower ?? 0), s.slower ? "slower" : ""],
      ["差异 / 跳过 / 错误", `${s.mismatches ?? 0} / ${s.skipped ?? 0} / ${s.errors ?? 0}`, (s.mismatches || s.errors) ? "failed" : "muted"],
      ["几何平均 · 中位数", `${fmtSpeedup(s.geomean_speedup)} · ${fmtSpeedup(s.median_speedup)}`, s.geomean_speedup > 1 ? "faster" : "slower"],
    ];
    summaryGrid.replaceChildren(...cards.map(([label, value, cls]) => {
      const card = document.createElement("div");
      card.append(el("span", label), el("strong", value, cls));
      return card;
    }));

    const selectedDomain = domainSelect.value;
    const allChip = el("button", `全部 (${s.compared ?? 0})`, `domain-chip${selectedDomain === "" ? " active" : ""}`);
    allChip.type = "button";
    allChip.addEventListener("click", () => {
      domainSelect.value = "";
      render();
    });
    const chips = (s.domains ?? []).map((dom) => {
      const speedCls = dom.geomean_speedup == null ? "" : dom.geomean_speedup > 1 ? " faster" : " slower";
      const activeCls = dom.domain === selectedDomain ? " active" : "";
      const btn = el("button", "", `domain-chip${activeCls}`);
      btn.type = "button";
      btn.title = dom.slowest_op ? `最慢算子: ${dom.slowest_op} (${fmtSpeedup(dom.slowest_speedup)})` : dom.domain;
      btn.append(
        el("span", dom.domain, "domain-name"),
        el("span", `${dom.faster}/${dom.compared} · ${fmtSpeedup(dom.geomean_speedup)}`, `domain-stat${speedCls}`),
      );
      btn.addEventListener("click", () => {
        domainSelect.value = domainSelect.value === dom.domain ? "" : dom.domain;
        render();
      });
      return btn;
    });
    domainBar.replaceChildren(allChip, ...chips);
  }

  function render() {
    const run = activeRun();
    renderSummary(run);
    if (!run) {
      tableWrap.hidden = true;
      emptyNode.hidden = false;
      emptyNode.textContent = "暂无 OpInfo 算子扫描数据";
      countNode.textContent = "";
      return;
    }
    const filtered = filterOpinfoRows(run.results ?? [], {
      domain: domainSelect.value,
      status: statusSelect.value,
      query: searchInput.value,
    });
    const rows = sortOpinfoRows(filtered, sortSelect.value);
    countNode.textContent = `显示 ${rows.length} / ${(run.results ?? []).length} 个算子`;
    tableWrap.hidden = rows.length === 0;
    emptyNode.hidden = rows.length > 0;
    emptyNode.textContent = "当前筛选没有匹配的 OpInfo 算子";

    tbody.replaceChildren(...rows.map((row) => {
      const tr = document.createElement("tr");
      const nameTd = document.createElement("td");
      nameTd.append(el("strong", row.name));
      const domainTd = el("td", row.domain);
      const shapeTd = el("td", row.shape || "—", "mono-cell");
      const ptTd = el("td", fmtMs(row.torch_ms));
      const jtTd = el("td", fmtMs(row.jittor_ms));
      const spTd = document.createElement("td");
      spTd.append(el(
        "span",
        fmtSpeedup(row.speedup),
        row.speedup == null ? "muted" : row.speedup > 1 ? "faster" : "slower",
      ));
      const firstTd = el("td", fmtMs(row.jittor_first_ms), "muted");
      const statusTd = document.createElement("td");
      if (row.status === "ok") {
        statusTd.append(el(
          "span",
          row.agree === false ? "数值差异" : "通过",
          `pill ${row.agree === false ? "mismatch" : "complete"}`,
        ));
      } else if (row.status === "skipped") {
        const pill = el("span", "跳过", "pill pending");
        if (row.reason) pill.title = row.reason;
        statusTd.append(pill);
      } else {
        const pill = el("span", `错误 (${row.runtime || "unknown"})`, "pill failed");
        if (row.error) pill.title = row.error;
        statusTd.append(pill);
      }
      tr.append(nameTd, domainTd, shapeTd, ptTd, jtTd, spTd, firstTd, statusTd);
      return tr;
    }));
  }

  let opRefreshSeq = 0;
  async function refresh() {
    const seq = ++opRefreshSeq;
    const reqPlatform = platformFilter;
    loading = true;
    try {
      const qs = reqPlatform ? `?platform=${encodeURIComponent(reqPlatform)}` : "";
      const response = await fetch(`/api/opinfo${qs}`, { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      if (seq !== opRefreshSeq) return;
      runs = payload.runs ?? [];
      renderRunOptions();
      renderDomainOptions(activeRun());
      render();
    } catch (error) {
      metaLine.textContent = `无法加载 OpInfo 数据：${error.message}`;
    } finally {
      loading = false;
    }
  }

  runSelect.addEventListener("change", () => {
    renderDomainOptions(activeRun());
    render();
  });
  for (const control of [domainSelect, statusSelect, sortSelect]) {
    control.addEventListener("change", render);
  }
  searchInput.addEventListener("input", render);

  return { refresh, setPlatform(p) { platformFilter = p || ""; } };
}
