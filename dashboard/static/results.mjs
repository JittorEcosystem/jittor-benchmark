export function effectiveComparison(row) {
  if (!row) return null;
  if (row.official) return row.official;
  const proto = row.run?.protocol ?? row.protocol ?? "";
  if (proto.startsWith("paired-") && row.paired) return row.paired;
  return null;
}

export function summarize(rows) {
  const presets = new Map();
  for (const row of rows) {
    const previous = presets.get(row.case);
    if (!previous || (row.round ?? 0) > (previous.round ?? 0)) presets.set(row.case, row);
  }
  let faster = 0;
  let slower = 0;
  let logSum = 0;
  for (const row of presets.values()) {
    const comparison = effectiveComparison(row);
    if (!comparison) continue;
    if (comparison.speedup > 1) faster++;
    else slower++;
    logSum += Math.log(comparison.speedup);
  }
  const compared = faster + slower;
  return {
    total: presets.size, faster, slower, pending: presets.size - compared,
    geomean: compared ? Math.exp(logSum / compared) : null,
  };
}

const EAGER_EXECUTIONS = new Set(["eager", "step-eager", "default"]);
const COMPILED_EXECUTIONS = new Set(["cuda-graph", "compiled-step", "compiled"]);

function modeMs(mode) {
  return mode?.status === "ok" && mode.ms > 0 ? mode.ms : null;
}

export function pairedModeSpeedups(row) {
  const modes = row?.modes ?? {};
  const jtFallback = modes.jittor;
  const jtExec = jtFallback?.execution;
  const jeMode = modes.jittor_eager ?? (EAGER_EXECUTIONS.has(jtExec) ? jtFallback : null);
  const jcMode = modes.jittor_compiled ?? (COMPILED_EXECUTIONS.has(jtExec) ? jtFallback : null);
  const te = modeMs(modes.eager);
  const tc = modeMs(modes.compiled);
  const je = modeMs(jeMode);
  const jc = modeMs(jcMode);
  return {
    eagerMode: jeMode,
    compiledMode: jcMode,
    eager: te != null && je != null ? te / je : null,
    compiled: tc != null && jc != null ? tc / jc : null,
  };
}

export function scalingEfficiency(singleRow, dualRow, mode = "jittor") {
  if (!singleRow || !dualRow) return null;
  const sMode = singleRow.modes?.[mode];
  const dMode = dualRow.modes?.[mode];
  if (sMode?.status !== "ok" || dMode?.status !== "ok") return null;
  if (!(sMode.ms > 0) || !(dMode.ms > 0)) return null;
  const sBatch = singleRow.batch_per_gpu;
  const dBatch = dualRow.batch_per_gpu;
  if (!(sBatch > 0) || !(dBatch > 0)) return null;
  const singleThroughput = sBatch * 1000 / sMode.ms;
  const dualThroughput = (2 * dBatch) * 1000 / dMode.ms;
  const efficiency = dualThroughput / (2 * singleThroughput);
  return Number.isFinite(efficiency) && efficiency > 0 ? efficiency : null;
}

export function isTorchOomJittorOk(row) {
  const modes = row?.modes ?? {};
  if (modes.jittor?.status !== "ok") return false;
  const torchModes = [modes.eager, modes.compiled].filter(Boolean);
  if (!torchModes.length) return false;
  const hasOom = torchModes.some((m) => m.status === "oom");
  const hasOtherFailure = torchModes.some((m) => m.status && m.status !== "ok" && m.status !== "oom");
  return hasOom && !hasOtherFailure;
}

export function resultState(row) {
  if (effectiveComparison(row)) return "complete";
  if (isTorchOomJittorOk(row)) return "torch-oom";
  const { eager, compiled, jittor } = row.modes;
  if (row.parity === false || row.compiled_parity === false ||
      compiled?.parity === false || jittor?.parity === false ||
      jittor?.comparable === false) return "mismatch";
  const modes = [eager, compiled, jittor].filter(Boolean);
  if (modes.some((item) => item.status === "missing-assets" || item.error?.includes("--model-assets"))) {
    return "assets";
  }
  if (modes.some((item) => item.status !== "ok")) return "failed";
  if (row.gpu_exclusive !== true && eager && compiled && jittor) return "unverified";
  return "pending";
}

export function latestCaseRows(runs) {
  const latest = new Map();
  const timeOf = (row, run) => row.finished_at ?? run.updated;
  for (const run of runs) {
    for (const row of [...run.cases].reverse()) {
      const previous = latest.get(row.case);
      if (!previous || timeOf(row, run) > timeOf(previous, previous.run)) {
        latest.set(row.case, { ...row, run });
      }
    }
  }
  return latest;
}

export function sortResultRows(rows, { sort = 0, weightsEnabled = false, speedup, weightOf }) {
  const list = [...rows];
  if (!sort) {
    if (!weightsEnabled || !weightOf) return list;
    return list.sort((left, right) => weightOf(right) - weightOf(left));
  }
  return list.sort((left, right) => {
    const a = speedup(left);
    const b = speedup(right);
    if (a == null) return b == null ? 0 : 1;
    if (b == null) return -1;
    return (b - a) * sort;
  });
}
