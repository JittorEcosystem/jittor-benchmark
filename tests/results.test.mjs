import assert from 'node:assert/strict';
import test from 'node:test';
import { isTorchOomJittorOk, latestCaseRows, pairedModeSpeedups, resultState, scalingEfficiency, sortResultRows, summarize } from '../dashboard/static/results.mjs';

function result(name, speedup, round = 1) {
  return { case: name, round, official: speedup == null ? null : { speedup } };
}

test('counts every preset once using the latest round and computes the geomean of eligible results', () => {
  const rows = [
    result('fast', 2), result('slow', 0.25), result('tie', 1),
    result('last-round', 3), result('last-round', null, 2), result('pending', null),
  ];
  const summary = summarize(rows);
  assert.equal(summary.total, 5);
  assert.equal(summary.faster, 1);
  assert.equal(summary.slower, 2);
  assert.equal(summary.pending, 2);
  assert.equal(summary.faster + summary.slower + summary.pending, summary.total);
  assert.equal(summary.geomean, Math.cbrt(0.5));
  assert.equal(summarize([rows[5]]).geomean, null);
});

test('computes dual-GPU scaling efficiency from total throughput', () => {
  const single = { batch_per_gpu: 64, modes: { jittor: { status: 'ok', ms: 100 } } };
  const dual = { batch_per_gpu: 64, modes: { jittor: { status: 'ok', ms: 125 } } };
  assert.ok(Math.abs(scalingEfficiency(single, dual) - 0.8) < 1e-9);
  assert.equal(scalingEfficiency(single, { batch_per_gpu: 64, modes: { jittor: { status: 'failed', ms: null } } }), null);
});

test('detects PyTorch OOM with Jittor success separately from generic failures', () => {
  assert.equal(isTorchOomJittorOk({
    modes: { eager: { status: 'oom' }, compiled: { status: 'oom' }, jittor: { status: 'ok', ms: 12.5 } },
  }), true);
  assert.equal(isTorchOomJittorOk({
    modes: { eager: { status: 'oom' }, compiled: { status: 'failed' }, jittor: { status: 'ok', ms: 12.5 } },
  }), false);
  assert.equal(isTorchOomJittorOk({
    modes: { eager: { status: 'oom' }, jittor: { status: 'oom' } },
  }), false);
});

test('uses the selected three-way comparison for the preset status', () => {
  const ok = { status: 'ok' };
  const failed = { status: 'failed' };
  const modes = { eager: ok, compiled: ok, jittor: ok, jittor_compiled: failed, jittor_eager: ok };
  assert.equal(resultState({ modes, official: { speedup: 1.02 } }), 'complete');
  assert.equal(resultState({ modes, compiled_parity: false }), 'mismatch');
  assert.equal(resultState({ modes: { ...modes, jittor: failed } }), 'failed');
  assert.equal(resultState({ modes, gpu_exclusive: false }), 'unverified');
});

test('sorts attempts by the preset completion time within each batch', () => {
  const older = { id: 'batch', updated: 40, cases: [{ ...result('qwen', null), finished_at: 10 }] };
  const newer = { id: 'recheck', updated: 20, cases: [{ ...result('qwen', 1.03), finished_at: 20 }] };
  assert.equal(latestCaseRows([older, newer]).get('qwen').run.id, 'recheck');
});

test('computes same-mode eager and compiled speedups separately', () => {
  const row = {
    modes: {
      eager: { status: 'ok', ms: 10 },
      compiled: { status: 'ok', ms: 5 },
      jittor_eager: { status: 'ok', ms: 12.5 },
      jittor_compiled: { status: 'ok', ms: 4 },
      jittor: { status: 'ok', ms: 4, execution: 'cuda-graph' },
    },
  };
  const paired = pairedModeSpeedups(row);
  assert.ok(Math.abs(paired.eager - 0.8) < 1e-9);
  assert.ok(Math.abs(paired.compiled - 1.25) < 1e-9);

  const trainRow = {
    modes: {
      eager: { status: 'ok', ms: 40 },
      compiled: { status: 'ok', ms: 22 },
      jittor: { status: 'ok', ms: 20, execution: 'compiled-step' },
    },
  };
  const trainPaired = pairedModeSpeedups(trainRow);
  assert.equal(trainPaired.eager, null);
  assert.ok(Math.abs(trainPaired.compiled - 1.1) < 1e-9);
});

import { filterOpinfoRows, sortOpinfoRows } from '../dashboard/static/operators.mjs';

test('filters and sorts OpInfo operator sweep rows', () => {
  const rows = [
    { name: 'add', domain: 'pointwise_binary', shape: '(1024,)', status: 'ok', torch_ms: 0.2, jittor_ms: 0.1, speedup: 2.0, agree: true },
    { name: 'svd', domain: 'linalg', shape: '(64, 64)', status: 'ok', torch_ms: 1.0, jittor_ms: 2.0, speedup: 0.5, agree: false },
    { name: 'rfft', domain: 'fft', shape: '(256,)', status: 'error', torch_ms: null, jittor_ms: null, speedup: null, error: 'boom' },
    { name: 'skip_me', domain: 'linalg', shape: '', status: 'skipped', torch_ms: null, jittor_ms: null, speedup: null, reason: 'none' },
  ];
  assert.deepEqual(filterOpinfoRows(rows, { domain: 'linalg' }).map((r) => r.name), ['svd', 'skip_me']);
  assert.deepEqual(filterOpinfoRows(rows, { status: 'faster' }).map((r) => r.name), ['add']);
  assert.deepEqual(filterOpinfoRows(rows, { status: 'slower' }).map((r) => r.name), ['svd']);
  assert.deepEqual(filterOpinfoRows(rows, { status: 'mismatch' }).map((r) => r.name), ['svd']);
  assert.deepEqual(filterOpinfoRows(rows, { status: 'error' }).map((r) => r.name), ['rfft']);
  assert.deepEqual(filterOpinfoRows(rows, { query: '64, 64' }).map((r) => r.name), ['svd']);
  assert.deepEqual(sortOpinfoRows(rows, 'speedup-asc').map((r) => r.name), ['svd', 'add', 'rfft', 'skip_me']);
  assert.deepEqual(sortOpinfoRows(rows, 'speedup-desc').map((r) => r.name), ['add', 'svd', 'rfft', 'skip_me']);
  assert.deepEqual(sortOpinfoRows(rows, 'torch-desc').map((r) => r.name), ['svd', 'add', 'rfft', 'skip_me']);
});

test('sorts rows by priority weights only when weights are enabled', () => {
  const weights = { a: 0, b: 100, c: 50 };
  const rows = [
    result('a', 1.5),
    result('b', 1.1),
    result('c', null),
  ];
  const opts = { speedup: (row) => row.official?.speedup, weightOf: (row) => weights[row.case] ?? 0 };
  assert.deepEqual(sortResultRows(rows, { ...opts, sort: 0, weightsEnabled: false }).map((r) => r.case), ['a', 'b', 'c']);
  assert.deepEqual(sortResultRows(rows, { ...opts, sort: 0, weightsEnabled: true }).map((r) => r.case), ['b', 'c', 'a']);
  assert.deepEqual(sortResultRows(rows, { ...opts, sort: 1, weightsEnabled: true }).map((r) => r.case), ['a', 'b', 'c']);
  assert.deepEqual(sortResultRows(rows, { ...opts, sort: -1, weightsEnabled: false }).map((r) => r.case), ['b', 'a', 'c']);
});
