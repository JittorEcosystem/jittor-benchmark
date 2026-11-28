"""Commit timelines, preset histories, and benchmark deltas."""

from collections import defaultdict
from math import exp, isclose, isfinite, log

from .priorities import model_name


def result_state(row):
    """Match the dashboard table filters."""
    if row.get("official"):
        return "complete"
    modes = row["modes"]
    eager, compiled, jittor = (modes.get(mode, {}) for mode in ("eager", "compiled", "jittor"))
    torch_statuses = {mode.get("status") for mode in (eager, compiled) if mode.get("status")}
    if jittor.get("status") == "ok" and "oom" in torch_statuses and torch_statuses <= {"ok", "oom"}:
        return "torch-oom"
    if (row.get("parity") is False or row.get("compiled_parity") is False
            or compiled.get("parity") is False or jittor.get("parity") is False
            or jittor.get("comparable") is False):
        return "mismatch"
    present = [mode for mode in (eager, compiled, jittor) if mode]
    if any(mode.get("status") == "missing-assets" or "--model-assets" in (mode.get("error") or "")
           for mode in present):
        return "assets"
    if any(mode.get("status") != "ok" for mode in present):
        return "failed"
    if not row["gpu_exclusive"] and all((eager, compiled, jittor)):
        return "unverified"
    return "pending"


def observations(runs):
    for run in runs:
        for case in reversed(run["cases"]):
            finished = case.get("finished_at")
            yield {**case, "run_id": run["id"], "finished_at": run["updated"] if finished is None else finished}


def latest_rows(runs):
    """Select the same per-preset row as the dashboard results table."""
    latest = {}
    for row in observations(runs):
        key = row["case"]
        if key not in latest or row["finished_at"] > latest[key]["finished_at"]:
            latest[key] = row
    return latest


def summary(rows):
    rows = list(rows)
    official = [row["official"]["speedup"] for row in rows if row.get("official")]
    count = len(official)
    faster = sum(speedup > 1 for speedup in official)
    return {
        "presets_tested": len(rows), "official_count": count, "faster": faster, "slower": count - faster,
        "pending": len(rows) - count, "geomean_speedup": exp(sum(map(log, official)) / count) if count else None,
    }


def timing(value):
    return value if type(value) in (int, float) and isfinite(value) and value > 0 else None


def values(row):
    jittor = row.get("modes", {}).get("jittor", {})
    jittor_ms = timing(jittor.get("ms")) if jittor.get("status") == "ok" else None
    official = row.get("official")
    reference = official or row
    baseline_ms = timing(reference.get("baseline_ms"))
    speedup = timing(baseline_ms / jittor_ms) if baseline_ms and jittor_ms else None
    return jittor_ms, baseline_ms, reference.get("baseline"), speedup


def percent_change(base, head):
    if base is None or head is None:
        return None
    change = (head / base - 1) * 100
    return change if isfinite(change) else None


def compare_rows(base, head, case_order):
    rows = []
    totals = dict.fromkeys(("improved", "regressed", "unchanged", "unavailable"), 0)
    for case in case_order:
        if case not in base and case not in head:
            continue
        before, after = base.get(case, {}), head.get(case, {})
        base_ms, _, _, base_speedup = values(before)
        head_ms, _, _, head_speedup = values(after)
        delta = percent_change(base_ms, head_ms)
        if delta is None:
            change = "unavailable"
        elif isclose(base_ms, head_ms, rel_tol=1e-9):
            change = "unchanged"
        else:
            change = "improved" if delta < 0 else "regressed"
        totals[change] += 1
        rows.append({
            "case": case, "change": change,
            "coverage": "both" if before and after else ("base-only" if before else "head-only"),
            "base_jittor_ms": base_ms, "head_jittor_ms": head_ms, "jittor_ms_delta_pct": delta,
            "base_vs_torch": base_speedup, "head_vs_torch": head_speedup,
            "vs_torch_delta": head_speedup - base_speedup if base_speedup and head_speedup else None,
            "jittor_speedup_change_pct": percent_change(base_speedup, head_speedup),
            "base_official": bool(before.get("official")), "head_official": bool(after.get("official")),
            "base_dirty": before.get("dirty"), "head_dirty": after.get("dirty"),
            "base_status": result_state(before) if before else None,
            "head_status": result_state(after) if after else None,
        })
    totals["presets_tested_in_both"] = sum(row["coverage"] == "both" for row in rows)
    totals["official_pairs"] = sum(row["base_official"] and row["head_official"] for row in rows)
    return rows, totals


class CommitHistory:
    def __init__(self, catalog, runs, commits):
        self.catalog = {item["case"]: item for item in catalog}
        self.commits = {row["sha"]: row for row in commits}
        self.by_commit = defaultdict(dict)
        ranks = {}
        for row in observations(runs):
            sha, case = row.get("sha"), row["case"]
            if sha not in self.commits or case not in self.catalog:
                continue
            key = sha, case
            quality = (bool(row.get("official")), row.get("dirty") is not True,
                       row["finished_at"], row["round"])
            if key not in ranks or quality > ranks[key]:
                self.by_commit[sha][case] = row
                ranks[key] = quality

    def resolve(self, sha):
        if sha in self.commits:
            return sha
        matches = [key for key in self.commits if key.startswith(sha)] if sha else []
        if len(matches) != 1:
            problem = "Ambiguous" if matches else "Unknown"
            raise ValueError(f"{problem} commit SHA {sha!r}")
        return matches[0]

    def timeline(self):
        result = []
        tested = set()
        official = {}
        for sha, commit in self.commits.items():
            rows = self.by_commit[sha]
            tested.update(rows)
            official.update((case, row) for case, row in rows.items() if row.get("official"))
            current = summary(rows.values())
            cumulative = summary(official.values())
            cumulative["presets_tested"] = len(tested)
            cumulative["pending"] = len(tested) - len(official)
            result.append({**commit, **current, **{f"cumulative_{k}": v for k, v in cumulative.items()}})
        return result

    def history(self, *, case=None, model=None):
        if case in self.catalog:
            cases = [case]
        else:
            name = model if case is None else case
            cases = [key for key, preset in self.catalog.items() if model_name(preset) == name]
            if not cases:
                raise ValueError(f"Unknown preset or model {name!r}")
        result = []
        previous = {}
        for sha, commit in self.commits.items():
            for key in cases:
                row = self.by_commit[sha].get(key)
                if row is None:
                    continue
                jittor_ms, baseline_ms, baseline, speedup = values(row)
                result.append({
                    **commit, "case": key, "model": model_name(self.catalog[key]),
                    "finished_at": row["finished_at"], "run_id": row["run_id"], "round": row["round"],
                    "jittor_ms": jittor_ms, "baseline_ms": baseline_ms, "baseline": baseline, "speedup": speedup,
                    "ratio": row["ratio"], "official": row["official"], "status": result_state(row),
                    "dirty": row.get("dirty"), "delta_ms_pct": percent_change(previous.get(key), jittor_ms),
                })
                if jittor_ms is not None:
                    previous[key] = jittor_ms
        return result

    def compare(self, base, head):
        base, head = self.resolve(base), self.resolve(head)
        rows, totals = compare_rows(self.by_commit[base], self.by_commit[head], self.catalog)
        return {"base": self.commits[base], "head": self.commits[head], "summary": totals, "rows": rows}
