from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dashboard.priorities import official_comparison, priority_schedule, read_weights, set_weight, valid_weight


def compared(case, round_number=1, speedup=2):
    return {"case": case, "round": round_number,
            "official": {"speedup": speedup} if speedup is not None else None}


class PrioritiesTest(unittest.TestCase):
    def test_official_comparison_requires_all_three_modes_and_numerical_evidence(self):
        row = {"gpu_exclusive": True, "modes": {
            "eager": {"status": "ok", "ms": 4},
            "compiled": {"status": "ok", "ms": 2, "comparable": True, "parity": True},
            "jittor": {"status": "ok", "ms": 1, "comparable": True, "parity": True},
        }}
        self.assertEqual(official_comparison(row), {"baseline": "compiled", "baseline_ms": 2, "speedup": 2})
        row["modes"]["eager"]["ms"] = 1
        self.assertEqual(official_comparison(row), {"baseline": "eager", "baseline_ms": 1, "speedup": 1})
        row["gpu_exclusive"] = False
        self.assertIsNone(official_comparison(row))
        row["gpu_exclusive"] = True
        row["modes"]["compiled"]["parity"] = False
        self.assertIsNone(official_comparison(row))
        row["modes"]["compiled"]["parity"] = None
        self.assertIsNone(official_comparison(row))
        row["modes"]["compiled"]["parity"] = True
        row["modes"]["jittor"]["comparable"] = False
        self.assertIsNone(official_comparison(row))
        del row["modes"]["jittor"]
        self.assertIsNone(official_comparison(row))

    def test_equal_weights_form_one_group_and_block_the_lower_weight_until_all_pass(self):
        catalog = [{"case": "A"}, {"case": "B"}, {"case": "C"}]
        weights = {"A": 8, "B": 8, "C": 1}
        tiers = priority_schedule(catalog, [], weights)
        self.assertEqual(tiers["current"]["weight"], 8)
        self.assertEqual([m["model"] for m in tiers["current"]["models"]], ["A", "B"])
        runs = [{"cases": [compared("A"), compared("B", speedup=1)]}]
        tiers = priority_schedule(catalog, runs, weights)
        self.assertEqual([m["model"] for m in tiers["current"]["models"]], ["B"])
        runs.insert(0, {"cases": [compared("B")]})
        self.assertEqual(priority_schedule(catalog, runs, weights)["current"]["weight"], 1)

    def test_same_model_across_card_counts_needs_every_spec_and_round(self):
        catalog = [{"case": "A-r1", "training_model": "A"}, {"case": "A-r2", "training_model": "A"}]
        runs = [{"cases": [compared("A-r1"), compared("A-r2")], "planned_rounds": {"A-r2": 2}}]
        tiers = priority_schedule(catalog, runs, {"A": 2})
        self.assertEqual(tiers["current"]["models"], [
            {"model": "A", "pending_cases": ["A-r2"], "total_cases": 2},
        ])
        runs[0]["cases"].append(compared("A-r2", 2, speedup=None))
        self.assertEqual(priority_schedule(catalog, runs, {})["current"]["weight"], 0)
        runs[0]["cases"][-1] = compared("A-r2", 2)
        self.assertIsNone(priority_schedule(catalog, runs, {})["current"])

    def test_a_later_published_batch_cannot_replace_a_newer_preset_result(self):
        catalog = [{"case": "A"}]
        runs = [
            {"updated": 40, "cases": [dict(compared("A", speedup=None), finished_at=10)]},
            {"updated": 20, "cases": [dict(compared("A"), finished_at=20)]},
        ]
        self.assertIsNone(priority_schedule(catalog, runs, {"A": 1})["current"])

    def test_updates_are_atomic_for_multiple_models_and_weight_zero_returns_to_default(self):
        with TemporaryDirectory() as state:
            path = Path(state) / "priorities.json"
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda index: set_weight(path, str(index), index / 10), range(1, 10)))
            self.assertEqual(read_weights(path), {str(index): index / 10 for index in range(1, 10)})
            set_weight(path, "1", 0)
            self.assertNotIn("1", read_weights(path))
        for invalid in (None, True, -1, float("nan"), float("inf"), "1"):
            self.assertFalse(valid_weight(invalid))


if __name__ == "__main__":
    unittest.main()
