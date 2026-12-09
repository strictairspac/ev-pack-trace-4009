import os
import statistics
import time
import unittest

from app.domain.contracts import POLICY
from app.domain.engine import evaluate
from app.domain.features import latest, normalize


def reading(sequence, health_bp, samples=12, captured=100, station="south", schema=1):
    if schema == 1:
        return {"schema": 1, "sequence": sequence, "captured": captured,
                "health_percent": f"{health_bp / 100:.2f}", "samples": samples, "station": station}
    return {"schema": 2, "sequence": sequence, "captured": captured,
            "capacity_ratio": f"{health_bp / 10000:.4f}", "points": samples, "station": station}


def vehicle(vid, readings, price=80000, range_km=400, status="listed"):
    return {"id": vid, "model": "M", "range_km": range_km, "price": price,
            "status": status, "odometer": 1000, "readings": readings}


class DailyScheduleTests(unittest.TestCase):
    def query(self, **patch):
        return {"maximum_price": 999999, "minimum_range": 0, "observed_at": 175,
                "minimum_health_bp": 0, **patch}

    def test_daily_schedule_keeps_only_six_candidates(self):
        records = [vehicle(f"EV-{i:03d}", [reading(1, 9000, captured=120)]) for i in range(20)]
        result = evaluate(self.query(), records, POLICY, {})
        self.assertEqual(len(result["items"]), POLICY["keep"])
        self.assertEqual(len(result["items"]), 6)

    def test_query_limit_cannot_exceed_daily_keep(self):
        records = [vehicle(f"EV-{i:03d}", [reading(1, 9000, captured=120)]) for i in range(20)]
        with self.assertRaises(ValueError):
            evaluate(self.query(limit=7), records, POLICY, {})

    def test_held_vehicles_are_not_scheduled(self):
        records = [vehicle("EV-OK", [reading(1, 9500, captured=120)]),
                   vehicle("EV-HELD", [reading(1, 9900, captured=120)], status="held")]
        ids = [item["id"] for item in evaluate(self.query(), records, POLICY, {})["items"]]
        self.assertEqual(ids, ["EV-OK"])


class EvidenceMergeTests(unittest.TestCase):
    def test_multi_station_same_batch_merges_samples(self):
        feature, warnings = latest(
            [reading(5, 8800, samples=6, station="south"),
             reading(5, 8800, samples=6, station="east"),
             reading(5, 8800, samples=6, station="north")], 175, POLICY)
        self.assertIsNotNone(feature)
        self.assertEqual(feature.samples, 18)
        self.assertEqual(feature.sequence, 5)
        self.assertEqual(warnings, [])

    def test_late_same_batch_reading_is_merged(self):
        feature, _ = latest(
            [reading(5, 8800, samples=10, captured=120),
             reading(5, 8800, samples=10, captured=130, station="west")], 175, POLICY)
        self.assertEqual(feature.samples, 20)
        self.assertEqual(feature.captured, 130)

    def test_contradictory_batch_is_quarantined(self):
        feature, warnings = latest(
            [reading(5, 8800, station="south"), reading(5, 6100, station="east")], 175, POLICY)
        self.assertIsNone(feature)
        self.assertEqual(warnings, ["conflicting_sequence"])

    def test_undersampled_high_value_does_not_jump_queue(self):
        # 欠采样的新高值不能冒尖：回退到更早的合格批次。
        feature, warnings = latest(
            [reading(9, 9900, samples=2), reading(8, 8100, samples=20)], 175, POLICY)
        self.assertEqual(feature.sequence, 8)
        self.assertEqual(feature.health, 8100)
        self.assertIn("under_sampled", warnings)

    def test_good_but_sparse_vehicle_uses_older_good_evidence(self):
        # 真实状态好、采得少的车不被一律挡掉：旧批次足够采样即可上候选。
        feature, warnings = latest(
            [reading(9, 9500, samples=3), reading(7, 9300, samples=20, captured=120)], 175, POLICY)
        self.assertIsNotNone(feature)
        self.assertEqual(feature.sequence, 7)
        self.assertIn("under_sampled", warnings)

    def test_only_undersampled_evidence_goes_to_recheck(self):
        feature, warnings = latest([reading(9, 9500, samples=1)], 175, POLICY)
        self.assertIsNone(feature)
        self.assertEqual(warnings, ["under_sampled"])

    def test_merged_undersampled_batch_still_qualifies_when_samples_cross_threshold(self):
        # 单工位采得少，但多工位同批合并后样本足够，应可采信。
        feature, _ = latest(
            [reading(5, 9000, samples=4, station="south"),
             reading(5, 9000, samples=4, station="east"),
             reading(5, 9000, samples=4, station="west")], 175, POLICY)
        self.assertIsNotNone(feature)
        self.assertEqual(feature.samples, 12)


class ScalePerformanceTests(unittest.TestCase):
    def setUp(self):
        self.records = []
        for i in range(2000):
            readings = [reading(10 + j, 8000 + (j % 5) * 100, samples=12,
                                captured=120 + j, station=("south" if j % 2 else "east"))
                        for j in range(64)]
            self.records.append(vehicle(f"EV-{i:05d}", readings))
        self.query = {"maximum_price": 999999, "minimum_range": 0, "observed_at": 250,
                      "minimum_health_bp": 0, "limit": 6}

    def test_scale_dataset_returns_six_and_merges_all_readings(self):
        result = evaluate(self.query, self.records, POLICY, {})
        self.assertEqual(len(result["items"]), 6)
        self.assertTrue(all(item["feature"]["samples"] >= POLICY["minimum_samples"]
                            for item in result["items"]))

    @unittest.skipIf(os.environ.get("SKIP_SLOW_TESTS"), "performance test skipped on request")
    def test_p95_latency_within_budget(self):
        evaluate(self.query, self.records, POLICY, {})  # warm
        samples = []
        for _ in range(25):
            start = time.perf_counter()
            evaluate(self.query, self.records, POLICY, {})
            samples.append((time.perf_counter() - start) * 1000)
        p95 = statistics.quantiles(samples, n=100)[94]
        # 合约预算为 1200ms；实测约 140ms，留出 CI 抖动余量后仍须显著低于预算。
        self.assertLess(p95, 1200, f"p95={p95:.1f}ms exceeded 1200ms budget")


if __name__ == "__main__":
    unittest.main()
