from unittest import TestCase

from app.domain.contracts import POLICY, QUERY, RECORDS
from app.domain.engine import evaluate
from app.domain.features import latest, normalize
from app.domain.workflow import apply


class VehicleReadingsTests(TestCase):
    def search(self, patch=None, records=RECORDS):
        return evaluate({**QUERY, **(patch or {})}, records, POLICY, {})

    def test_percent_and_ratio_normalize_to_basis_points(self):
        first, second = (normalize(row["readings"][0], POLICY) for row in RECORDS[:2])
        self.assertEqual((first.health, second.health), (8950, 8751))

    def test_unsupported_schema_is_explicit_without_distance(self):
        pending = self.search({"maximum_price": 76000, "allow_review": True})["items"][0]
        self.assertIsNone(pending["distance_estimate_km"])
        self.assertEqual(pending["warnings"], ["unsupported_schema"])

    def test_late_source_is_ignored_when_reading_earlier_snapshot(self):
        result = self.search({"observed_at": 121})
        self.assertEqual(result["items"][0]["id"], "EV-PEAR")
        self.assertIn("future_observation", result["excluded"])

    def test_under_sampled_new_reading_falls_back_to_earlier_evidence(self):
        raw = RECORDS[0]["readings"][0]
        # 新到一批欠采样摘要：不能靠它的高值冒尖，但旧的合格批次仍可采信。
        feature, warnings = latest([raw, {**raw, "sequence": 13, "samples": 2}], 170, POLICY)
        self.assertEqual(feature.sequence, 12)
        self.assertEqual(warnings, ["under_sampled"])

    def test_under_sampled_only_evidence_is_quarantined(self):
        raw = RECORDS[0]["readings"][0]
        feature, rejected = latest([{**raw, "samples": 2}], 170, POLICY)
        self.assertIsNone(feature)
        self.assertEqual(rejected, ["under_sampled"])

    def test_same_batch_across_stations_is_merged_not_quarantined(self):
        raw = RECORDS[0]["readings"][0]
        # 同序列、多工位、健康结论一致：合并采样数后仍是同一批可信证据。
        feature, warnings = latest([raw, {**raw, "station": "west"}, {**raw, "station": "east"}], 170, POLICY)
        self.assertEqual(feature.sequence, 12)
        self.assertEqual(feature.samples, raw["samples"] * 3)
        self.assertEqual(warnings, [])

    def test_late_same_batch_reading_is_merged_into_vehicle(self):
        raw = RECORDS[0]["readings"][0]
        late = {**raw, "station": "west", "captured": 119}
        feature, warnings = latest([raw, late], 170, POLICY)
        self.assertEqual(feature.sequence, 12)
        self.assertEqual(feature.captured, 120)
        self.assertEqual(feature.samples, raw["samples"] * 2)
        self.assertEqual(warnings, [])

    def test_conflicting_sequence_quarantines_vehicle(self):
        raw = RECORDS[0]["readings"][0]
        # 同序列但健康基点互相矛盾，才退回 conflicting_sequence 复测。
        contradiction = {**raw, "station": "west", "health_percent": "61.00"}
        _, warnings = latest([raw, contradiction], 170, POLICY)
        self.assertEqual(warnings, ["conflicting_sequence"])

    def test_lower_observed_range_controls_result(self):
        self.assertEqual(self.search({"minimum_range": 320})["items"], [])

    def test_bad_query_type_does_not_become_zero(self):
        with self.assertRaises(ValueError):
            self.search({"observed_at": False})

    def test_update_checks_timestamp_and_sequence_independently(self):
        raw = RECORDS[0]["readings"][0]
        payload = {"id": "EV-PEAR", "revision": 1, "received_at": 161}
        for patch in ({"sequence": 11, "captured": 121}, {"sequence": 13, "captured": 119}):
            with self.assertRaises(ValueError):
                apply("record_inspection", {**payload, "reading": {**raw, **patch}}, RECORDS, POLICY, {})

    def test_valid_v2_measurement_reorders_without_changing_older_rows(self):
        cells = {"schema": 2, "sequence": 13, "captured": 155, "capacity_ratio": "0.81", "points": 22, "station": "north"}
        payload = {"id": "EV-PEAR", "revision": 1, "received_at": 160, "reading": cells}
        change = apply("record_inspection", payload, RECORDS, POLICY, {})
        self.assertEqual(len(RECORDS[0]["readings"]), 1)
        self.assertEqual(self.search(records=[*change["changes"], *RECORDS[1:]])["items"][0]["id"], "EV-REED")

    def test_late_same_batch_reading_merges_into_vehicle(self):
        raw = RECORDS[0]["readings"][0]
        late = {**raw, "station": "west"}
        payload = {"id": "EV-PEAR", "revision": 1, "received_at": 165, "reading": late}
        change = apply("record_inspection", payload, RECORDS, POLICY, {})
        updated = change["changes"][0]
        self.assertEqual(len(updated["readings"]), 2)
        feature, warnings = latest(updated["readings"], 170, POLICY)
        self.assertEqual(feature.samples, raw["samples"] * 2)
        self.assertEqual(warnings, [])

    def test_conflicting_same_batch_reading_is_rejected_for_recheck(self):
        raw = RECORDS[0]["readings"][0]
        contradiction = {**raw, "station": "west", "health_percent": "61.00"}
        payload = {"id": "EV-PEAR", "revision": 1, "received_at": 165, "reading": contradiction}
        with self.assertRaisesRegex(ValueError, "互相矛盾"):
            apply("record_inspection", payload, RECORDS, POLICY, {})
