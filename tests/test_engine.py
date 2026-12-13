import csv
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIR = os.path.join(REPO_ROOT, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from engine import CampaignEngine
from evaluation.main import evaluate_samples


def _init_mini_dataset(base_dir: str) -> str:
    """Creates a minimal, self-contained SQLite dataset for isolated unit testing."""
    ds = Path(base_dir) / "mini_dataset"
    ds.mkdir(parents=True, exist_ok=True)

    def exec_sql(db_name: str, sql: str) -> None:
        conn = sqlite3.connect(ds / db_name)
        conn.executescript(sql)
        conn.commit()
        conn.close()

    exec_sql(
        "case_scopes.sqlite",
        """
        CREATE TABLE case_scopes (
            scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT,
            audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT,
            language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL
        );
        INSERT INTO case_scopes VALUES
            ('s_open', 'c_test', 'US', 'Seattle', 'aud', 'FB', 'feed', 'm', 'iOS', 'en', '18+', 1, 80.0),
            ('s_zero', 'c_test', 'US', 'Boston',  'aud', 'FB', 'feed', 'm', 'iOS', 'en', '18+', 1, 0.0),
            ('s_inelig', 'c_test', 'US', 'NYC',   'aud', 'FB', 'feed', 'm', 'iOS', 'en', '18+', 0, 100.0);
        """,
    )
    exec_sql(
        "delivery_report.sqlite",
        """
        CREATE TABLE delivery_report (
            delivery_id TEXT PRIMARY KEY, scope_id TEXT, delivery_date TEXT,
            impressions INTEGER, clicks INTEGER, interactions INTEGER,
            video_starts INTEGER, spend_usd REAL, ad_id TEXT
        );
        INSERT INTO delivery_report VALUES
            ('d1', 's_open',   '2026-06-01', 1000, 50, 60, 200, 50.0, 'ad_a'),
            ('d2', 's_zero',   '2026-06-01', 1000, 50, 60, 200, 50.0, 'ad_b'),
            ('d3', 's_open',   '2026-06-10', 1000, 50, 60, 200, 10.0, 'ad_future'),
            ('d4', 's_inelig', '2026-06-01', 1000, 50, 60, 200, 20.0, 'ad_inelig');
        """,
    )
    exec_sql(
        "outcome_reports.sqlite",
        """
        CREATE TABLE outcome_reports (
            report_id TEXT PRIMARY KEY, delivery_id TEXT, event TEXT, stage TEXT,
            count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT
        );
        INSERT INTO outcome_reports VALUES
            ('o1', 'd1', 'order', 'outcome', 10, '2026-06-03', NULL, NULL),
            ('o2', 'd2', 'order', 'outcome', 25, '2026-06-03', NULL, NULL),
            ('o3', 'd3', 'order', 'outcome', 50, '2026-06-12', NULL, NULL),
            ('o4', 'd4', 'order', 'outcome', 50, '2026-06-03', NULL, NULL),
            ('o5', 'd1', 'order', 'outcome', 99, '2026-06-08', NULL, NULL);
        """,
    )
    exec_sql(
        "secondary_reports.sqlite",
        """
        CREATE TABLE secondary_reports (
            report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT,
            numerator INTEGER, denominator INTEGER, window_days INTEGER,
            reported_on TEXT, settles_on TEXT
        );
        INSERT INTO secondary_reports VALUES
            ('sec1', 'd1', 'uninstall_rate', 1, 20, 7, '2026-06-04', NULL),
            ('sec2', 'd2', 'uninstall_rate', 1, 20, 7, '2026-06-04', NULL),
            ('sec3', 'd3', 'uninstall_rate', 0, 20, 7, '2026-06-12', NULL),
            ('sec4', 'd4', 'uninstall_rate', 0, 20, 7, '2026-06-04', NULL),
            ('sec5', 'd1', 'uninstall_rate', 19, 20, 7, '2026-06-09', NULL);
        """,
    )
    exec_sql(
        "ad_limits.sqlite",
        """
        CREATE TABLE ad_limits (
            limit_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT,
            max_spend_usd REAL, remaining_capacity INTEGER,
            effective_on TEXT, reported_on TEXT, reason TEXT
        );
        INSERT INTO ad_limits VALUES
            ('lim_future', 's_open', 'ad_a', 10.0, NULL, '2026-06-09', '2026-06-09', 'Future cap');
        """,
    )
    exec_sql(
        "ab_tests.sqlite",
        """
        CREATE TABLE ab_tests (
            comparison_id TEXT, arm_id TEXT, delivery_id TEXT,
            assignment_method TEXT, changed_element TEXT, held_fixed TEXT,
            reported_on TEXT, PRIMARY KEY (comparison_id, arm_id, delivery_id)
        );
        """,
    )
    exec_sql(
        "video_segment_metrics.sqlite",
        """
        CREATE TABLE video_segment_metrics (
            segment_report_id TEXT PRIMARY KEY, delivery_id TEXT,
            segment_start_ms INTEGER, segment_end_ms INTEGER,
            playbacks_at_start INTEGER, playbacks_at_end INTEGER,
            cta_clicks INTEGER, reported_on TEXT
        );
        """,
    )
    exec_sql(
        "ads.sqlite",
        """
        CREATE TABLE ads (
            ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_copy TEXT,
            cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT
        );
        INSERT INTO ads VALUES
            ('ad_a', 'camp_1', 'First sentence. Second sentence to verify.', 'Install', '', 'campaign', 'BrandX');
        """,
    )
    return str(ds)


class TestCampaignEngine(unittest.TestCase):
    """Unit and regression test suite (compatible with both pytest and unittest)."""

    def test_zero_max_spend_cap_and_as_of_cutoff(self):
        """Ensures max_spend_usd=0.0 is strictly respected and post-cutoff records never leak."""
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _init_mini_dataset(tmp)
            engine = CampaignEngine(dataset_dir=ds_dir, mode="deterministic")
            req = {
                "case_id": "c_test",
                "campaign_id": "camp_1",
                "question": "Allocate $150 across eligible markets.",
                "as_of": "2026-06-05",
                "budget_usd": "150.0",
                "objective": "cost_per_outcome",
                "success_event": "order",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "uninstall_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
            res = engine.process_request(req)
            allocs = json.loads(res["allocations_json"])
            dms = json.loads(res["decision_metrics_json"])

            self.assertEqual(
                allocs,
                [{"ad_variant_id": "ad_a", "scope": {"scope_id": "s_open"}, "allocation_usd": 80.0}],
            )
            self.assertEqual(res["unallocated_budget_usd"], 70.0)

            ad_ids_in_dm = {m["ad_variant_id"] for m in dms}
            self.assertNotIn("ad_future", ad_ids_in_dm)
            self.assertNotIn("ad_inelig", ad_ids_in_dm)
            ad_a_dm = [m for m in dms if m["ad_variant_id"] == "ad_a"][0]
            self.assertEqual(ad_a_dm["primary"]["value"], 5.0)
            self.assertEqual(ad_a_dm["secondary"]["value"], 5.0)

    def test_three_primary_objectives_on_real_dataset(self):
        """Verifies cost_per_outcome, max_confirmed_outcomes, and net_value (ROI ranking)."""
        with open(os.path.join(REPO_ROOT, "dataset/sample_marketing_requests.csv"), encoding="utf-8") as f:
            reqs = {r["case_id"]: r for r in csv.DictReader(f)}

        engine = CampaignEngine(dataset_dir=os.path.join(REPO_ROOT, "dataset"), mode="deterministic")

        # 1. max_confirmed_outcomes
        res03 = engine.process_request(reqs["case_03"])
        dm03 = json.loads(res03["decision_metrics_json"])
        self.assertTrue(
            all(m["primary"]["name"] == "max_confirmed_outcomes" and m["primary"]["unit"] == "count" for m in dm03)
        )
        self.assertEqual(res03["unallocated_budget_usd"], 112.0)

        # 2. net_value with ROI marginal ranking
        res12 = engine.process_request(reqs["case_12"])
        alloc12 = json.loads(res12["allocations_json"])
        self.assertEqual(
            alloc12,
            [
                {"ad_variant_id": "ad_53", "scope": {"scope_id": "scope_101"}, "allocation_usd": 75.0},
                {"ad_variant_id": "ad_53", "scope": {"scope_id": "scope_46"}, "allocation_usd": 50.0},
            ],
        )
        dm12 = json.loads(res12["decision_metrics_json"])
        self.assertTrue(all(m["primary"]["name"] == "net_value" and m["primary"]["unit"] == "USD" for m in dm12))

        # 3. cost_per_outcome with $0 scope cap
        res08 = engine.process_request(reqs["case_08"])
        self.assertEqual(
            json.loads(res08["allocations_json"]),
            [{"ad_variant_id": "ad_36", "scope": {"scope_id": "scope_119"}, "allocation_usd": 82.0}],
        )
        self.assertEqual(res08["unallocated_budget_usd"], 49.0)

    def test_ab_test_analysis_and_budget_feasibility(self):
        """Verifies analyzed A/B test extraction and proposed test budget feasibility (fits_budget + fee)."""
        f_ok = CampaignEngine._compute_test_feasibility("Reserve $25 of media for each arm plus $10 setup fee.", 60.0)
        self.assertEqual(f_ok["estimated_cost_usd"], 60)
        self.assertEqual(f_ok["available_for_test_usd"], 60)
        self.assertTrue(f_ok["fits_budget"])

        f_short = CampaignEngine._compute_test_feasibility("Calculate shortfall against $25-per-arm minimum.", 30.0)
        self.assertEqual(f_short["estimated_cost_usd"], 50)
        self.assertEqual(f_short["available_for_test_usd"], 30)
        self.assertFalse(f_short["fits_budget"])

        with open(os.path.join(REPO_ROOT, "dataset/sample_marketing_requests.csv"), encoding="utf-8") as f:
            reqs = {r["case_id"]: r for r in csv.DictReader(f)}

        engine = CampaignEngine(dataset_dir=os.path.join(REPO_ROOT, "dataset"), mode="deterministic")
        res01 = engine.process_request(reqs["case_01"])
        cmps = json.loads(res01["comparisons_json"])
        analyzed = [c for c in cmps if c["status"] == "analyzed"]
        self.assertEqual(len(analyzed), 1)
        self.assertEqual(analyzed[0]["comparison_id"], "ab-test_01")
        self.assertEqual(analyzed[0]["arms"], ["arm_01", "arm_02"])

    def test_hybrid_mode_mock_api_token_tracking_and_429_fallback(self):
        """Tests hybrid mode with mocked Gemini response, token/cost tracking, and HTTP 429 fallback."""
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = _init_mini_dataset(tmp)

            # 1. Non-creative request in hybrid mode must make ZERO API calls
            engine_no_call = CampaignEngine(dataset_dir=ds_dir, mode="hybrid", api_key="fake-key")
            base_req = {
                "case_id": "c_test",
                "campaign_id": "camp_1",
                "question": "Allocate $150 across eligible markets.",
                "as_of": "2026-06-05",
                "budget_usd": "150.0",
                "objective": "cost_per_outcome",
                "success_event": "order",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "uninstall_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
            engine_no_call.process_request(base_req)
            self.assertEqual(engine_no_call.agent.usage.api_calls, 0)

            # 2. Creative/test request with mocked successful Gemini API response
            creative_req = dict(base_req)
            creative_req["question"] = "Draft a controlled test of the second sentence at $25 per arm."

            fake_api_body = json.dumps({
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps({
                                        "creative_recommendations": [
                                            {
                                                "ad_variant_id": "ad_a",
                                                "element": "second sentence of the copy",
                                                "proposed_change": "Clarify verification step.",
                                            }
                                        ],
                                        "proposed_comparisons": [
                                            {
                                                "status": "proposed",
                                                "comparison_id": None,
                                                "arms": ["A", "B"],
                                                "varied": ["second sentence"],
                                                "held_fixed": ["audience", "placement"],
                                                "decision_rule": "Switch if cost falls and uninstalls <= 10%.",
                                            }
                                        ],
                                        "rationale": "Mocked LLM rationale grounded in Python facts.",
                                    })
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 120},
            }).encode("utf-8")

            class _FakeResp(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            engine_ok = CampaignEngine(dataset_dir=ds_dir, mode="hybrid", api_key="fake-key")
            with patch("urllib.request.urlopen", return_value=_FakeResp(fake_api_body)):
                res = engine_ok.process_request(creative_req)

            self.assertEqual(engine_ok.agent.usage.api_calls, 1)
            self.assertEqual(engine_ok.agent.usage.prompt_tokens, 400)
            self.assertEqual(engine_ok.agent.usage.completion_tokens, 120)
            self.assertGreater(engine_ok.agent.usage.estimated_cost_usd, 0)
            self.assertEqual(res["rationale"], "Mocked LLM rationale grounded in Python facts.")
            cmps = json.loads(res["comparisons_json"])
            self.assertEqual(cmps[0]["estimated_cost_usd"], 50)
            self.assertEqual(cmps[0]["available_for_test_usd"], 70)
            self.assertTrue(cmps[0]["fits_budget"])

            # 3. HTTP 429 quota error must retry and gracefully fall back to deterministic output
            err_429 = urllib.error.HTTPError(
                url="https://example.com", code=429, msg="Too Many Requests", hdrs={}, fp=None
            )
            engine_429 = CampaignEngine(dataset_dir=ds_dir, mode="hybrid", api_key="fake-key")
            engine_429.agent.max_retries = 2
            with patch("urllib.request.urlopen", side_effect=err_429), patch("time.sleep") as mock_sleep:
                res_fb = engine_429.process_request(creative_req)

            self.assertEqual(mock_sleep.call_count, 1)
            self.assertEqual(engine_429.agent.usage.fallback_count, 1)
            self.assertEqual(len(json.loads(res_fb["creative_recommendations_json"])), 1)
            self.assertEqual(len(json.loads(res_fb["comparisons_json"])), 1)

    def test_full_37_sample_regression(self):
        """End-to-end regression check on all 37 published sample cases in deterministic mode."""
        report = evaluate_samples(
            dataset_dir=os.path.join(REPO_ROOT, "dataset"),
            mode="deterministic",
            verbose=False,
        )
        s = report["stats"]
        total = s["total"]
        self.assertEqual(total, 37)
        self.assertEqual(s["unallocated_exact"], 37)
        self.assertEqual(s["allocations_exact"], 37)
        self.assertEqual(s["decision_metrics_exact"], 37)
        self.assertEqual(s["creative_exact"], 37)
        self.assertEqual(s["comparisons_exact"], 37)
        self.assertGreaterEqual(s["evidence_recall_sum"] / total, 0.90)
        self.assertGreaterEqual(s["evidence_precision_sum"] / total, 0.95)


if __name__ == "__main__":
    unittest.main()
