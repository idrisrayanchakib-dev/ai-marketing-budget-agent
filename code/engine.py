from contextlib import closing
import glob
import json
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from llm_agent import HybridCreativeAgent


class CampaignEngine:
    def __init__(
        self,
        dataset_dir: str = "dataset",
        mode: str = "deterministic",
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
    ):
        self.dataset_dir = dataset_dir
        self.mode = mode
        self.db_paths = {
            "ads": os.path.join(dataset_dir, "ads.sqlite"),
            "scopes": os.path.join(dataset_dir, "case_scopes.sqlite"),
            "delivery": os.path.join(dataset_dir, "delivery_report.sqlite"),
            "outcome": os.path.join(dataset_dir, "outcome_reports.sqlite"),
            "secondary": os.path.join(dataset_dir, "secondary_reports.sqlite"),
            "limits": os.path.join(dataset_dir, "ad_limits.sqlite"),
            "ab": os.path.join(dataset_dir, "ab_tests.sqlite"),
            "video": os.path.join(dataset_dir, "video_segment_metrics.sqlite"),
        }
        self._briefs_by_campaign = self._index_campaign_briefs()
        self.agent = HybridCreativeAgent(mode=mode, model=model, api_key=api_key)

    def _get_conn(self, name: str):
        return closing(sqlite3.connect(self.db_paths[name]))

    def _index_campaign_briefs(self) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        briefs_dir = os.path.join(self.dataset_dir, "campaign_briefs")
        if not os.path.isdir(briefs_dir):
            return mapping
        for path in sorted(glob.glob(os.path.join(briefs_dir, "*.md"))):
            with open(path, encoding="utf-8") as f:
                text = f.read()
            match = re.search(r"`(campaign_\d+)`", text)
            if match:
                mapping[match.group(1)] = text
        return mapping

    @staticmethod
    def _parse_optional_float(value: Any, default: Optional[float] = None) -> Optional[float]:
        if value is None or value == "":
            return default
        return float(value)

    @staticmethod
    def _detect_question_triggers(question: str) -> Dict[str, bool]:
        q = (question or "").lower()
        needs_video_edit = any(
            kw in q
            for kw in (
                "opening-shot",
                "opening shot",
                "opening edit",
                "video opening",
                "video segment",
                "timestamp",
                "cta clicks per 100 playbacks",
            )
        )
        needs_followup_test = bool(
            re.search(r"follow-up\b.*\bisolate|follow-up test|confound", q)
        )
        needs_proposed_test = needs_video_edit or needs_followup_test or bool(
            re.search(
                r"(?:propose|draft|sketch|specify|design)\s+(?:a|an|the|one)\s+[^.?!]{0,60}\b(?:test|experiment|follow-up)\b"
                r"|write a testable\b|for a future test\b|controlled test\b|two-arm\b[^.?!]{0,40}\btest\b",
                q,
            )
        )
        needs_creative = needs_proposed_test or bool(
            re.search(
                r"recommend a single\b|justify switching the copy\b|testable sentence\b|creative edit\b",
                q,
            )
        )
        mentions_second_sentence = bool(
            re.search(r"second sentence\b|sentence about\b|two-arm\b[^.?!]{0,30}message\s+test\b", q)
        )
        return {
            "needs_video_edit": needs_video_edit,
            "needs_followup_test": needs_followup_test,
            "needs_proposed_test": needs_proposed_test,
            "needs_creative": needs_creative,
            "mentions_second_sentence": mentions_second_sentence,
        }

    @staticmethod
    def _compute_test_feasibility(question: str, available_usd: float) -> Dict[str, Any]:
        q = question or ""
        # Match patterns like "$25 of media for each arm", "$25-per-arm", "$25 per arm"
        per_arm_match = re.search(
            r"\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+for\s+each\s+arm|[- ]per[- ]arm|for\s+each\s+arm)",
            q,
            flags=re.IGNORECASE,
        )
        if not per_arm_match:
            return {}
        per_arm = float(per_arm_match.group(1))
        fee_match = re.search(
            r"\$(\d+(?:\.\d+)?)\s*(?:setup|production|creative|editing)?\s*fee\b",
            q,
            flags=re.IGNORECASE,
        )
        fee = float(fee_match.group(1)) if fee_match else 0.0
        estimated = round(per_arm * 2.0 + fee, 2)
        avail = round(max(0.0, available_usd), 2)
        return {
            "per_arm_usd": per_arm,
            "fee_usd": fee,
            "estimated_cost_usd": int(estimated) if estimated.is_integer() else estimated,
            "available_for_test_usd": int(avail) if avail.is_integer() else avail,
            "fits_budget": avail >= estimated,
        }

    def process_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        case_id = req["case_id"]
        campaign_id = req.get("campaign_id", "")
        question = req.get("question", "")
        budget = float(req["budget_usd"])
        as_of = req["as_of"]
        obj = req["objective"]
        success_event = req["success_event"]
        outcome_value_usd = self._parse_optional_float(req.get("outcome_value_usd"), 0.0)
        incentive_cost_usd = self._parse_optional_float(req.get("incentive_cost_usd"), 0.0)
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = self._parse_optional_float(req.get("secondary_limit_pct"), None)

        triggers = self._detect_question_triggers(question)

        evidence_refs: List[Dict[str, str]] = []
        seen_evidence: set = set()

        def add_evidence(source_id: str, detail: str) -> None:
            if source_id and source_id not in seen_evidence:
                seen_evidence.add(source_id)
                evidence_refs.append({"source_id": source_id, "detail": detail})

        add_evidence(
            case_id,
            f"Objective: {obj}. Budget ${budget:g}, cutoff {as_of}, secondary limit {sec_metric} {sec_op} {sec_limit}%.",
        )

        # 1. Get eligible scopes
        with self._get_conn("scopes") as conn:
            scopes = conn.execute(
                "SELECT scope_id, region, country, max_spend_usd FROM case_scopes WHERE case_id = ? AND eligible = 1",
                (case_id,),
            ).fetchall()

        all_candidates: List[Dict[str, Any]] = []
        all_delivery_ids: List[str] = []
        delivery_to_ad: Dict[str, str] = {}
        delivery_to_candidate: Dict[str, Dict[str, Any]] = {}

        for scope_id, region, country, scope_max_spend in scopes:
            loc = region or country
            cap_str = f"${scope_max_spend:g}" if scope_max_spend is not None else "uncapped"
            add_evidence(scope_id, f"Eligible placement in {loc}. Spend cap {cap_str}.")

            # 2. Find ads that ran in this scope by cutoff
            with self._get_conn("delivery") as conn:
                ads = conn.execute(
                    "SELECT DISTINCT ad_id FROM delivery_report WHERE scope_id = ? AND delivery_date <= ?",
                    (scope_id, as_of),
                ).fetchall()

            for (ad_id,) in ads:
                perf = self._get_ad_performance(
                    scope_id=scope_id,
                    ad_id=ad_id,
                    as_of=as_of,
                    objective=obj,
                    success_event=success_event,
                    outcome_value_usd=outcome_value_usd or 0.0,
                    incentive_cost_usd=incentive_cost_usd or 0.0,
                    sec_metric=sec_metric,
                )

                # Check secondary limit
                meets_sec: Optional[bool] = None
                if sec_limit is not None and perf["secondary"]["value"] is not None:
                    val = perf["secondary"]["value"]
                    if sec_op == "<=":
                        meets_sec = val <= sec_limit
                    elif sec_op == ">=":
                        meets_sec = val >= sec_limit

                perf["secondary"]["meets_limit"] = meets_sec
                perf["ad_variant_id"] = ad_id
                perf["scope_id"] = scope_id
                perf["scope_location"] = loc
                perf["scope_max_spend"] = scope_max_spend

                all_candidates.append(perf)
                for d in perf["deliveries"]:
                    did = d["delivery_id"]
                    all_delivery_ids.append(did)
                    delivery_to_ad[did] = ad_id
                    delivery_to_candidate[did] = perf

                # Record outcome & secondary report citations
                for o_ref in perf["outcome_refs"]:
                    add_evidence(o_ref["source_id"], f"{loc} qualifying outcome report for {ad_id}")
                for s_ref in perf["secondary_refs"]:
                    add_evidence(s_ref["source_id"], s_ref["detail"])

        # 2b. Collect all active ad_limits for eligible scopes (hard constraints visible at cutoff)
        eligible_scope_ids = [s[0] for s in scopes]
        if eligible_scope_ids:
            ph = ",".join(["?"] * len(eligible_scope_ids))
            with self._get_conn("limits") as conn:
                lim_rows = conn.execute(
                    f"SELECT limit_id, scope_id, ad_id, max_spend_usd, reason FROM ad_limits "
                    f"WHERE scope_id IN ({ph}) AND effective_on <= ? AND reported_on <= ?",
                    (*eligible_scope_ids, as_of, as_of),
                ).fetchall()
            blocked_pairs: set = set()
            for limit_id, l_sid, l_aid, l_cap, l_reason in lim_rows:
                add_evidence(limit_id, l_reason or f"{l_aid} in {l_sid} capped at ${l_cap:g}.")
                if l_cap == 0.0:
                    blocked_pairs.add((l_aid, l_sid))
        else:
            blocked_pairs = set()

        # 3. Deterministic A/B test analysis from ab_tests.sqlite
        analyzed_comparisons = self._analyze_ab_tests(
            delivery_ids=all_delivery_ids,
            as_of=as_of,
            delivery_to_candidate=delivery_to_candidate,
            sec_metric=sec_metric,
            sec_limit=sec_limit,
        )
        for comp in analyzed_comparisons:
            add_evidence(comp["comparison_id"], f"Completed A/B comparison {comp['comparison_id']}: {comp['finding']}")

        # 4. Decision Logic: Filter by secondary limit and sort by objective
        valid_candidates = [c for c in all_candidates if c["secondary"]["meets_limit"] is True]

        if obj == "cost_per_outcome":
            valid_candidates.sort(
                key=lambda x: x["primary"]["value"] if x["primary"]["value"] is not None else float("inf")
            )
        elif obj == "max_confirmed_outcomes":
            valid_candidates.sort(
                key=lambda x: x["primary"]["value"] if x["primary"]["value"] is not None else float("-inf"),
                reverse=True,
            )
        elif obj == "net_value":
            # Rank by net value per dollar of spend (marginal return / ROI) to maximize total net value
            valid_candidates.sort(
                key=lambda x: (
                    (x["primary"]["value"] / x["spend"])
                    if (x["primary"]["value"] is not None and x["spend"] > 0)
                    else float("-inf")
                ),
                reverse=True,
            )

        # 5. Allocation
        allocations: List[Dict[str, Any]] = []
        remaining_budget = budget
        scope_allocs: Dict[str, float] = {}
        funded_pairs: set = set()

        for cand in valid_candidates:
            if remaining_budget <= 0:
                break

            sid = cand["scope_id"]
            aid = cand["ad_variant_id"]

            ad_limit, ad_limit_id, ad_limit_reason = self._get_ad_limit(sid, aid, as_of)
            if ad_limit_id:
                add_evidence(ad_limit_id, ad_limit_reason or f"{aid} in {sid} capped at ${ad_limit:g}.")

            current_scope_spend = scope_allocs.get(sid, 0.0)
            scope_cap = cand["scope_max_spend"] if cand["scope_max_spend"] is not None else budget
            scope_remaining = scope_cap - current_scope_spend
            limit_remaining = ad_limit if ad_limit is not None else budget

            alloc_amt = min(remaining_budget, scope_remaining, limit_remaining)

            if alloc_amt > 0:
                allocations.append({
                    "ad_variant_id": aid,
                    "scope": {"scope_id": sid},
                    "allocation_usd": round(alloc_amt, 2),
                })
                remaining_budget -= alloc_amt
                scope_allocs[sid] = current_scope_spend + alloc_amt
                funded_pairs.add((aid, sid))

        unallocated_budget = round(max(0.0, remaining_budget), 2)

        # Cite delivery records for funded ads, $0-blocked ads, and pending-secondary ads when explicitly asked
        q_lower = (question or "").lower()
        asks_pending = any(kw in q_lower for kw in ("pending", "tomorrow"))
        for cand in all_candidates:
            key = (cand["ad_variant_id"], cand["scope_id"])
            scope_open = cand["scope_max_spend"] is None or cand["scope_max_spend"] > 0
            is_pending_in_open_scope = asks_pending and scope_open and cand["secondary"]["status"] == "pending"
            if key in funded_pairs or key in blocked_pairs or is_pending_in_open_scope:
                for d in cand["deliveries"]:
                    add_evidence(
                        d["delivery_id"],
                        f"{cand['ad_variant_id']} ran in {cand['scope_location']} on {d['delivery_date']} and spent ${d['spend_usd']:g}.",
                    )

        # 6. Structured extraction for triggered creative/test cases (video segments, ads, brief, feasibility)
        video_segments = (
            self._get_ranked_video_segments(all_delivery_ids, as_of, delivery_to_ad)
            if triggers["needs_video_edit"]
            else []
        )
        ads_info = (
            self._get_campaign_ads(campaign_id)
            if (triggers["needs_creative"] or triggers["needs_proposed_test"])
            else {"campaign_ads": {}, "peer_ads": []}
        )
        test_feasibility = self._compute_test_feasibility(question, unallocated_budget)
        campaign_brief = self._briefs_by_campaign.get(campaign_id, "")

        # 7. Synthesize creative_recommendations, proposed comparisons, and rationale via HybridCreativeAgent
        agent_out = self.agent.synthesize({
            "case_id": case_id,
            "request": req,
            "triggers": triggers,
            "allocations": allocations,
            "unallocated_budget_usd": unallocated_budget,
            "candidates": all_candidates,
            "analyzed_comparisons": analyzed_comparisons,
            "video_segments": video_segments,
            "ads_info": ads_info,
            "test_feasibility": test_feasibility,
            "campaign_brief": campaign_brief,
        })

        for extra_ref in agent_out.get("extra_evidence_refs", []):
            add_evidence(extra_ref["source_id"], extra_ref["detail"])

        comparisons = analyzed_comparisons + agent_out.get("proposed_comparisons", [])
        creative_recommendations = agent_out.get("creative_recommendations", [])
        rationale = agent_out.get("rationale", "")

        decision_metrics = []
        for c in all_candidates:
            decision_metrics.append({
                "ad_variant_id": c["ad_variant_id"],
                "scope": {"scope_id": c["scope_id"]},
                "spend_usd": c["spend"],
                "qualifying_outcomes": c["outcomes"],
                "primary": c["primary"],
                "secondary": {
                    "name": sec_metric,
                    "value": c["secondary"]["value"],
                    "unit": "percent",
                    "status": c["secondary"]["status"],
                    "operator": sec_op,
                    "limit": sec_limit,
                    "meets_limit": c["secondary"]["meets_limit"],
                },
            })

        return {
            "case_id": case_id,
            "allocations_json": json.dumps(allocations),
            "unallocated_budget_usd": unallocated_budget,
            "decision_metrics_json": json.dumps(decision_metrics),
            "creative_recommendations_json": json.dumps(creative_recommendations),
            "comparisons_json": json.dumps(comparisons),
            "evidence_refs_json": json.dumps(evidence_refs),
            "rationale": rationale,
        }

    def _analyze_ab_tests(
        self,
        delivery_ids: List[str],
        as_of: str,
        delivery_to_candidate: Dict[str, Dict[str, Any]],
        sec_metric: str,
        sec_limit: Optional[float],
    ) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        unique_dids = sorted(set(delivery_ids))
        placeholders = ",".join(["?"] * len(unique_dids))
        with self._get_conn("ab") as conn:
            rows = conn.execute(
                f"SELECT comparison_id, arm_id, delivery_id, changed_element, held_fixed "
                f"FROM ab_tests WHERE delivery_id IN ({placeholders}) AND reported_on <= ? "
                f"ORDER BY comparison_id, arm_id",
                (*unique_dids, as_of),
            ).fetchall()

        if not rows:
            return []

        grouped: Dict[str, List[Tuple[str, str, str, str]]] = {}
        for comp_id, arm_id, did, changed, held in rows:
            grouped.setdefault(comp_id, []).append((arm_id, did, changed, held))

        results: List[Dict[str, Any]] = []
        for comp_id, items in grouped.items():
            arms: List[str] = []
            arm_summaries: List[str] = []
            changed_text = items[0][2]
            held_text = items[0][3]

            # Parse varied element(s) from changed_element text
            m_var = re.search(r"Arm B contains the change\.\s*(.+)$", changed_text)
            varied_str = m_var.group(1).strip().rstrip(".") if m_var else changed_text.strip()
            varied = [varied_str]

            # Parse held_fixed list from "Both arms shared X, Y, and Z."
            m_held = re.search(r"Both arms shared\s+([^.]+)\.", held_text)
            if m_held:
                raw_items = re.split(r",\s*(?:and\s+)?|\s+and\s+", m_held.group(1).strip())
                held_fixed = [x.strip() for x in raw_items if x.strip()]
            else:
                held_fixed = [held_text.strip()]

            for arm_id, did, _, _ in items:
                if arm_id not in arms:
                    arms.append(arm_id)
                cand = delivery_to_candidate.get(did)
                if cand:
                    p_val = cand["primary"]["value"]
                    s_val = cand["secondary"]["value"]
                    meets = cand["secondary"]["meets_limit"]
                    status_str = "passed" if meets is True else ("missed" if meets is False else "pending")
                    arm_summaries.append(
                        f"{arm_id} ({cand['ad_variant_id']}): ${cand['spend']:g} spend, "
                        f"{cand['outcomes']} outcomes ({cand['primary']['name']}={p_val}), "
                        f"{sec_metric}={s_val}% ({status_str} {sec_limit}% limit)"
                    )

            results.append({
                "status": "analyzed",
                "comparison_id": comp_id,
                "arms": arms,
                "varied": varied,
                "held_fixed": held_fixed,
                "finding": "; ".join(arm_summaries) + ".",
            })
        return results

    def _get_ranked_video_segments(
        self, delivery_ids: List[str], as_of: str, delivery_to_ad: Dict[str, str]
    ) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        unique_dids = sorted(set(delivery_ids))
        placeholders = ",".join(["?"] * len(unique_dids))
        with self._get_conn("video") as conn:
            rows = conn.execute(
                f"SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms, "
                f"playbacks_at_start, playbacks_at_end, cta_clicks "
                f"FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) AND reported_on <= ?",
                (*unique_dids, as_of),
            ).fetchall()

        segments = []
        for seg_id, did, start_ms, end_ms, p_start, p_end, cta_clicks in rows:
            clicks = cta_clicks if cta_clicks is not None else 0
            rate = (clicks / p_start * 100.0) if p_start > 0 else 0.0
            segments.append({
                "segment_report_id": seg_id,
                "delivery_id": did,
                "ad_id": delivery_to_ad.get(did, ""),
                "segment_start_ms": start_ms,
                "segment_end_ms": end_ms,
                "playbacks_at_start": p_start,
                "playbacks_at_end": p_end,
                "cta_clicks": clicks,
                "cta_per_100_starts": round(rate, 2),
            })

        segments.sort(key=lambda s: s["cta_per_100_starts"], reverse=True)
        return segments

    def _get_campaign_ads(self, campaign_id: str) -> Dict[str, Any]:
        campaign_ads: Dict[str, Dict[str, Any]] = {}
        peer_ads: List[Dict[str, Any]] = []
        if not campaign_id:
            return {"campaign_ads": campaign_ads, "peer_ads": peer_ads}
        with self._get_conn("ads") as conn:
            rows = conn.execute(
                "SELECT ad_id, ad_source, brand, ad_copy, cta, media_path FROM ads WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchall()
        for ad_id, ad_source, brand, ad_copy, cta, media_path in rows:
            entry = {
                "ad_id": ad_id,
                "ad_source": ad_source,
                "brand": brand,
                "ad_copy": ad_copy or "",
                "cta": cta or "",
                "media_path": media_path or "",
            }
            if ad_source == "peer":
                peer_ads.append(entry)
            else:
                campaign_ads[ad_id] = entry
        return {"campaign_ads": campaign_ads, "peer_ads": peer_ads}

    def _get_ad_performance(
        self,
        scope_id: str,
        ad_id: str,
        as_of: str,
        objective: str,
        success_event: str,
        outcome_value_usd: float,
        incentive_cost_usd: float,
        sec_metric: str,
    ) -> Dict[str, Any]:
        with self._get_conn("delivery") as conn:
            d_rows = conn.execute(
                "SELECT delivery_id, delivery_date, spend_usd, impressions, clicks "
                "FROM delivery_report WHERE scope_id = ? AND ad_id = ? AND delivery_date <= ?",
                (scope_id, ad_id, as_of),
            ).fetchall()

        deliveries = [
            {
                "delivery_id": r[0],
                "delivery_date": r[1],
                "spend_usd": r[2],
                "impressions": r[3],
                "clicks": r[4],
            }
            for r in d_rows
        ]
        total_spend = sum(d["spend_usd"] for d in deliveries)
        dids = [d["delivery_id"] for d in deliveries]

        # Primary Outcomes
        outcomes = 0
        primary_status = "confirmed"
        outcome_refs: List[Dict[str, str]] = []
        if dids:
            with self._get_conn("outcome") as conn:
                placeholder = ",".join(["?"] * len(dids))
                o_rows = conn.execute(
                    f"SELECT report_id, count, reported_on, settles_on "
                    f"FROM outcome_reports WHERE delivery_id IN ({placeholder}) AND event = ? AND reported_on <= ?",
                    (*dids, success_event, as_of),
                ).fetchall()
                if not o_rows:
                    primary_status = "unavailable"
                for report_id, count, reported, settles in o_rows:
                    outcome_refs.append({"source_id": report_id})
                    if settles and settles > as_of:
                        primary_status = "pending"
                    if count is not None:
                        outcomes += count
                    else:
                        primary_status = "pending"
        else:
            primary_status = "unavailable"

        # Compute primary metric based on objective
        if objective == "max_confirmed_outcomes":
            primary_name = "max_confirmed_outcomes"
            primary_unit = "count"
            primary_value: Optional[float] = outcomes if primary_status == "confirmed" else None
        elif objective == "net_value":
            primary_name = "net_value"
            primary_unit = "USD"
            if primary_status == "confirmed":
                primary_value = round(outcomes * (outcome_value_usd - incentive_cost_usd) - total_spend, 2)
            else:
                primary_value = None
        else:
            primary_name = "cost_per_outcome"
            primary_unit = "USD"
            primary_value = round(total_spend / outcomes, 2) if (primary_status == "confirmed" and outcomes > 0) else None

        # Secondary Metric
        sec_val: Optional[float] = None
        sec_status = "unavailable"
        secondary_refs: List[Dict[str, str]] = []
        if dids:
            with self._get_conn("secondary") as conn:
                placeholder = ",".join(["?"] * len(dids))
                s_rows = conn.execute(
                    f"SELECT report_id, numerator, denominator, window_days, reported_on, settles_on "
                    f"FROM secondary_reports WHERE delivery_id IN ({placeholder}) AND metric = ? AND reported_on <= ?",
                    (*dids, sec_metric, as_of),
                ).fetchall()

                nums = []
                dens = []
                has_pending = False
                for report_id, num, den, window_days, reported, settles in s_rows:
                    if settles and settles > as_of:
                        has_pending = True
                        secondary_refs.append({
                            "source_id": report_id,
                            "detail": f"{sec_metric} is pending. Expected {settles}.",
                        })
                    elif num is not None and den is not None:
                        nums.append(num)
                        dens.append(den)
                        secondary_refs.append({
                            "source_id": report_id,
                            "detail": f"{sec_metric} was {num} of {den} over {window_days} days.",
                        })
                    else:
                        has_pending = True
                        secondary_refs.append({
                            "source_id": report_id,
                            "detail": f"{sec_metric} is pending.",
                        })

                if has_pending:
                    sec_status = "pending"
                    sec_val = None
                elif nums and sum(dens) > 0:
                    sec_status = "confirmed"
                    sec_val = round((sum(nums) / sum(dens)) * 100, 2)
                elif s_rows:
                    sec_status = "unavailable"

        return {
            "primary": {
                "name": primary_name,
                "value": primary_value,
                "unit": primary_unit,
                "status": primary_status,
            },
            "secondary": {"value": sec_val, "status": sec_status},
            "spend": total_spend,
            "outcomes": outcomes,
            "deliveries": deliveries,
            "outcome_refs": outcome_refs,
            "secondary_refs": secondary_refs,
        }

    def _get_ad_limit(self, scope_id: str, ad_id: str, as_of: str) -> Tuple[Optional[float], Optional[str], Optional[str]]:
        with self._get_conn("limits") as conn:
            row = conn.execute(
                "SELECT max_spend_usd, limit_id, reason FROM ad_limits "
                "WHERE scope_id = ? AND ad_id = ? AND effective_on <= ? AND reported_on <= ? "
                "ORDER BY reported_on DESC LIMIT 1",
                (scope_id, ad_id, as_of, as_of),
            ).fetchone()
            if row:
                return row[0], row[1], row[2]
            return None, None, None
