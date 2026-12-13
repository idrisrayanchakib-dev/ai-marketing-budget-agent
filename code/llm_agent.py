import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class UsageTracker:
    """Tracks LLM API calls, token counts, and estimated USD cost."""

    model: str = "gemini-2.5-flash"
    input_cost_per_1m: float = 0.15
    output_cost_per_1m: float = 0.60
    api_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    fallback_count: int = 0
    per_case: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def estimated_cost_usd(self) -> float:
        return round(
            (self.prompt_tokens / 1_000_000.0) * self.input_cost_per_1m
            + (self.completion_tokens / 1_000_000.0) * self.output_cost_per_1m,
            6,
        )

    def record(self, case_id: str, prompt_toks: int, comp_toks: int, used_llm: bool) -> None:
        if used_llm:
            self.api_calls += 1
            self.prompt_tokens += prompt_toks
            self.completion_tokens += comp_toks
            self.total_tokens += prompt_toks + comp_toks
        self.per_case.append({
            "case_id": case_id,
            "used_llm": used_llm,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
        })

    def summary(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "api_calls": self.api_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "fallback_count": self.fallback_count,
        }


def _format_ms(ms: int) -> str:
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


class HybridCreativeAgent:
    """
    Generates creative recommendations, proposed A/B tests, and rationales.

    Modes:
      - 'deterministic': 100% offline, reproducible, zero API calls (CI/tests).
      - 'hybrid': uses Python-computed facts and calls Gemini API only when the
        request asks for creative recommendations, proposed tests, or nuanced rationale.
    """

    def __init__(
        self,
        mode: str = "deterministic",
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        max_retries: int = 4,
    ):
        if mode not in ("deterministic", "hybrid"):
            raise ValueError(f"Unsupported mode: {mode!r}. Expected 'deterministic' or 'hybrid'.")
        self.mode = mode
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.max_retries = max_retries
        self.usage = UsageTracker(model=model)

    def synthesize(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Returns:
          {
            "creative_recommendations": [...],
            "proposed_comparisons": [...],
            "rationale": "...",
            "extra_evidence_refs": [...]
          }
        """
        case_id = context["case_id"]
        triggers = context["triggers"]
        needs_creative_or_test = triggers["needs_creative"] or triggers["needs_proposed_test"]

        det_result = self._synthesize_deterministic(context)

        if self.mode == "deterministic" or not needs_creative_or_test:
            self.usage.record(case_id, 0, 0, used_llm=False)
            return det_result

        if not self.api_key:
            self.usage.fallback_count += 1
            self.usage.record(case_id, 0, 0, used_llm=False)
            return det_result

        llm_result = self._call_gemini_structured(context, det_result)
        if llm_result is None:
            self.usage.fallback_count += 1
            self.usage.record(case_id, 0, 0, used_llm=False)
            return det_result

        return llm_result

    def _synthesize_deterministic(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        triggers = ctx["triggers"]
        allocations = ctx["allocations"]
        candidates = ctx["candidates"]
        unallocated = ctx["unallocated_budget_usd"]
        req = ctx["request"]
        obj = req["objective"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = req.get("secondary_limit_pct")
        video_segments = ctx["video_segments"]
        ads_info = ctx["ads_info"]
        feasibility = ctx["test_feasibility"]
        analyzed_comparisons = ctx["analyzed_comparisons"]

        creative_recs: List[Dict[str, Any]] = []
        proposed_comparisons: List[Dict[str, Any]] = []
        extra_evidence: List[Dict[str, str]] = []

        # Pick primary target ad: funded ad with highest allocation, else best valid candidate, else top video ad
        target_ad_id: Optional[str] = None
        target_scope_loc = "target market"
        if allocations:
            top_alloc = max(allocations, key=lambda a: float(a.get("allocation_usd", 0.0)))
            target_ad_id = top_alloc["ad_variant_id"]
            sid = top_alloc["scope"]["scope_id"]
            for c in candidates:
                if c["ad_variant_id"] == target_ad_id and c["scope_id"] == sid:
                    target_scope_loc = c.get("scope_location", target_scope_loc)
                    break
        elif video_segments:
            target_ad_id = video_segments[0]["ad_id"]
        elif candidates:
            target_ad_id = candidates[0]["ad_variant_id"]

        sec_rule = f"{sec_metric.replace('_', ' ')} stays {sec_op} {sec_limit}%" if sec_limit else "secondary guardrail passes"
        obj_phrase = (
            "lowers cost per qualifying outcome"
            if obj == "cost_per_outcome"
            else ("increases confirmed outcomes" if obj == "max_confirmed_outcomes" else "increases net value")
        )

        # 1. Video opening edit triggered by question + video_segment_metrics
        if triggers["needs_video_edit"] and video_segments:
            top_seg = video_segments[0]
            ts = f"{_format_ms(top_seg['segment_start_ms'])}–{_format_ms(top_seg['segment_end_ms'])}"
            seg_ad = top_seg["ad_id"]
            rate = top_seg["cta_per_100_starts"]
            creative_recs.append({
                "ad_variant_id": seg_ad,
                "element": "video opening",
                "reference": ts,
                "proposed_change": f"Open with the high-engagement segment from {ts} ({top_seg['cta_clicks']} CTA clicks / {top_seg['playbacks_at_start']} starts).",
                "reason": f"Segment {top_seg['segment_report_id']} achieved {rate:.2f} CTA clicks per 100 starts, outperforming the current opener.",
                "source_id": top_seg["segment_report_id"],
            })
            extra_evidence.append({
                "source_id": top_seg["segment_report_id"],
                "detail": f"Top CTA segment at {ts} with {top_seg['cta_clicks']} CTA clicks from {top_seg['playbacks_at_start']} starts ({rate:.2f}/100).",
            })
            # When the question asks to compare the opening against a later segment, cite earlier segments too
            if "compare" in (req.get("question") or "").lower():
                for seg in video_segments:
                    if (
                        seg["delivery_id"] == top_seg["delivery_id"]
                        and seg["segment_start_ms"] < top_seg["segment_start_ms"]
                    ):
                        seg_ts = f"{_format_ms(seg['segment_start_ms'])}–{_format_ms(seg['segment_end_ms'])}"
                        extra_evidence.append({
                            "source_id": seg["segment_report_id"],
                            "detail": f"Segment {seg_ts} in {seg['delivery_id']}: {seg['playbacks_at_start']} starts, {seg['cta_clicks']} CTA clicks.",
                        })
            if triggers["needs_proposed_test"]:
                prop: Dict[str, Any] = {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": [f"Current {seg_ad} opening", f"{seg_ad} opening on {ts} segment"],
                    "varied": ["opening scene"],
                    "held_fixed": ["copy", "CTA", "offer", "audience", "placement"],
                    "decision_rule": f"Switch if the edited opening {obj_phrase} and {sec_rule} after both arms settle.",
                }
                self._attach_feasibility(prop, feasibility)
                proposed_comparisons.append(prop)

        # 2. Confounded A/B follow-up test
        elif triggers["needs_followup_test"] and analyzed_comparisons and target_ad_id:
            creative_recs.append({
                "ad_variant_id": target_ad_id,
                "element": "single isolated visual element",
                "proposed_change": f"Create a matched variant of {target_ad_id} changing only the claimed visual element while holding product, copy, and offer constant.",
                "reference": f"Winning variant {target_ad_id} from {analyzed_comparisons[0]['comparison_id']}.",
            })
            extra_evidence.append({
                "source_id": target_ad_id,
                "detail": f"Creative reference for winning variant {target_ad_id}.",
            })
            prop = {
                "status": "proposed",
                "comparison_id": None,
                "arms": [f"Current {target_ad_id}", f"Matched single-variable edit of {target_ad_id}"],
                "varied": ["single claimed visual element"],
                "held_fixed": ["product", "caption", "offer", "audience", "placement", "delivery dates", "arm spend"],
                "decision_rule": f"Switch if the matched edit {obj_phrase} and {sec_rule} after both arms settle.",
            }
            self._attach_feasibility(prop, feasibility)
            proposed_comparisons.append(prop)

        # 3. Copy / messaging creative recommendation & proposed test
        elif (triggers["needs_creative"] or triggers["needs_proposed_test"]) and target_ad_id:
            ad_meta = ads_info["campaign_ads"].get(target_ad_id, {})
            ad_copy = ad_meta.get("ad_copy", "")
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ad_copy) if s.strip()]
            ref_sentence = sentences[1] if len(sentences) >= 2 else (sentences[0] if sentences else "")

            rec: Dict[str, Any] = {
                "ad_variant_id": target_ad_id,
                "element": "primary copy" if not triggers["mentions_second_sentence"] else "second sentence of the copy",
                "proposed_change": f"Test a clear, client-approved copy revision on {target_ad_id} addressing the question's specific instruction.",
            }
            if ref_sentence and triggers["mentions_second_sentence"]:
                rec["reference"] = ref_sentence
                rec["source_id"] = target_ad_id
            extra_evidence.append({
                "source_id": target_ad_id,
                "detail": f"Current copy of {target_ad_id}: {ad_copy[:160]}",
            })
            creative_recs.append(rec)

            if triggers["needs_proposed_test"]:
                prop = {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": [f"Current {target_ad_id} copy", f"{target_ad_id} with revised copy"],
                    "varied": ["ad copy wording"],
                    "held_fixed": ["media", "CTA", "audience", "placement", "budget per arm"],
                    "decision_rule": f"Switch if the revised copy {obj_phrase} and {sec_rule} after both arms settle.",
                }
                self._attach_feasibility(prop, feasibility)
                proposed_comparisons.append(prop)

        # 4. Deterministic factual rationale
        rationale_parts: List[str] = []
        if allocations:
            funded_desc = ", ".join(
                f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']:g})"
                for a in allocations
            )
            rationale_parts.append(f"Funded {funded_desc} based on confirmed {obj} performance passing {sec_metric} {sec_op} {sec_limit}%.")
        else:
            rationale_parts.append(f"No spend allocated at cutoff {req['as_of']} (budget ${float(req['budget_usd']):g}).")

        if unallocated > 0:
            rationale_parts.append(f"${unallocated:g} remains unallocated due to scope/ad caps or pending reviews.")

        if feasibility.get("estimated_cost_usd") is not None:
            est = feasibility["estimated_cost_usd"]
            avail = feasibility["available_for_test_usd"]
            fits = feasibility["fits_budget"]
            status_txt = "fits" if fits else "does not fit"
            rationale_parts.append(
                f"Proposed two-arm test requires ${est:g} and {status_txt} the ${avail:g} available after rollout."
            )

        return {
            "creative_recommendations": creative_recs,
            "proposed_comparisons": proposed_comparisons,
            "rationale": " ".join(rationale_parts),
            "extra_evidence_refs": extra_evidence,
        }

    @staticmethod
    def _attach_feasibility(prop: Dict[str, Any], feasibility: Dict[str, Any]) -> None:
        if feasibility.get("estimated_cost_usd") is not None:
            prop["estimated_cost_usd"] = feasibility["estimated_cost_usd"]
            prop["available_for_test_usd"] = feasibility["available_for_test_usd"]
            prop["fits_budget"] = feasibility["fits_budget"]
        if feasibility.get("fits_deadline") is not None:
            prop["fits_deadline"] = feasibility["fits_deadline"]

    def _call_gemini_structured(
        self, ctx: Dict[str, Any], fallback: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Calls Gemini generateContent REST API with JSON output and exponential backoff on 429/503."""
        prompt = self._build_prompt(ctx)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        body = json.dumps(payload).encode("utf-8")

        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                usage_meta = data.get("usageMetadata") or {}
                p_toks = int(usage_meta.get("promptTokenCount", 0))
                c_toks = int(usage_meta.get("candidatesTokenCount", 0))
                self.usage.record(ctx["case_id"], p_toks, c_toks, used_llm=True)

                text = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)

                creative = parsed.get("creative_recommendations", fallback["creative_recommendations"])
                proposed = parsed.get("proposed_comparisons", fallback["proposed_comparisons"])
                # Enforce deterministic feasibility numbers if present
                for p in proposed:
                    self._attach_feasibility(p, ctx["test_feasibility"])
                rationale = parsed.get("rationale") or fallback["rationale"]
                return {
                    "creative_recommendations": creative,
                    "proposed_comparisons": proposed,
                    "rationale": rationale,
                    "extra_evidence_refs": fallback["extra_evidence_refs"],
                }
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503) and attempt < self.max_retries - 1:
                    time.sleep(2.0 ** (attempt + 1))
                    continue
                return None
            except Exception:
                return None
        return None

    @staticmethod
    def _build_prompt(ctx: Dict[str, Any]) -> str:
        compact_facts = {
            "case_id": ctx["case_id"],
            "question": ctx["request"]["question"],
            "as_of": ctx["request"]["as_of"],
            "objective": ctx["request"]["objective"],
            "secondary_metric": ctx["request"]["secondary_metric"],
            "secondary_operator": ctx["request"]["secondary_operator"],
            "secondary_limit_pct": ctx["request"]["secondary_limit_pct"],
            "allocations": ctx["allocations"],
            "unallocated_budget_usd": ctx["unallocated_budget_usd"],
            "analyzed_comparisons": ctx["analyzed_comparisons"],
            "top_video_segments": ctx["video_segments"][:3],
            "campaign_ads": ctx["ads_info"]["campaign_ads"],
            "peer_ads": ctx["ads_info"]["peer_ads"][:3],
            "test_feasibility": ctx["test_feasibility"],
            "campaign_brief_excerpt": (ctx.get("campaign_brief") or "")[:600],
        }
        return (
            "You are a marketing analytics assistant. Using ONLY the verified Python-computed facts below, "
            "return a JSON object with keys: creative_recommendations (array), proposed_comparisons (array), rationale (string). "
            "Follow the exact schema from output_json.md. Do not invent numbers or IDs.\n\n"
            + json.dumps(compact_facts, ensure_ascii=False, indent=2)
        )
