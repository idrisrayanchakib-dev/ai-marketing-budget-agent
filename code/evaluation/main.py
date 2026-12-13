import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure code/ is importable whether run as `python code/evaluation/main.py` or imported
CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from engine import CampaignEngine


def _num_close(a: Any, b: Any, tol: float = 1e-2) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _parse_json_cell(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    if not raw:
        return []
    return json.loads(raw)


def _score_allocations(exp_list: List[Dict], act_list: List[Dict]) -> Tuple[bool, str]:
    def to_map(items: List[Dict]) -> Dict[Tuple[str, str], float]:
        out: Dict[Tuple[str, str], float] = {}
        for item in items:
            scope = item.get("scope") or {}
            key = (str(item.get("ad_variant_id")), str(scope.get("scope_id")))
            out[key] = out.get(key, 0.0) + float(item.get("allocation_usd", 0.0))
        return out

    exp_map = to_map(exp_list)
    act_map = to_map(act_list)

    if set(exp_map.keys()) != set(act_map.keys()):
        missing = sorted(set(exp_map.keys()) - set(act_map.keys()))
        extra = sorted(set(act_map.keys()) - set(exp_map.keys()))
        return False, f"keys mismatch (missing={missing}, extra={extra})"

    diffs = []
    for k in sorted(exp_map.keys()):
        if not _num_close(exp_map[k], act_map[k]):
            diffs.append(f"{k}: exp={exp_map[k]}, act={act_map[k]}")
    if diffs:
        return False, "amount mismatch: " + "; ".join(diffs)
    return True, "ok"


def _score_decision_metrics(exp_list: List[Dict], act_list: List[Dict]) -> Tuple[bool, float, str]:
    def to_map(items: List[Dict]) -> Dict[Tuple[str, str], Dict]:
        out: Dict[Tuple[str, str], Dict] = {}
        for item in items:
            scope = item.get("scope") or {}
            key = (str(item.get("ad_variant_id")), str(scope.get("scope_id")))
            out[key] = item
        return out

    exp_map = to_map(exp_list)
    act_map = to_map(act_list)

    if not exp_map and not act_map:
        return True, 1.0, "ok"

    matched_entries = 0
    issues: List[str] = []

    for key, e in exp_map.items():
        if key not in act_map:
            issues.append(f"missing {key}")
            continue
        a = act_map[key]
        ep, ap = e.get("primary") or {}, a.get("primary") or {}
        es, as_ = e.get("secondary") or {}, a.get("secondary") or {}

        entry_issues = []
        if ep.get("name") != ap.get("name"):
            entry_issues.append(f"p.name({ep.get('name')}!={ap.get('name')})")
        if ep.get("status") != ap.get("status"):
            entry_issues.append(f"p.status({ep.get('status')}!={ap.get('status')})")
        if not _num_close(ep.get("value"), ap.get("value")):
            entry_issues.append(f"p.val({ep.get('value')}!={ap.get('value')})")
        if es.get("name") != as_.get("name"):
            entry_issues.append(f"s.name({es.get('name')}!={as_.get('name')})")
        if es.get("status") != as_.get("status"):
            entry_issues.append(f"s.status({es.get('status')}!={as_.get('status')})")
        if not _num_close(es.get("value"), as_.get("value")):
            entry_issues.append(f"s.val({es.get('value')}!={as_.get('value')})")
        if es.get("meets_limit") != as_.get("meets_limit"):
            entry_issues.append(f"s.meets({es.get('meets_limit')}!={as_.get('meets_limit')})")
        if es.get("operator") != as_.get("operator"):
            entry_issues.append(f"s.op({es.get('operator')}!={as_.get('operator')})")
        if not _num_close(es.get("limit"), as_.get("limit")):
            entry_issues.append(f"s.lim({es.get('limit')}!={as_.get('limit')})")

        if not entry_issues:
            matched_entries += 1
        else:
            issues.append(f"{key}: " + ", ".join(entry_issues))

    extra_keys = set(act_map.keys()) - set(exp_map.keys())
    if extra_keys:
        issues.append(f"extra_keys={len(extra_keys)}")

    entry_acc = matched_entries / len(exp_map) if exp_map else 0.0
    exact = (len(issues) == 0)
    detail = "ok" if exact else "; ".join(issues[:3]) + (f" (+{len(issues)-3} more)" if len(issues) > 3 else "")
    return exact, entry_acc, detail


def _score_creative_recs(exp_list: List[Dict], act_list: List[Dict]) -> Tuple[bool, bool, str]:
    has_exp = len(exp_list) > 0
    if not exp_list and not act_list:
        return True, has_exp, "both empty"
    if len(exp_list) != len(act_list):
        return False, has_exp, f"count mismatch (exp={len(exp_list)}, act={len(act_list)})"

    exp_sig = sorted((str(x.get("ad_variant_id")), str(x.get("source_id", ""))) for x in exp_list)
    act_sig = sorted((str(x.get("ad_variant_id")), str(x.get("source_id", ""))) for x in act_list)
    if exp_sig == act_sig:
        return True, has_exp, "ok"
    return False, has_exp, f"sig mismatch (exp={exp_sig}, act={act_sig})"


def _score_comparisons(exp_list: List[Dict], act_list: List[Dict]) -> Tuple[bool, bool, str]:
    has_exp = len(exp_list) > 0
    if not exp_list and not act_list:
        return True, has_exp, "both empty"
    if len(exp_list) != len(act_list):
        return False, has_exp, f"count mismatch (exp={len(exp_list)}, act={len(act_list)})"

    def sig(items: List[Dict]) -> List[Tuple[str, Optional[str], Any, Any, Any]]:
        return sorted(
            (
                str(x.get("status")),
                x.get("comparison_id"),
                x.get("estimated_cost_usd"),
                x.get("available_for_test_usd"),
                x.get("fits_budget"),
            )
            for x in items
        )

    if sig(exp_list) == sig(act_list):
        return True, has_exp, "ok"
    return False, has_exp, f"sig mismatch (exp={sig(exp_list)}, act={sig(act_list)})"


def _score_evidence_refs(exp_list: List[Dict], act_list: List[Dict]) -> Tuple[bool, float, float, str]:
    exp_ids = {str(x.get("source_id")) for x in exp_list if x.get("source_id")}
    act_ids = {str(x.get("source_id")) for x in act_list if x.get("source_id")}

    if not exp_ids and not act_ids:
        return True, 1.0, 1.0, "both empty"

    inter = exp_ids & act_ids
    recall = len(inter) / len(exp_ids) if exp_ids else 1.0
    precision = len(inter) / len(act_ids) if act_ids else 0.0
    exact = (exp_ids == act_ids)
    detail = f"recall={recall:.0%} ({len(inter)}/{len(exp_ids)}), prec={precision:.0%} ({len(inter)}/{len(act_ids)})"
    return exact, recall, precision, detail


def evaluate_samples(
    dataset_dir: str = "dataset",
    mode: str = "deterministic",
    model: str = "gemini-2.5-flash",
    verbose: bool = True,
) -> Dict[str, Any]:
    engine = CampaignEngine(dataset_dir=dataset_dir, mode=mode, model=model)

    req_path = os.path.join(dataset_dir, "sample_marketing_requests.csv")
    out_path = os.path.join(dataset_dir, "sample_output.csv")

    with open(req_path, encoding="utf-8") as f:
        requests = list(csv.DictReader(f))

    with open(out_path, encoding="utf-8") as f:
        expected = {row["case_id"]: row for row in csv.DictReader(f)}

    total = len(requests)
    stats = {
        "total": total,
        "mode": mode,
        "unallocated_exact": 0,
        "allocations_exact": 0,
        "decision_metrics_exact": 0,
        "decision_metrics_entry_acc_sum": 0.0,
        "creative_exact": 0,
        "creative_nonempty_total": 0,
        "creative_nonempty_exact": 0,
        "comparisons_exact": 0,
        "comparisons_nonempty_total": 0,
        "comparisons_nonempty_exact": 0,
        "evidence_exact": 0,
        "evidence_recall_sum": 0.0,
        "evidence_precision_sum": 0.0,
        "rationale_nonempty": 0,
    }

    divergences: Dict[str, List[Dict[str, Any]]] = {
        "unallocated": [],
        "allocations": [],
        "decision_metrics": [],
        "creative": [],
        "comparisons": [],
    }

    for req in requests:
        case_id = req["case_id"]
        res = engine.process_request(req)
        exp = expected.get(case_id, {})

        # 1. unallocated_budget_usd
        exp_unalloc = float(exp.get("unallocated_budget_usd", 0.0))
        act_unalloc = float(res["unallocated_budget_usd"])
        if _num_close(exp_unalloc, act_unalloc):
            stats["unallocated_exact"] += 1
        else:
            divergences["unallocated"].append({
                "case_id": case_id,
                "expected": exp_unalloc,
                "actual": act_unalloc,
                "objective": req.get("objective"),
            })

        # 2. allocations_json
        exp_alloc = _parse_json_cell(exp.get("allocations_json"))
        act_alloc = _parse_json_cell(res.get("allocations_json"))
        alloc_ok, alloc_detail = _score_allocations(exp_alloc, act_alloc)
        if alloc_ok:
            stats["allocations_exact"] += 1
        else:
            divergences["allocations"].append({
                "case_id": case_id,
                "detail": alloc_detail,
                "objective": req.get("objective"),
            })

        # 3. decision_metrics_json
        exp_dm = _parse_json_cell(exp.get("decision_metrics_json"))
        act_dm = _parse_json_cell(res.get("decision_metrics_json"))
        dm_ok, dm_acc, dm_detail = _score_decision_metrics(exp_dm, act_dm)
        stats["decision_metrics_entry_acc_sum"] += dm_acc
        if dm_ok:
            stats["decision_metrics_exact"] += 1
        else:
            divergences["decision_metrics"].append({
                "case_id": case_id,
                "entry_acc": dm_acc,
                "detail": dm_detail,
                "objective": req.get("objective"),
            })

        # 4. creative_recommendations_json
        exp_cr = _parse_json_cell(exp.get("creative_recommendations_json"))
        act_cr = _parse_json_cell(res.get("creative_recommendations_json"))
        cr_ok, cr_has_exp, cr_detail = _score_creative_recs(exp_cr, act_cr)
        if cr_ok:
            stats["creative_exact"] += 1
        else:
            divergences["creative"].append({"case_id": case_id, "detail": cr_detail})
        if cr_has_exp:
            stats["creative_nonempty_total"] += 1
            if cr_ok:
                stats["creative_nonempty_exact"] += 1

        # 5. comparisons_json
        exp_cmp = _parse_json_cell(exp.get("comparisons_json"))
        act_cmp = _parse_json_cell(res.get("comparisons_json"))
        cmp_ok, cmp_has_exp, cmp_detail = _score_comparisons(exp_cmp, act_cmp)
        if cmp_ok:
            stats["comparisons_exact"] += 1
        else:
            divergences["comparisons"].append({"case_id": case_id, "detail": cmp_detail})
        if cmp_has_exp:
            stats["comparisons_nonempty_total"] += 1
            if cmp_ok:
                stats["comparisons_nonempty_exact"] += 1

        # 6. evidence_refs_json
        exp_ev = _parse_json_cell(exp.get("evidence_refs_json"))
        act_ev = _parse_json_cell(res.get("evidence_refs_json"))
        ev_ok, ev_rec, ev_prec, _ = _score_evidence_refs(exp_ev, act_ev)
        if ev_ok:
            stats["evidence_exact"] += 1
        stats["evidence_recall_sum"] += ev_rec
        stats["evidence_precision_sum"] += ev_prec

        # 7. rationale
        if (res.get("rationale") or "").strip():
            stats["rationale_nonempty"] += 1

    usage_summary = engine.agent.usage.summary()

    if verbose:
        avg_dm_acc = stats["decision_metrics_entry_acc_sum"] / total if total else 0.0
        avg_ev_rec = stats["evidence_recall_sum"] / total if total else 0.0
        avg_ev_prec = stats["evidence_precision_sum"] / total if total else 0.0

        print(f"=== Full Evaluation Summary ({total} sample cases | mode={mode}) ===")
        print(f"1. unallocated_budget_usd       : {stats['unallocated_exact']:2d}/{total} exact ({stats['unallocated_exact']/total:.1%})")
        print(f"2. allocations_json             : {stats['allocations_exact']:2d}/{total} exact ({stats['allocations_exact']/total:.1%})")
        print(f"3. decision_metrics_json        : {stats['decision_metrics_exact']:2d}/{total} exact ({stats['decision_metrics_exact']/total:.1%}) | avg entry acc: {avg_dm_acc:.1%}")
        print(
            f"4. creative_recommendations_json: {stats['creative_exact']:2d}/{total} exact ({stats['creative_exact']/total:.1%}) "
            f"| non-empty: {stats['creative_nonempty_exact']}/{stats['creative_nonempty_total']}"
        )
        print(
            f"5. comparisons_json             : {stats['comparisons_exact']:2d}/{total} exact ({stats['comparisons_exact']/total:.1%}) "
            f"| non-empty: {stats['comparisons_nonempty_exact']}/{stats['comparisons_nonempty_total']}"
        )
        print(
            f"6. evidence_refs_json           : {stats['evidence_exact']:2d}/{total} exact ({stats['evidence_exact']/total:.1%}) "
            f"| avg source_id recall: {avg_ev_rec:.1%}, prec: {avg_ev_prec:.1%}"
        )
        print(f"7. rationale                    : {stats['rationale_nonempty']:2d}/{total} non-empty ({stats['rationale_nonempty']/total:.1%})")
        print(f"   LLM usage                    : calls={usage_summary['api_calls']}, tokens={usage_summary['total_tokens']}, cost=${usage_summary['estimated_cost_usd']:.6f}")

        for col in ("allocations", "unallocated", "decision_metrics", "creative", "comparisons"):
            if divergences[col]:
                print(f"\n--- Divergences: {col} ({len(divergences[col])}) ---")
                for d in divergences[col]:
                    print(f"  {d['case_id']}: {d.get('detail', d)}")

    return {"stats": stats, "divergences": divergences, "usage": usage_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CampaignEngine on the 37 sample cases.")
    parser.add_argument("--dataset", default="dataset", help="Path to dataset directory.")
    parser.add_argument("--mode", choices=["deterministic", "hybrid"], default="deterministic", help="Execution mode.")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name for hybrid mode.")
    args = parser.parse_args()
    evaluate_samples(dataset_dir=args.dataset, mode=args.mode, model=args.model)
