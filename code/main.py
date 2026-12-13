import argparse
import csv
import json
import os
import sqlite3
import sys
import time
from contextlib import closing
from typing import Any, Dict, List, Tuple

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from engine import CampaignEngine

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def validate_row(
    req: Dict[str, Any],
    row: Dict[str, Any],
    scope_caps: Dict[str, Tuple[int, Any]],
    ad_caps: Dict[Tuple[str, str], float],
) -> Tuple[bool, List[str]]:
    """Strictly validates one output row against the published contract and DB constraints."""
    errors: List[str] = []
    case_id = req["case_id"]
    budget = float(req["budget_usd"])

    if row.get("case_id") != case_id:
        errors.append(f"case_id mismatch ({row.get('case_id')} != {case_id})")

    # 1. Valid JSON arrays for all *_json columns
    parsed: Dict[str, Any] = {}
    for col in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        try:
            val = json.loads(row[col])
            if not isinstance(val, list):
                errors.append(f"{col} is not a JSON array")
            parsed[col] = val
        except Exception as exc:
            errors.append(f"{col} invalid JSON: {exc}")
            parsed[col] = []

    # 2. Budget conservation: sum(allocations) + unallocated == budget_usd
    allocs = parsed["allocations_json"]
    try:
        unallocated = float(row["unallocated_budget_usd"])
    except (TypeError, ValueError):
        errors.append("unallocated_budget_usd is not numeric")
        unallocated = -1.0

    if unallocated < -1e-6:
        errors.append(f"negative unallocated_budget_usd ({unallocated})")

    total_alloc = 0.0
    spend_by_scope: Dict[str, float] = {}
    spend_by_pair: Dict[Tuple[str, str], float] = {}
    for item in allocs:
        amt = float(item.get("allocation_usd", 0.0))
        if amt <= 0:
            errors.append(f"non-positive allocation_usd ({amt})")
        sid = (item.get("scope") or {}).get("scope_id")
        aid = item.get("ad_variant_id")
        if not sid or not aid:
            errors.append("allocation missing ad_variant_id or scope.scope_id")
            continue
        total_alloc += amt
        spend_by_scope[sid] = spend_by_scope.get(sid, 0.0) + amt
        spend_by_pair[(aid, sid)] = spend_by_pair.get((aid, sid), 0.0) + amt

    if abs((total_alloc + unallocated) - budget) > 0.02:
        errors.append(f"budget mismatch: alloc={total_alloc} + unalloc={unallocated} != budget={budget}")

    # 3. Scope eligibility & max_spend_usd caps
    for sid, spent in spend_by_scope.items():
        if sid not in scope_caps:
            errors.append(f"funded unknown scope {sid}")
            continue
        eligible, cap = scope_caps[sid]
        if eligible != 1:
            errors.append(f"funded ineligible scope {sid}")
        if cap is not None and spent > cap + 1e-2:
            errors.append(f"scope {sid} spend {spent} exceeds cap {cap}")

    # 4. Ad-level caps
    for (aid, sid), spent in spend_by_pair.items():
        if (sid, aid) in ad_caps and spent > ad_caps[(sid, aid)] + 1e-2:
            errors.append(f"ad ({aid}, {sid}) spend {spent} exceeds ad_limit {ad_caps[(sid, aid)]}")

    # 5. Secondary guardrail compliance on funded pairs
    dm_map = {
        (m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id")): m
        for m in parsed["decision_metrics_json"]
    }
    for (aid, sid) in spend_by_pair:
        m = dm_map.get((aid, sid))
        if not m or (m.get("secondary") or {}).get("meets_limit") is not True:
            errors.append(f"funded ({aid}, {sid}) does not have meets_limit=True")

    # 6. Evidence & rationale presence
    if not parsed["evidence_refs_json"]:
        errors.append("empty evidence_refs_json")
    if not (row.get("rationale") or "").strip():
        errors.append("empty rationale")

    return (len(errors) == 0), errors


def _load_validation_maps(dataset_dir: str, case_id: str, as_of: str):
    with closing(sqlite3.connect(os.path.join(dataset_dir, "case_scopes.sqlite"))) as conn:
        scope_caps = {
            r[0]: (r[1], r[2])
            for r in conn.execute(
                "SELECT scope_id, eligible, max_spend_usd FROM case_scopes WHERE case_id = ?",
                (case_id,),
            ).fetchall()
        }
    ad_caps: Dict[Tuple[str, str], float] = {}
    if scope_caps:
        ph = ",".join(["?"] * len(scope_caps))
        with closing(sqlite3.connect(os.path.join(dataset_dir, "ad_limits.sqlite"))) as conn:
            rows = conn.execute(
                f"SELECT scope_id, ad_id, max_spend_usd FROM ad_limits "
                f"WHERE scope_id IN ({ph}) AND effective_on <= ? AND reported_on <= ? "
                f"ORDER BY reported_on ASC",
                (*scope_caps.keys(), as_of, as_of),
            ).fetchall()
            for sid, aid, cap in rows:
                if cap is not None:
                    ad_caps[(sid, aid)] = cap
    return scope_caps, ad_caps


def run_pipeline(
    input_csv: str,
    output_csv: str,
    dataset_dir: str,
    mode: str,
    model: str,
    eval_report_path: str,
    usage_report_path: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    engine = CampaignEngine(dataset_dir=dataset_dir, mode=mode, model=model)

    with open(input_csv, encoding="utf-8") as f:
        requests = list(csv.DictReader(f))

    output_rows: List[Dict[str, Any]] = []
    verdicts: List[Tuple[str, bool, List[str]]] = []
    pass_count = 0

    for req in requests:
        res = engine.process_request(req)
        output_rows.append(res)

        scope_caps, ad_caps = _load_validation_maps(dataset_dir, req["case_id"], req["as_of"])
        ok, errs = validate_row(req, res, scope_caps, ad_caps)
        if ok:
            pass_count += 1
        verdicts.append((req["case_id"], ok, errs))

    elapsed = time.perf_counter() - t0

    # Write output.csv
    out_dir = os.path.dirname(os.path.abspath(output_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for r in output_rows:
            writer.writerow({k: r[k] for k in OUTPUT_COLUMNS})

    # Write evaluation/evaluation.md
    os.makedirs(os.path.dirname(os.path.abspath(eval_report_path)), exist_ok=True)
    with open(eval_report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Evaluation Report ({len(requests)} cases | mode={mode})\n\n")
        f.write(f"- **Total cases**: {len(requests)}\n")
        f.write(f"- **Passed strict validation**: {pass_count}/{len(requests)} ({pass_count/len(requests):.1%})\n")
        f.write(f"- **Failed**: {len(requests) - pass_count}\n\n")
        f.write("| case_id | verdict | notes |\n")
        f.write("| :--- | :---: | :--- |\n")
        for cid, ok, errs in verdicts:
            note = "OK" if ok else "; ".join(errs)
            f.write(f"| {cid} | {'PASS' if ok else 'FAIL'} | {note} |\n")

    # Write evaluation/usage_report.md
    usage = engine.agent.usage.summary()
    os.makedirs(os.path.dirname(os.path.abspath(usage_report_path)), exist_ok=True)
    with open(usage_report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Token and Cost Usage Report\n\n")
        f.write(f"- **Mode**: `{mode}`\n")
        f.write(f"- **Model**: `{usage['model']}`\n")
        f.write(f"- **Cases processed**: {len(requests)}\n")
        f.write(f"- **LLM API calls**: {usage['api_calls']}\n")
        f.write(f"- **Prompt tokens**: {usage['prompt_tokens']}\n")
        f.write(f"- **Completion tokens**: {usage['completion_tokens']}\n")
        f.write(f"- **Total tokens**: {usage['total_tokens']}\n")
        f.write(f"- **Estimated cost (USD)**: `${usage['estimated_cost_usd']:.6f}`\n")
        f.write(f"- **Deterministic fallbacks**: {usage['fallback_count']}\n")
        f.write(f"- **Wall-clock runtime**: `{elapsed:.2f}s`\n")

    print(f"Processed {len(requests)} cases in {elapsed:.2f}s (mode={mode}).")
    print(f"Strict validation: {pass_count}/{len(requests)} PASS.")
    print(f"Output written to: {output_csv}")
    print(f"Evaluation report: {eval_report_path}")
    print(f"Usage report     : {usage_report_path}")
    return {"total": len(requests), "passed": pass_count, "elapsed_sec": elapsed, "usage": usage}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CampaignEngine on marketing requests and generate reports.")
    parser.add_argument("--input", default="dataset/marketing_requests.csv", help="Input requests CSV.")
    parser.add_argument("--output", default="output.csv", help="Output CSV path.")
    parser.add_argument("--dataset", default="dataset", help="Dataset directory containing SQLite databases.")
    parser.add_argument("--mode", choices=["deterministic", "hybrid"], default="deterministic", help="Execution mode.")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name for hybrid mode.")
    parser.add_argument("--eval-report", default="evaluation/evaluation.md", help="Evaluator report Markdown path.")
    parser.add_argument("--usage-report", default="evaluation/usage_report.md", help="Usage report Markdown path.")
    args = parser.parse_args()

    run_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        dataset_dir=args.dataset,
        mode=args.mode,
        model=args.model,
        eval_report_path=args.eval_report,
        usage_report_path=args.usage_report,
    )


if __name__ == "__main__":
    main()
