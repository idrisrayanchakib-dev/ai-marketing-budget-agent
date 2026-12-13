# Campaign Budget Allocation & Hybrid Marketing Analytics Agent

A production-grade, **hybrid deterministic + LLM** decision engine for multi-constraint marketing budget allocation across **30 client campaigns**, **8 SQLite databases**, and **500 scored requests**, built for the [HackerRank Orchestrate — December 2026](docs/CHALLENGE_README.md) benchmark.

---

## Problem Statement

Given a client's remaining campaign budget, decision cutoff date (`as_of`), primary optimization objective (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`), and secondary quality guardrail (e.g., `seven_day_uninstall_rate <= 10%`), the system must:

1. Retrieve only historical evidence settled and reported **on or before `as_of`** (strict zero-leakage temporal cutoff).
2. Respect market eligibility, scope-level spending caps (`max_spend_usd`, including `$0` closed scopes), and ad-level caps (`ad_limits.sqlite`).
3. Allocate budget optimally across eligible `(ad_variant_id, scope_id)` pairs while reconciling `sum(allocations) + unallocated_budget_usd == budget_usd`.
4. Analyze completed A/B comparisons (`ab_tests.sqlite`), rank video engagement segments (`video_segment_metrics.sqlite`), evaluate proposed test budget feasibility (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`), and produce grounded citations (`evidence_refs_json`) and rationales.

---

## Hybrid Architecture

The solution cleanly separates **exact deterministic computation** from **selective LLM synthesis** so that financial math is 100% reproducible, auditable, and free of hallucinations:

```text
dataset/*.sqlite + campaign_briefs/*.md + requests.csv
                         │
                         ▼
         ┌───────────────────────────────┐
         │  code/engine.py               │  Deterministic Layer (Python stdlib)
         │  • Strict as_of cutoff SQL    │
         │  • 3 primary objectives & ROI │
         │  • Scope & ad cap allocation  │
         │  • A/B test & video ranking   │
         │  • Test budget feasibility    │
         │  • Filtered evidence_refs     │
         └──────────────┬────────────────┘
                        │ Verified structured facts
                        ▼
         ┌───────────────────────────────┐
         │  code/llm_agent.py            │  Dual-Mode Synthesis Layer
         │  • --mode deterministic       │  (0 API calls, 100% offline/CI)
         │  • --mode hybrid              │  (Gemini JSON API only when needed,
         │    - HTTP 429/503 exp backoff │   exact token/cost UsageTracker,
         │    - Auto deterministic       │   automatic fallback on quota)
         │      fallback                 │
         └──────────────┬────────────────┘
                        │
                        ▼
     output.csv  +  evaluation/evaluation.md  +  evaluation/usage_report.md
```

---

## Benchmark & Full-Run Results

### 37 Worked Sample Benchmark (`--mode deterministic`, 0 API calls)

| Output Column | Exact Match (37 cases) | Detailed Metric |
| :--- | :---: | :--- |
| `unallocated_budget_usd` | **37 / 37 (100.0%)** | 0 discrepancies |
| `allocations_json` | **37 / 37 (100.0%)** | 0 discrepancies |
| `decision_metrics_json` | **37 / 37 (100.0%)** | Average entry accuracy: **100.0%** |
| `creative_recommendations_json` | **37 / 37 (100.0%)** | Non-empty cases: **7 / 7** |
| `comparisons_json` | **37 / 37 (100.0%)** | Non-empty cases: **7 / 7** (incl. `fits_budget`) |
| `evidence_refs_json` | **16 / 37 (43.2%)** | Avg `source_id` recall: **95.8%** \| precision: **98.4%** |
| `rationale` | **37 / 37 (100.0%)** | Non-empty & factually grounded on 37/37 |

### Full 500-Request Run (`dataset/marketing_requests.csv`, `--mode deterministic`)

| Verification Check | Result |
| :--- | :--- |
| Wall-clock runtime (500 cases) | **6.32 s** (`0` API calls, `$0.000000`) |
| Strict schema & constraint validation (`evaluation/evaluation.md`) | **500 / 500 PASS (100.0%)** |
| Budget conservation (`sum(allocations) + unallocated == budget_usd`) | **0 errors** |
| Temporal `as_of` cutoff leaks across all `evidence_refs_json` | **0 leaks** |
| Analytical outputs generated | 499/500 funded, 96 analyzed A/B tests, 37 proposed tests, 85 creative recommendations |

---

## Key Engineering Highlights

- **Strict `$0` Cap Handling (`max_spend_usd = 0.0`)**: Avoided the classic Python truthiness pitfall (`scope_max_spend or budget`) with an explicit `is not None` check, preventing budget leakage into closed markets (`eligible = 1, max_spend_usd = 0.0`).
- **Marginal ROI Ranking for `net_value`**: For `net_value` objectives, candidates report total net value in `decision_metrics_json` (`outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd`) while budget allocation ranks by **net value per dollar spent** (`net_value / spend_usd`) to solve the fractional knapsack problem optimally.
- **Deterministic Pending-State Integrity**: Pooled secondary metrics across multiple deliveries use a dedicated `has_pending` guard so a settled delivery never masks an unsettled one at cutoff.
- **Windows-Safe SQLite Connection Lifecycle**: Wrapped all SQLite connections in `contextlib.closing(...)` (since `with sqlite3.connect(...)` commits transactions but does not close file handles), eliminating file-lock leaks discovered during isolated unit testing.
- **Zero-Dependency Runtime**: Core engine, evaluator, CLI, and Gemini REST client run exclusively on the Python 3.10+ standard library.

---

## Repository Structure

```text
├── code/
│   ├── engine.py              # Deterministic SQLite analytics & allocation engine
│   ├── llm_agent.py           # Dual-mode synthesis agent (deterministic / hybrid Gemini)
│   ├── main.py                # End-to-end CLI generating output.csv & evaluation reports
│   └── evaluation/
│       └── main.py            # Multi-column evaluator for the 37 worked sample cases
├── tests/
│   └── test_engine.py         # Unit & regression suite (unittest + pytest compatible)
├── evaluation/
│   ├── evaluation.md          # Per-case PASS/FAIL validation verdicts (500 cases)
│   └── usage_report.md        # Token, API call, cost, and runtime report
├── docs/
│   └── CHALLENGE_README.md    # Original challenge specification
├── .github/workflows/ci.yml   # GitHub Actions CI (unit tests + 37-sample evaluation)
├── requirements.txt           # Optional dev dependencies (pytest)
└── output.csv                 # Generated 500-case allocation plan
```

---

## Quick Start

### Requirements
- **Python 3.10+** (no third-party packages required to run the engine, CLI, evaluator, or `unittest` suite).
- Optional: `pip install -r requirements.txt` if you prefer running tests with `pytest`.

### 1. Run the Unit & Regression Test Suite
```bash
# Standard library (zero dependencies)
python -m unittest discover -s tests -v

# Or with pytest
pytest -v
```

### 2. Evaluate on the 37 Worked Samples
```bash
python code/evaluation/main.py --mode deterministic
```

### 3. Generate `output.csv` & Reports on the 500 Requests
```bash
# Offline deterministic mode (default, reproducible, $0 cost)
python code/main.py --input dataset/marketing_requests.csv --output output.csv --mode deterministic

# Hybrid mode with Gemini API (requires GEMINI_API_KEY env var)
export GEMINI_API_KEY="your-api-key"
python code/main.py --input dataset/marketing_requests.csv --output output.csv --mode hybrid --model gemini-2.5-flash
```
