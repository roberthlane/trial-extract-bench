"""Command-line entrypoints for fetching data, running baselines, auditing, and scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit_cli import load_jsonl_models, run_gold_audit_session
from .fetch_data import build_pinned_dataset
from .metrics import evaluate_against_silver
from .regex_baseline import run_regex_baseline
from .schema import TrialRecord

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


def cmd_fetch(args: argparse.Namespace) -> int:
    silver, gold_queue = build_pinned_dataset(
        data_dir=Path(args.data_dir),
        target_silver=args.n_silver,
        target_gold_queue=args.n_gold,
        seed=args.seed,
    )
    print(
        f"Pinned {len(silver)} silver trials and {len(gold_queue)} gold-audit queue trials in {args.data_dir}."
    )
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    silver_path = Path(args.data_dir) / "silver_trials_200.jsonl"
    trials: list[TrialRecord] = load_jsonl_models(silver_path, TrialRecord)
    if not trials:
        raise SystemExit(
            f"No trials found at {silver_path}; run `trial-extract-bench fetch` first."
        )

    preds = run_regex_baseline(trials)
    summary = evaluate_against_silver(trials, preds)

    out_dir = Path(args.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "regex_baseline_predictions.jsonl"
    summary_path = out_dir / "baseline_summary.json"

    if args.check:
        if not summary_path.exists():
            raise SystemExit(f"Missing committed baseline summary: {summary_path}")
        expected = json.loads(summary_path.read_text(encoding="utf-8"))
        # Compare all deterministic accuracy/coverage/calibration fields (ignore wall-clock latency)
        for key in (
            "model_id",
            "n_trials",
            "schema_valid_rate",
            "overall_coverage",
            "overall_exact_accuracy",
            "precision_when_answered",
            "quote_grounded_rate",
            "brier_score",
            "ece_10bin",
            "fields",
        ):
            if expected.get(key) != summary.get(key):
                raise SystemExit(f"Baseline reproducibility mismatch on '{key}'.")
        print(
            f"Verified deterministic regex baseline on {summary['n_trials']} real trials "
            f"(coverage={summary['overall_coverage']:.1%}, exact_acc={summary['overall_exact_accuracy']:.1%}, "
            f"precision_answered={summary['precision_when_answered']:.1%})."
        )
        return 0

    pred_path.write_text(
        "\n".join(p.model_dump_json() for p in preds) + "\n",
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    run_gold_audit_session(
        queue_path=data_dir / "gold_audit_queue_40.jsonl",
        output_path=data_dir / "gold_audit_40.jsonl",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trial-extract-bench")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch and pin real CT.gov v2 + PubMed trials")
    p_fetch.add_argument("--data-dir", default=str(DATA_DIR))
    p_fetch.add_argument("--n-silver", type=int, default=200)
    p_fetch.add_argument("--n-gold", type=int, default=40)
    p_fetch.add_argument("--seed", type=int, default=20261201)
    p_fetch.set_defaults(func=cmd_fetch)

    p_base = sub.add_parser(
        "baseline", help="Run deterministic regex baseline and score against silver"
    )
    p_base.add_argument("--data-dir", default=str(DATA_DIR))
    p_base.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    p_base.add_argument(
        "--check", action="store_true", help="Verify deterministic parity with committed summary"
    )
    p_base.set_defaults(func=cmd_baseline)

    p_audit = sub.add_parser("audit", help="Run interactive 40-trial human gold audit session")
    p_audit.add_argument("--data-dir", default=str(DATA_DIR))
    p_audit.set_defaults(func=cmd_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
