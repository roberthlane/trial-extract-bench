"""Command-line entrypoints for fetching data, running models, auditing, and comparing."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from .audit_cli import load_jsonl_models, run_gold_audit_session
from .compare import build_benchmark_report
from .fetch_data import (
    build_pinned_dataset,
    hydrate_from_manifests,
    validate_hydrated_trials_against_manifests,
)
from .linkage import filter_eligible_trials, load_linkage_adjudications
from .metrics import build_legacy_snapshot_digests, evaluate_against_silver
from .regex_baseline import run_regex_baseline
from .runner import (
    MODEL_PRESETS,
    estimate_dry_run_cost,
    load_dotenv_if_present,
    run_model_benchmark,
)
from .schema import TrialManifestRecord, TrialRecord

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
        f"Pinned {len(silver)} silver trials and {len(gold_queue)} gold-audit queue trials "
        f"in {args.data_dir}."
    )
    return 0


def cmd_hydrate(args: argparse.Namespace) -> int:
    silver, gold_queue = hydrate_from_manifests(Path(args.data_dir), force=args.force)
    print(
        f"Hydrated and SHA-256 verified {len(silver)} silver trials and "
        f"{len(gold_queue)} gold-audit queue trials in {args.data_dir}."
    )
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    silver_path = data_dir / "silver_trials_200.jsonl"
    raw_trials: list[TrialRecord] = load_jsonl_models(silver_path, TrialRecord)
    if not raw_trials:
        raise SystemExit(
            f"Missing hydrated PubMed corpus at {silver_path}. "
            "Run `uv run trial-extract-bench hydrate` to fetch abstracts locally from NCBI "
            "E-utilities and verify SHA-256 parity."
        )
    validate_hydrated_trials_against_manifests(data_dir, raw_trials, require_manifests=True)

    adjudications = load_linkage_adjudications(data_dir / "linkage_adjudication_200.jsonl")
    eligible_trials, _ = filter_eligible_trials(raw_trials, adjudications)

    preds = run_regex_baseline(raw_trials)
    eligible_ncts = {t.nct_id for t in eligible_trials}
    eligible_preds = [p for p in preds if p.nct_id in eligible_ncts]
    summary = evaluate_against_silver(eligible_trials, eligible_preds)

    out_dir = Path(args.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "regex_baseline_predictions.jsonl"
    summary_path = out_dir / "baseline_summary.json"

    if args.check:
        if not summary_path.exists():
            raise SystemExit(f"Missing committed baseline summary: {summary_path}")
        expected = json.loads(summary_path.read_text(encoding="utf-8"))
        for key in (
            "model_id",
            "n_trials",
            "total_evaluatable_slots",
            "schema_valid_rate",
            "overall_coverage",
            "overall_exact_accuracy",
            "precision_when_answered",
            "quote_substring_match_rate",
            "brier_score",
            "ece_10bin",
            "fields",
        ):
            if expected.get(key) != summary.get(key):
                raise SystemExit(f"Baseline reproducibility mismatch on '{key}'.")
        print(
            f"Verified deterministic regex baseline on {summary['n_trials']} eligible real trials "
            f"(coverage={summary['overall_coverage']:.1%}, "
            f"exact_acc={summary['overall_exact_accuracy']:.1%}, "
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


def cmd_models(args: argparse.Namespace) -> int:
    load_dotenv_if_present(REPO_ROOT / ".env")
    trials: list[TrialRecord] = load_jsonl_models(
        Path(args.data_dir) / "silver_trials_200.jsonl", TrialRecord
    )
    sample_n = args.limit if args.limit is not None else len(trials)
    subset = trials[:sample_n]

    total_est = 0.0
    print(f"Configured model presets (estimated over N={len(subset)} trials):\n")
    for spec in MODEL_PRESETS.values():
        est = estimate_dry_run_cost(spec, subset)
        total_est += est["est_total_cost_usd"]
        key_state = "READY" if bool(os.environ.get(spec.env_var)) else f"MISSING {spec.env_var}"
        print(
            f"  {spec.alias:18s} | {spec.tier:11s} | {spec.provider:10s} | "
            f"{spec.model_id:34s} | est=${est['est_total_cost_usd']:.2f} | {key_state}"
        )
    print(f"\nEstimated combined one-time cost across all 5 cloud models: ~${total_est:.2f}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    load_dotenv_if_present(REPO_ROOT / ".env")
    data_dir = Path(args.data_dir)
    trials: list[TrialRecord] = load_jsonl_models(data_dir / "silver_trials_200.jsonl", TrialRecord)
    if not trials:
        raise SystemExit(
            f"Missing hydrated PubMed corpus in {data_dir}. "
            "Run `uv run trial-extract-bench hydrate` to fetch abstracts locally from NCBI "
            "E-utilities and verify SHA-256 parity."
        )
    validate_hydrated_trials_against_manifests(data_dir, trials, require_manifests=True)
    silver_manifest: list[TrialManifestRecord] = load_jsonl_models(
        data_dir / "silver_manifest_200.jsonl", TrialManifestRecord
    )

    adjudications = load_linkage_adjudications(data_dir / "linkage_adjudication_200.jsonl")
    require_digest_ncts = {
        adj.nct_id for adj in adjudications if adj.replaced_from_pmid is not None
    }
    legacy_snapshot_digests = build_legacy_snapshot_digests(adjudications)

    if args.all:
        aliases = list(MODEL_PRESETS.keys())
    elif args.preset:
        if args.preset not in MODEL_PRESETS:
            raise SystemExit(
                f"Unknown preset '{args.preset}'. Choose one of: {', '.join(MODEL_PRESETS)}"
            )
        aliases = [args.preset]
    else:
        raise SystemExit("Provide either --preset <alias> or --all.")

    for alias in aliases:
        spec = MODEL_PRESETS[alias]
        if args.model_id and not args.all:
            spec = replace(spec, model_id=args.model_id)
        subset = trials[: args.limit] if args.limit is not None else trials
        est = estimate_dry_run_cost(spec, subset)
        if args.dry_run:
            print(json.dumps(est, indent=2))
            continue

        api_key = os.environ.get(spec.env_var, "").strip()
        if not api_key:
            raise SystemExit(
                f"Missing {spec.env_var} in environment or .env for preset '{spec.alias}'."
            )
        print(
            f"Running {spec.alias} ({spec.model_id} via {spec.provider}) on {len(subset)} trials "
            f"(est. ${est['est_total_cost_usd']:.2f})..."
        )
        run_model_benchmark(
            spec,
            trials,
            Path(args.artifacts_dir),
            api_key=api_key,
            limit=args.limit,
            sleep_s=args.sleep,
            workers=args.workers,
            require_digest_ncts=require_digest_ncts,
            legacy_snapshot_digests=legacy_snapshot_digests,
            adjudications=adjudications,
            silver_manifest=silver_manifest,
        )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    summary = build_benchmark_report(Path(args.data_dir), Path(args.artifacts_dir))
    print(
        f"Wrote benchmark_summary.json and BENCHMARK_REPORT.md for "
        f"{summary['models_evaluated']} model(s) across {summary['n_silver_trials']} silver "
        f"and {summary['n_gold_audited_trials']} gold trials."
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    queue_path = data_dir / "gold_audit_queue_40.jsonl"
    if not queue_path.exists():
        raise SystemExit(
            f"Missing hydrated audit queue at {queue_path}. "
            "Run `uv run trial-extract-bench hydrate` to fetch abstracts locally from NCBI "
            "E-utilities and verify SHA-256 parity."
        )
    run_gold_audit_session(
        queue_path=queue_path,
        output_path=data_dir / "gold_audit_40.jsonl",
        linkage_path=data_dir / "linkage_adjudication_200.jsonl",
        reviewer=args.reviewer,
        revise_nct=args.revise,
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

    p_hydrate = sub.add_parser(
        "hydrate",
        help="Hydrate local PubMed abstracts from committed ID + SHA-256 manifests via NCBI E-utilities",
    )
    p_hydrate.add_argument("--data-dir", default=str(DATA_DIR))
    p_hydrate.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch from NCBI E-utilities even if local hydrated files already match manifest digests",
    )
    p_hydrate.set_defaults(func=cmd_hydrate)

    p_base = sub.add_parser(
        "baseline", help="Run deterministic regex baseline and score against silver"
    )
    p_base.add_argument("--data-dir", default=str(DATA_DIR))
    p_base.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    p_base.add_argument(
        "--check", action="store_true", help="Verify deterministic parity with committed summary"
    )
    p_base.set_defaults(func=cmd_baseline)

    p_models = sub.add_parser(
        "models", help="List configured model presets, API key readiness, and dry-run costs"
    )
    p_models.add_argument("--data-dir", default=str(DATA_DIR))
    p_models.add_argument("--limit", type=int, default=None)
    p_models.set_defaults(func=cmd_models)

    p_run = sub.add_parser("run", help="Run resumable LLM inference for one preset or all presets")
    p_run.add_argument("--preset", help=f"Model preset ({', '.join(MODEL_PRESETS)})")
    p_run.add_argument("--all", action="store_true", help="Run all configured presets")
    p_run.add_argument("--model-id", help="Optional override model ID for a single --preset")
    p_run.add_argument(
        "--limit", type=int, default=None, help="Cap number of trials (e.g. 5 for smoke test)"
    )
    p_run.add_argument(
        "--sleep", type=float, default=0.15, help="Delay between sequential requests (seconds)"
    )
    p_run.add_argument(
        "--workers", type=int, default=1, help="Concurrent worker threads per model run (e.g. 4-6)"
    )
    p_run.add_argument(
        "--dry-run", action="store_true", help="Print estimated tokens/cost without calling APIs"
    )
    p_run.add_argument("--data-dir", default=str(DATA_DIR))
    p_run.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser(
        "compare",
        help="Aggregate all pinned predictions into benchmark_summary.json and BENCHMARK_REPORT.md",
    )
    p_cmp.add_argument("--data-dir", default=str(DATA_DIR))
    p_cmp.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    p_cmp.set_defaults(func=cmd_compare)

    p_audit = sub.add_parser(
        "audit",
        help="Run interactive human gold audit on un-audited eligible trials, or pass --revise <NCTId> --reviewer <name> to revise an existing AI-assisted or human record",
    )
    p_audit.add_argument("--data-dir", default=str(DATA_DIR))
    p_audit.add_argument(
        "--reviewer", default=None, help="Reviewer name recorded in revision history"
    )
    p_audit.add_argument(
        "--revise",
        default=None,
        help="Eligible NCTId to re-audit/upgrade (required when revising already-audited pinned rows) and append to revision history",
    )
    p_audit.set_defaults(func=cmd_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
