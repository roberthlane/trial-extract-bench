"""Tests for interactive human gold audit CLI (blind prompts, quarantine skip, quote check, revise)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from trial_extract_bench.audit_cli import load_jsonl_models, run_gold_audit_session
from trial_extract_bench.schema import (
    AbstractSection,
    GoldAuditRecord,
    RegistryLabels,
    TrialLinkageRecord,
    TrialRecord,
    compute_title_sha256,
)


def _trial(nct_id: str, pmid: str, abstract: str, enrollment_reg: int) -> TrialRecord:
    return TrialRecord(
        nct_id=nct_id,
        pmid=pmid,
        pub_year=2024,
        journal="Clin Trials",
        article_title="Randomized Phase 3 Study",
        abstract_text=abstract,
        abstract_sections=[AbstractSection(label=None, text=abstract)],
        abstract_sha256=hashlib.sha256(abstract.encode("utf-8")).hexdigest(),
        registry_labels=RegistryLabels(
            enrollment_n=enrollment_reg,
            enrollment_type="ACTUAL",
            study_phase="PHASE3",
            is_randomized=True,
            allocation_raw="RANDOMIZED",
            masking_level="TRIPLE_OR_QUADRUPLE_BLIND",
            masking_raw="QUADRUPLE",
            arm_count=2,
            intervention_type="DRUG",
        ),
        fetched_at_utc="2026-12-02T00:00:00Z",
    )


def test_audit_cli_skips_quarantined_hides_registry_verifies_quotes_and_revises(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good_abs = (
        "This randomized, double-blind, phase 3 trial enrolled 120 patients across 2 arms "
        "receiving oral drug or placebo for 12 weeks. " * 4
    )
    bad_abs = (
        "This unrelated observational registry study NCT09999999 followed 500 participants "
        "retrospectively without intervention. " * 4
    )
    eligible_trial = _trial("NCT00001001", "55550001", good_abs, enrollment_reg=999)
    quarantined_trial = _trial("NCT00001002", "55550002", bad_abs, enrollment_reg=888)

    queue_path = tmp_path / "gold_audit_queue_40.jsonl"
    silver_manifest_path = tmp_path / "silver_manifest_200.jsonl"
    gold_manifest_path = tmp_path / "gold_audit_queue_manifest_40.jsonl"
    linkage_path = tmp_path / "linkage_adjudication_200.jsonl"
    output_path = tmp_path / "gold_audit_40.jsonl"

    queue_path.write_text(
        eligible_trial.model_dump_json() + "\n" + quarantined_trial.model_dump_json() + "\n",
        encoding="utf-8",
    )
    manifests_text = (
        eligible_trial.to_manifest().model_dump_json()
        + "\n"
        + quarantined_trial.to_manifest().model_dump_json()
        + "\n"
    )
    silver_manifest_path.write_text(manifests_text, encoding="utf-8")
    gold_manifest_path.write_text(manifests_text, encoding="utf-8")
    adjs = [
        TrialLinkageRecord(
            nct_id=eligible_trial.nct_id,
            pmid=eligible_trial.pmid,
            abstract_sha256=eligible_trial.abstract_sha256,
            article_title_sha256=compute_title_sha256(eligible_trial.article_title),
            linkage_status="verified_nct_primary",
            article_class="primary_report",
            eligible_for_silver=True,
            eligible_for_gold=True,
            reason="Verified primary trial.",
        ),
        TrialLinkageRecord(
            nct_id=quarantined_trial.nct_id,
            pmid=quarantined_trial.pmid,
            abstract_sha256=quarantined_trial.abstract_sha256,
            article_title_sha256=compute_title_sha256(quarantined_trial.article_title),
            linkage_status="quarantined_conflict",
            article_class="conflicting_trial",
            eligible_for_silver=False,
            eligible_for_gold=False,
            reason="Conflicting NCT ID.",
        ),
    ]
    linkage_path.write_text("\n".join(a.model_dump_json() for a in adjs) + "\n", encoding="utf-8")

    # First pass: include a non-exact quote attempt that must be rejected and retried,
    # AND a title-only verbatim quote ("Phase 3 Study", present in article_title but not abstract_text)
    first_pass_inputs = iter(
        [
            # enrollment_n: bad quote first, then valid verbatim quote
            "120",
            "paraphrased not in abstract",
            "120",
            "enrolled 120 patients",
            # study_phase: exact quote drawn from article_title (aligns with codebook title-or-abstract rule)
            "PHASE3",
            "Phase 3 Study",
            # is_randomized
            "true",
            "randomized",
            # masking_level
            "DOUBLE_BLIND",
            "double-blind",
            # arm_count
            "2",
            "2 arms",
            # intervention_type
            "DRUG",
            "oral drug",
            # optional note + revision summary
            "First blind human pass.",
            "Initial human audit.",
        ]
    )
    records = run_gold_audit_session(
        queue_path=queue_path,
        output_path=output_path,
        linkage_path=linkage_path,
        reviewer="Dr. Jane Doe",
        input_fn=lambda _: next(first_pass_inputs),
    )
    out = capsys.readouterr().out

    # Registry defaults (999, QUADRUPLE, TRIPLE_OR_QUADRUPLE_BLIND) must NOT be exposed during labeling
    assert "999" not in out
    assert "QUADRUPLE" not in out
    assert "NCT00001002" not in out
    assert "1 quarantined/ineligible skipped" in out
    assert "Quote not found verbatim" in out

    assert len(records) == 1
    rec = records[0]
    assert rec.nct_id == "NCT00001001"
    assert rec.abstract_sha256 == eligible_trial.abstract_sha256
    assert rec.article_title_sha256 == compute_title_sha256(eligible_trial.article_title)
    assert rec.fields["study_phase"].evidence_quote == "Phase 3 Study"
    assert rec.auditor == "Dr. Jane Doe"
    assert rec.audit_kind == "human_verified"
    assert rec.fields["enrollment_n"].gold_value == 120
    assert rec.fields["enrollment_n"].registry_drift is True  # 120 vs hidden CT.gov 999
    assert len(rec.revision_history) == 1
    assert rec.revision_history[0].reviewer == "Dr. Jane Doe"

    # Running again without --revise once all eligible trials are completed prints a --revise hint
    noop_records = run_gold_audit_session(
        queue_path=queue_path,
        output_path=output_path,
        linkage_path=linkage_path,
        reviewer="Dr. Third Reviewer",
        input_fn=lambda _: "",
    )
    noop_out = capsys.readouterr().out
    assert len(noop_records) == 1
    assert "--revise <NCTId> --reviewer" in noop_out

    # Revising a quarantined trial must fail closed
    with pytest.raises(ValueError, match="not eligible"):
        run_gold_audit_session(
            queue_path=queue_path,
            output_path=output_path,
            linkage_path=linkage_path,
            reviewer="Dr. Second Reviewer",
            revise_nct="NCT00001002",
            input_fn=lambda _: "",
        )

    # Revising the eligible pinned trial preserves history and writes cleanly without duplicates
    revise_inputs = iter(
        [
            "ambiguous",
            "Testing revision workflow to ambiguous.",
            "120",
            "PHASE3",
            "phase 3 trial",
            "true",
            "randomized",
            "DOUBLE_BLIND",
            "double-blind",
            "2",
            "2 arms",
            "DRUG",
            "oral drug",
            "Revised enrollment to ambiguous.",
            "Second-pass human revision.",
        ]
    )
    revised = run_gold_audit_session(
        queue_path=queue_path,
        output_path=output_path,
        linkage_path=linkage_path,
        reviewer="Dr. Second Reviewer",
        revise_nct="NCT00001001",
        input_fn=lambda _: next(revise_inputs),
    )
    assert len(revised) == 1
    disk_records: list[GoldAuditRecord] = load_jsonl_models(output_path, GoldAuditRecord)
    assert len(disk_records) == 1
    rev = disk_records[0]
    assert rev.auditor == "Dr. Second Reviewer"
    assert rev.fields["enrollment_n"].field_status == "ambiguous"
    assert rev.fields["enrollment_n"].registry_drift is False
    assert rev.fields["enrollment_n"].acceptable_values == [120]
    assert len(rev.revision_history) == 2
    assert rev.revision_history[0].reviewer == "Dr. Jane Doe"
    assert rev.revision_history[1].reviewer == "Dr. Second Reviewer"
    assert rev.revision_history[1].summary == "Second-pass human revision."

    # P1 #3 regression: duplicate gold audit records on disk fail closed instead of collapsing silently
    dup_line = rev.model_dump_json()
    output_path.write_text(dup_line + "\n" + dup_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate gold audit"):
        run_gold_audit_session(
            queue_path=queue_path,
            output_path=output_path,
            linkage_path=linkage_path,
            reviewer="Dr. Fourth Reviewer",
            input_fn=lambda _: "",
        )

    # P1 #4 regression: digestless row selected for re-audit must NOT count as completed or be
    # returned when reviewer immediately enters 'q', while preserving prior record & revision history!
    digestless = rev.model_copy(update={"abstract_sha256": None, "article_title_sha256": None})
    output_path.write_text(digestless.model_dump_json() + "\n", encoding="utf-8")
    quit_records = run_gold_audit_session(
        queue_path=queue_path,
        output_path=output_path,
        linkage_path=linkage_path,
        reviewer="Dr. Fifth Reviewer",
        input_fn=lambda _: "q",
    )
    quit_out = capsys.readouterr().out
    assert "Gold audit progress: 0/1 eligible trials" in quit_out
    assert quit_records == []
    # Disk file still preserves prior digestless record and its 2-entry revision history untouched
    disk_after_quit: list[GoldAuditRecord] = load_jsonl_models(output_path, GoldAuditRecord)
    assert len(disk_after_quit) == 1
    assert len(disk_after_quit[0].revision_history) == 2

    # Completing the re-audit afterwards upgrades digests and preserves all 2 prior revisions (+1 new = 3)
    reaudit_inputs = iter(
        [
            "120",
            "enrolled 120 patients",
            "PHASE3",
            "Phase 3 Study",
            "true",
            "randomized",
            "DOUBLE_BLIND",
            "double-blind",
            "2",
            "2 arms",
            "DRUG",
            "oral drug",
            "Re-audited digestless row.",
            "Third-pass digest refresh.",
        ]
    )
    refreshed = run_gold_audit_session(
        queue_path=queue_path,
        output_path=output_path,
        linkage_path=linkage_path,
        reviewer="Dr. Fifth Reviewer",
        input_fn=lambda _: next(reaudit_inputs),
    )
    assert len(refreshed) == 1
    assert refreshed[0].abstract_sha256 == eligible_trial.abstract_sha256
    assert refreshed[0].article_title_sha256 == compute_title_sha256(eligible_trial.article_title)
    assert len(refreshed[0].revision_history) == 3
    assert refreshed[0].revision_history[0].reviewer == "Dr. Jane Doe"
    assert refreshed[0].revision_history[1].reviewer == "Dr. Second Reviewer"
    assert refreshed[0].revision_history[2].reviewer == "Dr. Fifth Reviewer"


def test_sixth_pass_gold_queue_validation_missing_manifest_and_drift_flag_check(
    tmp_path: Path,
) -> None:
    from trial_extract_bench.compare import build_benchmark_report
    from trial_extract_bench.fetch_data import validate_hydrated_trials_against_manifests
    from trial_extract_bench.metrics import evaluate_against_gold
    from trial_extract_bench.regex_baseline import run_regex_baseline
    from trial_extract_bench.schema import GoldFieldAudit

    abstract = (
        "This randomized, double-blind, phase 3 trial enrolled 120 patients across 2 arms "
        "receiving oral drug or placebo for 12 weeks. " * 4
    )
    trial = _trial("NCT00106171", "55551111", abstract, enrollment_reg=120)

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()

    silver_path = data_dir / "silver_trials_200.jsonl"
    silver_man_path = data_dir / "silver_manifest_200.jsonl"
    gold_queue_path = data_dir / "gold_audit_queue_40.jsonl"
    gold_man_path = data_dir / "gold_audit_queue_manifest_40.jsonl"
    linkage_path = data_dir / "linkage_adjudication_200.jsonl"
    gold_out_path = data_dir / "gold_audit_40.jsonl"

    silver_path.write_text(trial.model_dump_json() + "\n", encoding="utf-8")
    gold_queue_path.write_text(trial.model_dump_json() + "\n", encoding="utf-8")
    silver_man_path.write_text(trial.to_manifest().model_dump_json() + "\n", encoding="utf-8")
    gold_man_path.write_text(trial.to_manifest().model_dump_json() + "\n", encoding="utf-8")
    adj = TrialLinkageRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=trial.abstract_sha256,
        article_title_sha256=compute_title_sha256(trial.article_title),
        linkage_status="verified_nct_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Verified primary trial.",
    )
    linkage_path.write_text(adj.model_dump_json() + "\n", encoding="utf-8")

    # 1. Increasing hydrated gold-queue enrollment by +3000 while leaving manifests & prose hashes
    #    intact MUST fail closed in audit CLI BEFORE prompting or writing, and in compare!
    tampered_queue_trial = trial.model_copy(
        update={
            "registry_labels": trial.registry_labels.model_copy(
                update={"enrollment_n": (trial.registry_labels.enrollment_n or 0) + 3000}
            )
        }
    )
    assert tampered_queue_trial.has_valid_abstract_digest() is True
    gold_queue_path.write_text(tampered_queue_trial.model_dump_json() + "\n", encoding="utf-8")

    prompts_called = 0

    def _never_prompt(_msg: str) -> str:
        nonlocal prompts_called
        prompts_called += 1
        return "q"

    with pytest.raises(ValueError, match="disagrees with committed gold queue manifest"):
        run_gold_audit_session(
            queue_path=gold_queue_path,
            output_path=gold_out_path,
            linkage_path=linkage_path,
            reviewer="Dr. Guard",
            input_fn=_never_prompt,
        )
    assert prompts_called == 0
    assert not gold_out_path.exists()

    with pytest.raises(ValueError, match="disagrees with committed gold queue manifest"):
        validate_hydrated_trials_against_manifests(data_dir, [trial], require_manifests=True)

    # Restore clean gold queue
    gold_queue_path.write_text(trial.model_dump_json() + "\n", encoding="utf-8")

    # 2. Hydrated gold queue existing WITHOUT its manifest MUST fail closed in both audit CLI & compare!
    gold_man_path.unlink()
    with pytest.raises(FileNotFoundError, match="Missing committed gold queue manifest"):
        run_gold_audit_session(
            queue_path=gold_queue_path,
            output_path=gold_out_path,
            linkage_path=linkage_path,
            reviewer="Dr. Guard",
            input_fn=_never_prompt,
        )
    with pytest.raises(FileNotFoundError, match="without committed manifest"):
        validate_hydrated_trials_against_manifests(data_dir, [trial], require_manifests=True)

    # Restore gold manifest, verify gold manifest disagreeing with silver manifest fails closed
    bad_gold_man = tampered_queue_trial.to_manifest()
    gold_man_path.write_text(bad_gold_man.model_dump_json() + "\n", encoding="utf-8")
    gold_queue_path.write_text(tampered_queue_trial.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees with silver manifest counterpart"):
        run_gold_audit_session(
            queue_path=gold_queue_path,
            output_path=gold_out_path,
            linkage_path=linkage_path,
            reviewer="Dr. Guard",
            input_fn=_never_prompt,
        )

    # Restore matching clean queue & manifest
    gold_man_path.write_text(trial.to_manifest().model_dump_json() + "\n", encoding="utf-8")
    gold_queue_path.write_text(trial.model_dump_json() + "\n", encoding="utf-8")

    # 3. Corrupted stored registry_drift flag in gold_audit_40.jsonl fails closed at scoring & compare!
    corrupted_gold = GoldAuditRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=trial.abstract_sha256,
        article_title_sha256=compute_title_sha256(trial.article_title),
        auditor="Dr. Guard",
        audited_at_utc="2026-12-02T00:00:00Z",
        fields={
            "enrollment_n": GoldFieldAudit(
                field_status="stated",
                gold_value=120,
                stated_in_abstract=True,
                registry_drift=True,  # Corrupted! Silver enrollment_n is ALSO 120!
                evidence_quote="120 patients",
            ),
            "study_phase": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "is_randomized": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "masking_level": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "arm_count": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "intervention_type": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
        },
    )
    preds = run_regex_baseline([trial])
    with pytest.raises(
        ValueError, match="stored registry_drift=True disagrees with verified silver"
    ):
        evaluate_against_gold([trial], [corrupted_gold], preds)

    gold_out_path.write_text(corrupted_gold.model_dump_json() + "\n", encoding="utf-8")
    (art_dir / "regex_baseline_predictions.jsonl").write_text(
        preds[0].model_dump_json() + "\n", encoding="utf-8"
    )
    with pytest.raises(
        ValueError, match="stored registry_drift=True disagrees with verified silver"
    ):
        build_benchmark_report(data_dir, art_dir)


def test_seventh_pass_gold_queue_binding_duplicates_missing_manifest_and_cli_drift_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trial_extract_bench.compare import build_benchmark_report
    from trial_extract_bench.metrics import evaluate_against_gold
    from trial_extract_bench.regex_baseline import run_regex_baseline
    from trial_extract_bench.schema import GoldFieldAudit

    abstract = (
        "This randomized, double-blind, phase 3 trial enrolled 120 patients across 2 arms "
        "receiving oral drug or placebo for 12 weeks. " * 4
    )
    queued_trial = _trial("NCT00106171", "18000001", abstract, enrollment_reg=120)
    off_queue_trial = _trial("NCT00422799", "18000002", abstract, enrollment_reg=120)

    def _valid_adj(t: TrialRecord) -> TrialLinkageRecord:
        return TrialLinkageRecord(
            nct_id=t.nct_id,
            pmid=t.pmid,
            abstract_sha256=t.abstract_sha256,
            article_title_sha256=compute_title_sha256(t.article_title),
            linkage_status="verified_nct_primary",
            article_class="primary_report",
            eligible_for_silver=True,
            eligible_for_gold=True,
            reason="Verified primary trial.",
        )

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()

    silver_path = data_dir / "silver_trials_200.jsonl"
    silver_man_path = data_dir / "silver_manifest_200.jsonl"
    gold_queue_path = data_dir / "gold_audit_queue_40.jsonl"
    gold_man_path = data_dir / "gold_audit_queue_manifest_40.jsonl"
    linkage_path = data_dir / "linkage_adjudication_200.jsonl"
    gold_out_path = data_dir / "gold_audit_40.jsonl"

    silver_path.write_text(
        queued_trial.model_dump_json() + "\n" + off_queue_trial.model_dump_json() + "\n",
        encoding="utf-8",
    )
    silver_man_path.write_text(
        queued_trial.to_manifest().model_dump_json()
        + "\n"
        + off_queue_trial.to_manifest().model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    # Only NCT00106171 is in the committed gold queue manifest; NCT00422799 is off-queue!
    gold_queue_path.write_text(queued_trial.model_dump_json() + "\n", encoding="utf-8")
    gold_man_path.write_text(queued_trial.to_manifest().model_dump_json() + "\n", encoding="utf-8")
    linkage_path.write_text(
        _valid_adj(queued_trial).model_dump_json()
        + "\n"
        + _valid_adj(off_queue_trial).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    preds = run_regex_baseline([queued_trial, off_queue_trial])
    (art_dir / "regex_baseline_predictions.jsonl").write_text(
        "\n".join(p.model_dump_json() for p in preds) + "\n", encoding="utf-8"
    )

    def _valid_gold(t: TrialRecord, *, enrollment_drift: bool = False) -> GoldAuditRecord:
        return GoldAuditRecord(
            nct_id=t.nct_id,
            pmid=t.pmid,
            abstract_sha256=t.abstract_sha256,
            article_title_sha256=compute_title_sha256(t.article_title),
            auditor="Dr. Initial",
            audited_at_utc="2026-12-02T00:00:00Z",
            fields={
                "enrollment_n": GoldFieldAudit(
                    field_status="stated",
                    gold_value=120,
                    stated_in_abstract=True,
                    registry_drift=enrollment_drift,
                    evidence_quote="120 patients",
                ),
                "study_phase": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "is_randomized": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "masking_level": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "arm_count": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "intervention_type": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
            },
            revision_history=[
                {
                    "reviewer": "Dr. Initial",
                    "timestamp_utc": "2026-12-02T00:00:00Z",
                    "codebook_version": "codebook-v2",
                    "summary": "Initial pass.",
                }
            ],
        )

    valid_queued_gold = _valid_gold(queued_trial, enrollment_drift=False)
    valid_off_queue_gold = _valid_gold(off_queue_trial, enrollment_drift=False)

    # 1. P1 #1: Appending a digest-valid off-queue audit (NCT00422799) must fail closed before writing a report
    gold_out_path.write_text(
        valid_queued_gold.model_dump_json() + "\n" + valid_off_queue_gold.model_dump_json() + "\n",
        encoding="utf-8",
    )
    summary_path = art_dir / "benchmark_summary.json"
    with pytest.raises(ValueError, match="Off-queue gold audit record"):
        build_benchmark_report(data_dir, art_dir)
    assert not summary_path.exists()
    with pytest.raises(ValueError, match="Off-queue gold audit record"):
        evaluate_against_gold(
            [queued_trial, off_queue_trial],
            [valid_queued_gold, valid_off_queue_gold],
            preds,
            gold_queue_ncts={"NCT00106171"},
        )

    # 2. P1 #1: Duplicating a legitimate gold audit row must raise ValueError (never silently drop to N-1)
    gold_out_path.write_text(
        valid_queued_gold.model_dump_json() + "\n" + valid_queued_gold.model_dump_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate gold audit record"):
        build_benchmark_report(data_dir, art_dir)
    assert not summary_path.exists()

    # Restore single valid queued gold row
    gold_out_path.write_text(valid_queued_gold.model_dump_json() + "\n", encoding="utf-8")

    # 3. P1 #1: Removing BOTH hydrated gold queue AND its manifest must fail closed when scoring gold audits
    gold_queue_path.unlink()
    gold_man_path.unlink()
    with pytest.raises(FileNotFoundError, match="Missing committed gold queue manifest"):
        build_benchmark_report(data_dir, art_dir)
    assert not summary_path.exists()

    # Offline scoring from verified inputs succeeds with committed manifest even when hydrated gold queue is absent
    gold_man_path.write_text(queued_trial.to_manifest().model_dump_json() + "\n", encoding="utf-8")
    offline_summary = build_benchmark_report(data_dir, art_dir)
    assert offline_summary["n_gold_audited_trials"] == 1

    # Restore hydrated gold queue for CLI drift-consistency test
    gold_queue_path.write_text(queued_trial.model_dump_json() + "\n", encoding="utf-8")

    # 4. P1 #2: Flipping NCT00106171.enrollment_n.registry_drift means audit CLI MUST NOT count it complete
    flipped_gold = _valid_gold(queued_trial, enrollment_drift=True)
    gold_out_path.write_text(flipped_gold.model_dump_json() + "\n", encoding="utf-8")

    # Early-quit ('q') sees 0/1 complete, 1 stale/drift-mismatched awaiting re-audit, and leaves file intact
    quit_iter = iter(["q"])
    early_quit_res = run_gold_audit_session(
        queue_path=gold_queue_path,
        output_path=gold_out_path,
        linkage_path=linkage_path,
        reviewer="Dr. Repair",
        input_fn=lambda _p: next(quit_iter),
    )
    early_out = capsys.readouterr().out
    assert "0/1 eligible trials" in early_out
    assert "1 stale/drift-mismatched awaiting re-audit" in early_out
    assert early_quit_res == []

    # Re-auditing repairs registry_drift to False AND preserves prior revision_history
    repair_answers = iter(
        [
            "120",
            "120 patients",
            "null",
            "null",
            "null",
            "null",
            "null",
            "",
            "Repaired drift consistency.",
        ]
    )
    repaired = run_gold_audit_session(
        queue_path=gold_queue_path,
        output_path=gold_out_path,
        linkage_path=linkage_path,
        reviewer="Dr. Repair",
        input_fn=lambda _p: next(repair_answers),
    )
    assert len(repaired) == 1
    assert repaired[0].fields["enrollment_n"].registry_drift is False
    assert len(repaired[0].revision_history) == 2
    assert repaired[0].revision_history[0].reviewer == "Dr. Initial"
    assert repaired[0].revision_history[1].reviewer == "Dr. Repair"

    # Now compare succeeds cleanly on the repaired gold audit
    repaired_summary = build_benchmark_report(data_dir, art_dir)
    assert repaired_summary["n_gold_audited_trials"] == 1


def test_eighth_pass_gold_quote_validation_stale_rejection_and_off_queue_consistency(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trial_extract_bench.compare import build_benchmark_report
    from trial_extract_bench.metrics import evaluate_against_gold
    from trial_extract_bench.regex_baseline import run_regex_baseline
    from trial_extract_bench.schema import GoldFieldAudit

    abstract = (
        "This randomized, double-blind, phase 3 trial enrolled 120 patients across 2 arms "
        "receiving oral drug or placebo for 12 weeks. " * 4
    )
    queued_trial = _trial("NCT00106171", "19000001", abstract, enrollment_reg=120)
    off_queue_trial = _trial("NCT00422799", "19000002", abstract, enrollment_reg=120)

    def _valid_adj(t: TrialRecord) -> TrialLinkageRecord:
        return TrialLinkageRecord(
            nct_id=t.nct_id,
            pmid=t.pmid,
            abstract_sha256=t.abstract_sha256,
            article_title_sha256=compute_title_sha256(t.article_title),
            linkage_status="verified_nct_primary",
            article_class="primary_report",
            eligible_for_silver=True,
            eligible_for_gold=True,
            reason="Verified primary trial.",
        )

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()

    (data_dir / "silver_trials_200.jsonl").write_text(
        queued_trial.model_dump_json() + "\n" + off_queue_trial.model_dump_json() + "\n",
        encoding="utf-8",
    )
    (data_dir / "silver_manifest_200.jsonl").write_text(
        queued_trial.to_manifest().model_dump_json()
        + "\n"
        + off_queue_trial.to_manifest().model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    gold_queue_path = data_dir / "gold_audit_queue_40.jsonl"
    gold_man_path = data_dir / "gold_audit_queue_manifest_40.jsonl"
    linkage_path = data_dir / "linkage_adjudication_200.jsonl"
    gold_out_path = data_dir / "gold_audit_40.jsonl"

    gold_queue_path.write_text(queued_trial.model_dump_json() + "\n", encoding="utf-8")
    gold_man_path.write_text(queued_trial.to_manifest().model_dump_json() + "\n", encoding="utf-8")
    linkage_path.write_text(
        _valid_adj(queued_trial).model_dump_json()
        + "\n"
        + _valid_adj(off_queue_trial).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    preds = run_regex_baseline([queued_trial, off_queue_trial])
    (art_dir / "regex_baseline_predictions.jsonl").write_text(
        "\n".join(p.model_dump_json() for p in preds) + "\n", encoding="utf-8"
    )

    def _make_gold(
        t: TrialRecord,
        *,
        enrollment_val: int = 120,
        enrollment_quote: str = "120 patients",
        enrollment_drift: bool = False,
        phase_quote: str = "Phase 3 Study",  # exact substring of article_title
        title_sha: str | None = None,
    ) -> GoldAuditRecord:
        return GoldAuditRecord(
            nct_id=t.nct_id,
            pmid=t.pmid,
            abstract_sha256=t.abstract_sha256,
            article_title_sha256=(
                compute_title_sha256(t.article_title) if title_sha is None else title_sha
            ),
            auditor="Dr. Initial",
            audited_at_utc="2026-12-02T00:00:00Z",
            fields={
                "enrollment_n": GoldFieldAudit(
                    field_status="stated",
                    gold_value=enrollment_val,
                    stated_in_abstract=True,
                    registry_drift=enrollment_drift,
                    evidence_quote=enrollment_quote,
                ),
                "study_phase": GoldFieldAudit(
                    field_status="stated",
                    gold_value="PHASE3",
                    stated_in_abstract=True,
                    registry_drift=False,
                    evidence_quote=phase_quote,
                ),
                "is_randomized": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "masking_level": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "arm_count": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "intervention_type": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
            },
            revision_history=[
                {
                    "reviewer": "Dr. Initial",
                    "timestamp_utc": "2026-12-02T00:00:00Z",
                    "codebook_version": "codebook-v2",
                    "summary": "Initial pass.",
                }
            ],
        )

    # 1. Invented quote + modified gold value + consistent drift flag MUST fail scoring AND CLI completion
    invented_gold = _make_gold(
        queued_trial,
        enrollment_val=150,
        enrollment_quote="150 fabricated participants not in text",
        enrollment_drift=True,
    )
    gold_out_path.write_text(invented_gold.model_dump_json() + "\n", encoding="utf-8")
    summary_path = art_dir / "benchmark_summary.json"
    with pytest.raises(ValueError, match="failed exact title-or-abstract verification"):
        evaluate_against_gold([queued_trial], [invented_gold], preds)
    with pytest.raises(ValueError, match="failed exact title-or-abstract verification"):
        build_benchmark_report(data_dir, art_dir)
    assert not summary_path.exists()

    # CLI does NOT count the invented-quote record as complete, and early-quit ('q') leaves it reopened
    quit_iter = iter(["q"])
    cli_res = run_gold_audit_session(
        queue_path=gold_queue_path,
        output_path=gold_out_path,
        linkage_path=linkage_path,
        reviewer="Dr. Reviewer",
        input_fn=lambda _p: next(quit_iter),
    )
    cli_out = capsys.readouterr().out
    assert "0/1 eligible trials" in cli_out
    assert cli_res == []

    # 2. Stale article_title_sha256 MUST fail closed at scoring (NEVER silently dropping 36 -> 35),
    #    while CLI still reopens it cleanly for review!
    stale_title_gold = _make_gold(queued_trial, title_sha="0" * 64)
    gold_out_path.write_text(stale_title_gold.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="article_title_sha256"):
        build_benchmark_report(data_dir, art_dir)
    assert not summary_path.exists()
    with pytest.raises(ValueError, match="article_title_sha256"):
        evaluate_against_gold([queued_trial], [stale_title_gold], preds)

    # CLI reopens the stale-title record and allows repairing it while preserving revision_history
    repair_inputs = iter(
        [
            "120",
            "120 patients",
            "PHASE3",
            "Phase 3 Study",  # valid verbatim title quote
            "null",
            "null",
            "null",
            "null",
            "",
            "Re-verified stale title digest.",
        ]
    )
    repaired = run_gold_audit_session(
        queue_path=gold_queue_path,
        output_path=gold_out_path,
        linkage_path=linkage_path,
        reviewer="Dr. Reviewer",
        input_fn=lambda _p: next(repair_inputs),
    )
    assert len(repaired) == 1
    assert repaired[0].article_title_sha256 == compute_title_sha256(queued_trial.article_title)
    assert len(repaired[0].revision_history) == 2

    # Valid title-quote + exact abstract-quote record passes compare cleanly
    ok_summary = build_benchmark_report(data_dir, art_dir)
    assert ok_summary["n_gold_audited_trials"] == 1

    # 3. Off-queue consistency: audit CLI, evaluate_against_gold, AND compare ALL reject off-queue audits
    off_queue_gold = _make_gold(off_queue_trial)
    gold_out_path.write_text(
        repaired[0].model_dump_json() + "\n" + off_queue_gold.model_dump_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Off-queue gold audit record"):
        run_gold_audit_session(
            queue_path=gold_queue_path,
            output_path=gold_out_path,
            linkage_path=linkage_path,
            reviewer="Dr. Reviewer",
            input_fn=lambda _p: "q",
        )
    with pytest.raises(ValueError, match="Off-queue gold audit record"):
        build_benchmark_report(data_dir, art_dir)
    with pytest.raises(ValueError, match="no matching verified trial"):
        evaluate_against_gold([queued_trial], [off_queue_gold], preds)


def test_ninth_pass_numeric_gold_evidence_validation_and_ambiguous_review_routing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trial_extract_bench.compare import build_benchmark_report
    from trial_extract_bench.metrics import (
        evaluate_against_gold,
        find_gold_audit_evidence_review_items,
        verify_gold_field_evidence,
    )
    from trial_extract_bench.regex_baseline import run_regex_baseline
    from trial_extract_bench.schema import GoldFieldAudit

    abstract = (
        "One hundred thirteen people were randomized 1:1 to observation or immediate treatment "
        "in this double-blind phase 3 trial. Of the 113 enrolled patients, 102 completed follow-up. "
        * 3
    )
    trial = _trial("NCT00106171", "19100001", abstract, enrollment_reg=113)
    adj = TrialLinkageRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=trial.abstract_sha256,
        article_title_sha256=compute_title_sha256(trial.article_title),
        linkage_status="verified_nct_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Verified primary trial.",
    )

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()
    (data_dir / "silver_trials_200.jsonl").write_text(
        trial.model_dump_json() + "\n", encoding="utf-8"
    )
    (data_dir / "silver_manifest_200.jsonl").write_text(
        trial.to_manifest().model_dump_json() + "\n", encoding="utf-8"
    )
    gold_queue_path = data_dir / "gold_audit_queue_40.jsonl"
    gold_queue_path.write_text(trial.model_dump_json() + "\n", encoding="utf-8")
    (data_dir / "gold_audit_queue_manifest_40.jsonl").write_text(
        trial.to_manifest().model_dump_json() + "\n", encoding="utf-8"
    )
    linkage_path = data_dir / "linkage_adjudication_200.jsonl"
    linkage_path.write_text(adj.model_dump_json() + "\n", encoding="utf-8")
    preds = run_regex_baseline([trial])
    (art_dir / "regex_baseline_predictions.jsonl").write_text(
        "\n".join(p.model_dump_json() for p in preds) + "\n", encoding="utf-8"
    )
    gold_out_path = data_dir / "gold_audit_40.jsonl"

    def _make_gold(
        *,
        enrollment_val: int = 113,
        enrollment_quote: str = "One hundred thirteen people were randomized",
        enrollment_drift: bool = False,
        arm_val: int = 2,
        arm_quote: str = "randomized 1:1 to observation or immediate treatment",
        arm_drift: bool = False,
    ) -> GoldAuditRecord:
        return GoldAuditRecord(
            nct_id=trial.nct_id,
            pmid=trial.pmid,
            abstract_sha256=trial.abstract_sha256,
            article_title_sha256=compute_title_sha256(trial.article_title),
            auditor="Dr. Initial",
            audited_at_utc="2026-12-02T00:00:00Z",
            fields={
                "enrollment_n": GoldFieldAudit(
                    field_status="stated",
                    gold_value=enrollment_val,
                    stated_in_abstract=True,
                    registry_drift=enrollment_drift,
                    evidence_quote=enrollment_quote,
                ),
                "study_phase": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "is_randomized": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "masking_level": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "arm_count": GoldFieldAudit(
                    field_status="stated",
                    gold_value=arm_val,
                    stated_in_abstract=True,
                    registry_drift=arm_drift,
                    evidence_quote=arm_quote,
                ),
                "intervention_type": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
            },
            revision_history=[
                {
                    "reviewer": "Dr. Initial",
                    "timestamp_utc": "2026-12-02T00:00:00Z",
                    "codebook_version": "codebook-v2",
                    "summary": "Initial pass.",
                }
            ],
        )

    # 1. Tampering NCT00106171.enrollment_n from 113 -> 3113 and updating registry_drift=True
    #    while leaving the quote supporting 113 MUST fail scoring AND CLI completion.
    tampered_3113 = _make_gold(enrollment_val=3113, enrollment_drift=True)
    gold_out_path.write_text(tampered_3113.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="numeric_mismatch"):
        evaluate_against_gold([trial], [tampered_3113], preds)
    with pytest.raises(ValueError, match="numeric_mismatch"):
        build_benchmark_report(data_dir, art_dir)
    assert not (art_dir / "benchmark_summary.json").exists()

    # Audit CLI does NOT count tampered record complete, reopens it, and preserves revision_history on early quit
    early_quit = run_gold_audit_session(
        queue_path=gold_queue_path,
        output_path=gold_out_path,
        linkage_path=linkage_path,
        reviewer="Dr. Reviewer",
        input_fn=lambda _p: "q",
    )
    out_q = capsys.readouterr().out
    assert "0/1 eligible trials" in out_q
    assert early_quit == []
    assert len(load_jsonl_models(gold_out_path, GoldAuditRecord)[0].revision_history) == 1

    # 2. Tampering arm_count to 5 against unambiguous "1:1" ratio or using a numberless enrollment quote also fails
    tampered_arms = _make_gold(arm_val=5, arm_drift=True)
    with pytest.raises(ValueError, match="numeric_mismatch"):
        evaluate_against_gold([trial], [tampered_arms], preds)

    numberless_enroll = _make_gold(
        enrollment_val=113, enrollment_quote="people were randomized", enrollment_drift=False
    )
    with pytest.raises(ValueError, match="numeric_unverified"):
        evaluate_against_gold([trial], [numberless_enroll], preds)

    # 3. Interactive CLI rejects 3113, rejects numberless enrollment quote, rejects arm_count=5 on 1:1,
    #    and routes ambiguous multi-number quote ("Of the 113 enrolled patients, 102 completed follow-up.")
    #    to human-review confirmation (first declining 'n', then confirming 'y').
    cli_inputs = iter(
        [
            # enrollment_n attempt 1: 3113 contradicts "One hundred thirteen" -> rejected
            "3113",
            "One hundred thirteen people were randomized",
            # enrollment_n attempt 2: numberless quote -> rejected
            "113",
            "people were randomized",
            # enrollment_n attempt 3: ambiguous multi-number quote -> decline review ('n')
            "113",
            "Of the 113 enrolled patients, 102 completed follow-up.",
            "n",
            # enrollment_n attempt 4: ambiguous multi-number quote -> confirm review ('y')
            "113",
            "Of the 113 enrolled patients, 102 completed follow-up.",
            "y",
            # study_phase, is_randomized, masking_level
            "null",
            "null",
            "null",
            # arm_count attempt 1: 5 contradicts 1:1 -> rejected
            "5",
            "randomized 1:1 to observation or immediate treatment",
            # arm_count attempt 2: valid unambiguous 2 on 1:1 -> accepted without review prompt
            "2",
            "randomized 1:1 to observation or immediate treatment",
            # intervention_type, note, summary
            "null",
            "",
            "Repaired numeric evidence with human confirmation.",
        ]
    )
    repaired = run_gold_audit_session(
        queue_path=gold_queue_path,
        output_path=gold_out_path,
        linkage_path=linkage_path,
        reviewer="Dr. Reviewer",
        input_fn=lambda _p: next(cli_inputs),
    )
    cli_out = capsys.readouterr().out
    assert "numeric_mismatch" in cli_out
    assert "numeric_unverified" in cli_out
    assert "Ambiguous numeric evidence (numeric_ambiguous_multi)" in cli_out
    assert "Routed back for review" in cli_out
    assert len(repaired) == 1
    assert repaired[0].fields["enrollment_n"].gold_value == 113
    assert repaired[0].fields["enrollment_n"].registry_drift is False
    assert len(repaired[0].revision_history) == 2

    # Shared helper flags the ambiguous multi-number slot for human review while scoring passes cleanly
    review_items = find_gold_audit_evidence_review_items(repaired[0], trial)
    assert [fname for fname, _ in review_items] == ["enrollment_n"]
    assert review_items[0][1].status == "numeric_ambiguous_multi"
    assert (
        verify_gold_field_evidence(
            trial, "enrollment_n", 113, "One hundred thirteen people were randomized"
        ).needs_human_review
        is False
    )

    ok_summary = build_benchmark_report(data_dir, art_dir)
    assert ok_summary["n_gold_audited_trials"] == 1


def test_tenth_pass_field_specific_gold_numeric_units_ratios_and_disjoint_sums(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trial_extract_bench.compare import build_benchmark_report
    from trial_extract_bench.metrics import evaluate_against_gold, verify_gold_field_evidence
    from trial_extract_bench.regex_baseline import run_regex_baseline
    from trial_extract_bench.schema import GoldFieldAudit

    abstract = (
        "Conducted at 32 sites, this randomized, double-blind, phase 3 trial had a "
        "screening-to-eligibility ratio of 3:1. Overall, 220 (86%) patients were randomly assigned "
        "2:1 to letermovir (n = 145) or placebo (n = 75). Separately, 120 patients were randomized "
        "and 100 were analyzed in the primary analysis population (n = 100); randomized population "
        "(n = 120) and primary analysis population (n = 100). A total of 18 participants with "
        "metabolic syndrome and 17 healthy controls were enrolled in an ancillary cohort. "
    )
    trial = _trial("NCT03930615", "20100001", abstract, enrollment_reg=220)
    adj = TrialLinkageRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=trial.abstract_sha256,
        article_title_sha256=compute_title_sha256(trial.article_title),
        linkage_status="verified_nct_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Verified primary trial.",
    )

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()
    (data_dir / "silver_trials_200.jsonl").write_text(
        trial.model_dump_json() + "\n", encoding="utf-8"
    )
    (data_dir / "silver_manifest_200.jsonl").write_text(
        trial.to_manifest().model_dump_json() + "\n", encoding="utf-8"
    )
    gold_queue_path = data_dir / "gold_audit_queue_40.jsonl"
    gold_queue_path.write_text(trial.model_dump_json() + "\n", encoding="utf-8")
    (data_dir / "gold_audit_queue_manifest_40.jsonl").write_text(
        trial.to_manifest().model_dump_json() + "\n", encoding="utf-8"
    )
    linkage_path = data_dir / "linkage_adjudication_200.jsonl"
    linkage_path.write_text(adj.model_dump_json() + "\n", encoding="utf-8")
    preds = run_regex_baseline([trial])
    (art_dir / "regex_baseline_predictions.jsonl").write_text(
        "\n".join(p.model_dump_json() for p in preds) + "\n", encoding="utf-8"
    )
    gold_out_path = data_dir / "gold_audit_40.jsonl"

    def _make_gold(
        *,
        enrollment_val: int = 220,
        enrollment_quote: str = "220 (86%) patients were randomly assigned",
        enrollment_drift: bool = False,
        arm_val: int = 2,
        arm_quote: str = "randomly assigned 2:1 to letermovir (n = 145) or placebo (n = 75)",
        arm_drift: bool = False,
    ) -> GoldAuditRecord:
        return GoldAuditRecord(
            nct_id=trial.nct_id,
            pmid=trial.pmid,
            abstract_sha256=trial.abstract_sha256,
            article_title_sha256=compute_title_sha256(trial.article_title),
            auditor="Dr. Initial",
            audited_at_utc="2026-12-02T00:00:00Z",
            fields={
                "enrollment_n": GoldFieldAudit(
                    field_status="stated",
                    gold_value=enrollment_val,
                    stated_in_abstract=True,
                    registry_drift=enrollment_drift,
                    evidence_quote=enrollment_quote,
                ),
                "study_phase": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "is_randomized": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "masking_level": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "arm_count": GoldFieldAudit(
                    field_status="stated",
                    gold_value=arm_val,
                    stated_in_abstract=True,
                    registry_drift=arm_drift,
                    evidence_quote=arm_quote,
                ),
                "intervention_type": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
            },
            revision_history=[
                {
                    "reviewer": "Dr. Initial",
                    "timestamp_utc": "2026-12-02T00:00:00Z",
                    "codebook_version": "codebook-v2",
                    "summary": "Initial pass.",
                }
            ],
        )

    # 1. Mutating NCT03930615 enrollment from 220 -> 32 citing exact verbatim phrase "at 32 sites"
    #    MUST fail scoring (evaluate_against_gold + build_benchmark_report) AND CLI completion!
    site_gold = _make_gold(enrollment_val=32, enrollment_quote="at 32 sites", enrollment_drift=True)
    gold_out_path.write_text(site_gold.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="enrollment_context_missing"):
        evaluate_against_gold([trial], [site_gold], preds)
    with pytest.raises(ValueError, match="enrollment_context_missing"):
        build_benchmark_report(data_dir, art_dir)
    assert not (art_dir / "benchmark_summary.json").exists()

    early_quit = run_gold_audit_session(
        queue_path=gold_queue_path,
        output_path=gold_out_path,
        linkage_path=linkage_path,
        reviewer="Dr. Reviewer",
        input_fn=lambda _p: "q",
    )
    assert "0/1 eligible trials" in capsys.readouterr().out
    assert early_quit == []

    # 2. Citing a screening-to-eligibility ratio ("screening-to-eligibility ratio of 3:1") as
    #    arm_count MUST fail scoring AND CLI completion!
    screen_ratio_gold = _make_gold(
        arm_val=2,
        arm_quote="screening-to-eligibility ratio of 3:1",
        arm_drift=False,
    )
    gold_out_path.write_text(screen_ratio_gold.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non_allocation_ratio"):
        evaluate_against_gold([trial], [screen_ratio_gold], preds)
    with pytest.raises(ValueError, match="non_allocation_ratio"):
        build_benchmark_report(data_dir, art_dir)

    # 3. Summing overlapping randomized + analysis populations MUST fail scoring AND CLI completion!
    for overlap_quote in (
        "120 patients were randomized and 100 were analyzed",
        "randomized population (n = 120) and primary analysis population (n = 100)",
    ):
        overlap_gold = _make_gold(
            enrollment_val=220,
            enrollment_quote=overlap_quote,
            enrollment_drift=False,
        )
        with pytest.raises(ValueError, match="overlapping_population_sum"):
            evaluate_against_gold([trial], [overlap_gold], preds)

    # Positive controls: demonstrably disjoint arm sum (145 + 75 = 220) is unambiguous;
    # demonstrably disjoint cohort sum (18 + 17 = 35) passes with human review flagged.
    disjoint_arms_res = verify_gold_field_evidence(
        trial, "enrollment_n", 220, "letermovir (n = 145) or placebo (n = 75)"
    )
    assert disjoint_arms_res.ok is True and disjoint_arms_res.needs_human_review is False
    disjoint_cohorts_res = verify_gold_field_evidence(
        trial,
        "enrollment_n",
        35,
        "A total of 18 participants with metabolic syndrome and 17 healthy controls were enrolled",
    )
    assert (
        disjoint_cohorts_res.ok is True
        and disjoint_cohorts_res.status == "numeric_ambiguous_sum"
        and disjoint_cohorts_res.needs_human_review is True
    )

    # 4. Interactive CLI entry enforces the exact same shared rules: rejects "at 32 sites",
    #    rejects overlapping randomized+analyzed sum, accepts valid disjoint sum, rejects
    #    screening-to-eligibility ratio, and accepts genuine allocation ratio.
    cli_inputs = iter(
        [
            # enrollment_n attempt 1: "at 32 sites" -> rejected (enrollment_context_missing)
            "32",
            "at 32 sites",
            # enrollment_n attempt 2: overlapping randomized + analyzed -> rejected (overlapping_population_sum)
            "220",
            "120 patients were randomized and 100 were analyzed",
            # enrollment_n attempt 3: valid disjoint arms sum 145 + 75 = 220 -> accepted
            "220",
            "letermovir (n = 145) or placebo (n = 75)",
            # study_phase, is_randomized, masking_level
            "null",
            "null",
            "null",
            # arm_count attempt 1: screening-to-eligibility ratio -> rejected (non_allocation_ratio)
            "2",
            "screening-to-eligibility ratio of 3:1",
            # arm_count attempt 2: genuine 2:1 allocation ratio -> accepted
            "2",
            "randomly assigned 2:1 to letermovir (n = 145) or placebo (n = 75)",
            # intervention_type, note, summary
            "null",
            "",
            "Repaired with field-specific numeric evidence.",
        ]
    )
    repaired = run_gold_audit_session(
        queue_path=gold_queue_path,
        output_path=gold_out_path,
        linkage_path=linkage_path,
        reviewer="Dr. Reviewer",
        input_fn=lambda _p: next(cli_inputs),
    )
    out = capsys.readouterr().out
    assert "enrollment_context_missing" in out
    assert "overlapping_population_sum" in out
    assert "non_allocation_ratio" in out
    assert len(repaired) == 1
    assert repaired[0].fields["enrollment_n"].gold_value == 220
    assert repaired[0].fields["arm_count"].gold_value == 2
    assert build_benchmark_report(data_dir, art_dir)["n_gold_audited_trials"] == 1
