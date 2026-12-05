"""Interactive human gold-audit CLI enforcing fail-closed linkage, blind first pass, and exact quotes."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .schema import (
    EXTRACTION_FIELDS,
    AuditRevision,
    GoldAuditRecord,
    GoldFieldAudit,
    TrialLinkageRecord,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
    validate_typed_field_value,
)


def load_jsonl_models(path: Path, model_cls: type) -> list:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        return [model_cls.model_validate_json(line) for line in fh if line.strip()]


def _parse_typed(field_name: str, raw: str) -> int | bool | str | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("null", "none", "n/a", "-"):
        return None
    if field_name in ("enrollment_n", "arm_count"):
        val: int | bool | str = int(cleaned.replace(",", ""))
    elif field_name == "is_randomized":
        if cleaned.lower() in ("true", "t", "yes", "y", "1"):
            val = True
        elif cleaned.lower() in ("false", "f", "no", "n", "0"):
            val = False
        else:
            raise ValueError("Enter true, false, null, or ambiguous")
    else:
        val = cleaned.upper()
    validate_typed_field_value(field_name, val)
    return val


def _write_gold_audits(output_path: Path, records: list[GoldAuditRecord]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda rec: rec.nct_id)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in ordered:
            fh.write(rec.model_dump_json() + "\n")


def run_gold_audit_session(
    queue_path: Path,
    output_path: Path,
    *,
    linkage_path: Path | None = None,
    reviewer: str | None = None,
    revise_nct: str | None = None,
    input_fn: Callable[[str], str] = input,
) -> list[GoldAuditRecord]:
    """Interactively audit or revise gold-eligible trials blind to registry defaults.

    - Skips any trial that is quarantined or lacks an exact ``(nct_id, pmid, abstract_sha256, article_title_sha256)``
      adjudication with ``eligible_for_gold=True``.
    - Never displays registry labels during first-pass abstract extraction.
    - Verifies every stated evidence quote as an exact verbatim substring of ``article_title`` or ``abstract_text``.
    - Fails closed if ``output_path`` contains duplicate ``nct_id`` records.
    - Supports revising an already-audited eligible trial via ``revise_nct``, preserving prior
      ``revision_history`` and recording the actual reviewer name.
    """
    from .fetch_data import validate_gold_queue_against_manifests
    from .linkage import index_valid_adjudications, load_linkage_adjudications
    from .metrics import (
        expected_gold_field_registry_drift,
        find_gold_audit_drift_mismatches,
        find_gold_audit_evidence_mismatches,
        verify_gold_field_evidence,
    )

    queue: list[TrialRecord] = load_jsonl_models(queue_path, TrialRecord)
    validate_gold_queue_against_manifests(queue_path.parent, queue, require_manifests=True)
    effective_linkage_path = linkage_path or (queue_path.parent / "linkage_adjudication_200.jsonl")
    adjudications: list[TrialLinkageRecord] = load_linkage_adjudications(effective_linkage_path)
    valid_adjs, _ = index_valid_adjudications(queue, adjudications)

    eligible_queue: list[tuple[TrialRecord, TrialLinkageRecord]] = [
        (trial, valid_adjs[trial.nct_id])
        for trial in queue
        if trial.nct_id in valid_adjs and valid_adjs[trial.nct_id].eligible_for_gold
    ]
    skipped_count = len(queue) - len(eligible_queue)

    completed_list: list[GoldAuditRecord] = load_jsonl_models(output_path, GoldAuditRecord)
    existing_by_nct: dict[str, GoldAuditRecord] = {}
    duplicate_ncts: set[str] = set()
    for rec in completed_list:
        if rec.nct_id in existing_by_nct:
            duplicate_ncts.add(rec.nct_id)
        existing_by_nct[rec.nct_id] = rec
    if duplicate_ncts:
        raise ValueError(
            f"Duplicate gold audit records found in {output_path}: {', '.join(sorted(duplicate_ncts))}"
        )
    queue_ncts = {t.nct_id for t in queue}
    off_queue_ncts = sorted(nct for nct in existing_by_nct if nct not in queue_ncts)
    if off_queue_ncts:
        raise ValueError(
            f"Off-queue gold audit record(s) found in {output_path}: {', '.join(off_queue_ncts)}"
        )

    def _is_valid_completion(rec: GoldAuditRecord, trial: TrialRecord) -> bool:
        return (
            rec.pmid == trial.pmid
            and rec.abstract_sha256 is not None
            and rec.abstract_sha256 == compute_abstract_sha256(trial.abstract_text)
            and rec.article_title_sha256 is not None
            and rec.article_title_sha256 == compute_title_sha256(trial.article_title)
            and not find_gold_audit_drift_mismatches(rec, trial)
            and not find_gold_audit_evidence_mismatches(rec, trial)
        )

    valid_completed_by_nct: dict[str, GoldAuditRecord] = {
        trial.nct_id: existing_by_nct[trial.nct_id]
        for trial, _ in eligible_queue
        if trial.nct_id in existing_by_nct
        and _is_valid_completion(existing_by_nct[trial.nct_id], trial)
    }

    if revise_nct is not None:
        target_nct = revise_nct.strip().upper()
        targets = [(t, a) for t, a in eligible_queue if t.nct_id == target_nct]
        if not targets:
            raise ValueError(
                f"{target_nct} is not eligible for gold audit (missing, quarantined, or stale linkage)."
            )
    else:
        targets = [(t, a) for t, a in eligible_queue if t.nct_id not in valid_completed_by_nct]

    active_reviewer = (reviewer or "").strip()
    if not active_reviewer and targets:
        active_reviewer = input_fn("Reviewer name (recorded in revision history) -> ").strip()
    if targets and len(active_reviewer) < 2:
        raise ValueError("A reviewer name of at least 2 characters is required.")

    stale_prior_count = sum(
        1
        for trial, _ in eligible_queue
        if trial.nct_id in existing_by_nct and trial.nct_id not in valid_completed_by_nct
    )
    stale_suffix = (
        f"; {stale_prior_count} stale/drift-mismatched awaiting re-audit"
        if stale_prior_count
        else ""
    )
    print(
        f"Gold audit progress: {len(valid_completed_by_nct)}/{len(eligible_queue)} eligible trials "
        f"({len(targets)} selected; {skipped_count} quarantined/ineligible skipped{stale_suffix})."
    )
    if not targets and valid_completed_by_nct and revise_nct is None:
        print(
            "All eligible queued trials already have digest-bound audit records. "
            'To revise or human-verify an existing row, pass: --revise <NCTId> --reviewer "<Your Name>".'
        )
        return sorted(valid_completed_by_nct.values(), key=lambda r: r.nct_id)
    print(
        "First-pass blind prompts (registry labels hidden until saved): "
        "enter value | 'null' or [Enter] = unreported | 'ambiguous' | 'q' = save & quit\n"
    )

    for idx, (trial, adj) in enumerate(targets, start=1):
        prior = existing_by_nct.get(trial.nct_id)
        print("=" * 84)
        print(
            f"[{idx}/{len(targets)}] {trial.nct_id} | PMID {trial.pmid} | "
            f"{trial.journal} ({trial.pub_year}) | {adj.article_class}"
        )
        print(f"Title: {trial.article_title}\n")
        print(trial.abstract_text)
        print("-" * 84)

        audited_fields: dict[str, GoldFieldAudit] = {}
        aborted = False
        for fname in EXTRACTION_FIELDS:
            while True:
                raw = input_fn(f"  {fname} (value / null / ambiguous / q) -> ").strip()
                if raw.lower() == "q":
                    aborted = True
                    break
                if raw == "" or raw.lower() in ("null", "none", "n/a", "-"):
                    audited_fields[fname] = GoldFieldAudit(
                        field_status="unreported",
                        gold_value=None,
                        stated_in_abstract=False,
                        registry_drift=False,
                    )
                    break
                if raw.lower() == "ambiguous":
                    amb_note = input_fn("    Ambiguity note -> ").strip()
                    if not amb_note:
                        print("    Explanatory note is required for ambiguous fields.")
                        continue
                    raw_alts = input_fn(
                        "    Optional acceptable values (comma-separated, Enter to skip) -> "
                    ).strip()
                    acceptable: list[int | bool | str] = []
                    if raw_alts:
                        try:
                            for token in raw_alts.split(","):
                                parsed_alt = _parse_typed(fname, token)
                                if parsed_alt is not None:
                                    acceptable.append(parsed_alt)
                        except ValueError as exc:
                            print(f"    Invalid acceptable value: {exc}")
                            continue
                    audited_fields[fname] = GoldFieldAudit(
                        field_status="ambiguous",
                        gold_value=None,
                        acceptable_values=acceptable,
                        stated_in_abstract=False,
                        registry_drift=False,
                        notes=amb_note,
                    )
                    break
                try:
                    val = _parse_typed(fname, raw)
                except ValueError as exc:
                    print(f"    Invalid input: {exc}")
                    continue
                if val is None:
                    audited_fields[fname] = GoldFieldAudit(
                        field_status="unreported",
                        gold_value=None,
                        stated_in_abstract=False,
                        registry_drift=False,
                    )
                    break
                quote = input_fn("    Exact verbatim quote from title or abstract -> ").strip()
                if not quote:
                    print("    Exact verbatim evidence quote is required for stated fields.")
                    continue
                ev = verify_gold_field_evidence(trial, fname, val, quote)
                if not ev.ok:
                    if ev.status in ("missing_quote", "normalized", "ungrounded"):
                        print(
                            f"    Quote not found verbatim in title or abstract (status={ev.status}); "
                            "copy an exact substring."
                        )
                    else:
                        print(f"    Evidence check failed (status={ev.status}): {ev.detail}")
                    continue
                if ev.needs_human_review:
                    print(f"    Ambiguous numeric evidence ({ev.status}): {ev.detail}")
                    confirm = (
                        input_fn(
                            f"    Confirm human judgment for {fname}={val} with this quote? (y/n) -> "
                        )
                        .strip()
                        .lower()
                    )
                    if confirm not in ("y", "yes"):
                        print(
                            "    Routed back for review; re-enter value, mark 'ambiguous', or supply a tighter quote."
                        )
                        continue
                draft_field = GoldFieldAudit(
                    field_status="stated",
                    gold_value=val,
                    stated_in_abstract=True,
                    registry_drift=False,
                    evidence_quote=quote,
                )
                audited_fields[fname] = draft_field.model_copy(
                    update={
                        "registry_drift": expected_gold_field_registry_drift(
                            fname, draft_field, trial
                        )
                    }
                )
                break
            if aborted:
                break

        if aborted:
            print("Saved progress and exited cleanly.")
            return sorted(valid_completed_by_nct.values(), key=lambda r: r.nct_id)

        note = input_fn("  Optional note (Enter to skip): ").strip() or None
        rev_summary = input_fn("  Revision summary (Enter for default): ").strip() or (
            "Revised eligible pinned trial via human audit CLI."
            if prior is not None
            else "Blind-first human verification via audit CLI."
        )
        now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        history = list(prior.revision_history) if prior is not None else []
        history.append(
            AuditRevision(
                reviewer=active_reviewer,
                timestamp_utc=now_utc,
                codebook_version="codebook-v2",
                summary=rev_summary,
            )
        )
        rec = GoldAuditRecord(
            nct_id=trial.nct_id,
            pmid=trial.pmid,
            abstract_sha256=compute_abstract_sha256(trial.abstract_text),
            article_title_sha256=compute_title_sha256(trial.article_title),
            auditor=active_reviewer,
            audit_kind="human_verified",
            codebook_version="codebook-v2",
            linkage_status=adj.linkage_status,
            article_class=adj.article_class,
            audited_at_utc=now_utc,
            fields=audited_fields,
            overall_notes=note,
            revision_history=history,
        )
        existing_by_nct[trial.nct_id] = rec
        valid_completed_by_nct[trial.nct_id] = rec
        _write_gold_audits(output_path, list(existing_by_nct.values()))
        print(f"Saved {trial.nct_id} (revision #{len(history)} by {active_reviewer}).\n")

    return sorted(valid_completed_by_nct.values(), key=lambda r: r.nct_id)
