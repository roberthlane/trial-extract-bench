"""Interactive terminal helper for Robert's 40-trial human gold audit (Phase 2)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from .schema import EXTRACTION_FIELDS, GoldAuditRecord, GoldFieldAudit, TrialRecord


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
        return int(cleaned.replace(",", ""))
    if field_name == "is_randomized":
        if cleaned.lower() in ("true", "t", "yes", "y", "1"):
            return True
        if cleaned.lower() in ("false", "f", "no", "n", "0"):
            return False
        raise ValueError("Enter true, false, or null")
    return cleaned.upper()


def run_gold_audit_session(queue_path: Path, output_path: Path) -> None:
    """Step interactively through un-audited trials in the 40-trial queue, resuming safely."""
    queue: list[TrialRecord] = load_jsonl_models(queue_path, TrialRecord)
    completed: list[GoldAuditRecord] = load_jsonl_models(output_path, GoldAuditRecord)
    done_ids = {rec.nct_id for rec in completed}
    remaining = [t for t in queue if t.nct_id not in done_ids]

    print(
        f"Gold audit progress: {len(done_ids)}/{len(queue)} completed ({len(remaining)} remaining)."
    )
    print(
        "Shortcuts per field: [Enter] = match registry | 'null' = not stated in abstract | value = abstract differs (drift) | 'q' = save & quit\n"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    for idx, trial in enumerate(remaining, start=len(done_ids) + 1):
        print("=" * 84)
        print(
            f"[{idx}/{len(queue)}] {trial.nct_id} | PMID {trial.pmid} | {trial.journal} ({trial.pub_year})"
        )
        print(f"Title: {trial.article_title}\n")
        print(trial.abstract_text)
        print("-" * 84)

        audited_fields: dict[str, GoldFieldAudit] = {}
        aborted = False
        for fname in EXTRACTION_FIELDS:
            reg_val = getattr(trial.registry_labels, fname)
            while True:
                raw = input(f"  {fname} [registry={reg_val!r}] -> ").strip()
                if raw.lower() == "q":
                    aborted = True
                    break
                if raw == "":
                    audited_fields[fname] = GoldFieldAudit(
                        gold_value=reg_val,
                        stated_in_abstract=reg_val is not None,
                        registry_drift=False,
                    )
                    break
                try:
                    val = _parse_typed(fname, raw)
                except ValueError as exc:
                    print(f"    Invalid input: {exc}")
                    continue
                audited_fields[fname] = GoldFieldAudit(
                    gold_value=val,
                    stated_in_abstract=val is not None,
                    registry_drift=(val is not None and val != reg_val),
                )
                break
            if aborted:
                break

        if aborted:
            print("Saved progress and exited cleanly.")
            return

        note = input("  Optional note (Enter to skip): ").strip() or None
        rec = GoldAuditRecord(
            nct_id=trial.nct_id,
            pmid=trial.pmid,
            audited_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            fields=audited_fields,
            overall_notes=note,
        )
        with output_path.open("a", encoding="utf-8") as fh:
            fh.write(rec.model_dump_json() + "\n")
        print(f"Saved {trial.nct_id}.\n")

    print(f"All {len(queue)} gold-audit records complete in {output_path}!")
