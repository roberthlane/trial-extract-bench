"""Offline tests for Option B prose-free manifests and SHA-256-verified PubMed hydration."""

from __future__ import annotations

from pathlib import Path

import pytest

from trial_extract_bench.audit_cli import load_jsonl_models
from trial_extract_bench.fetch_data import (
    hydrate_from_manifests,
    parse_pubmed_xml,
    write_manifest_files,
)
from trial_extract_bench.schema import (
    AbstractSection,
    RegistryLabels,
    TrialManifestRecord,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
)

SAMPLE_ABSTRACT = (
    "BACKGROUND: This phase 3, randomized, double-blind, placebo-controlled clinical trial "
    "enrolled 240 adult patients across 2 arms receiving active oral drug or placebo for 24 weeks "
    "to evaluate primary clinical efficacy and safety endpoints. "
    "RESULTS: Primary endpoint improved significantly in the drug group versus placebo."
)
SAMPLE_TITLE = "Phase 3 Randomized Trial of Oral Drug Versus Placebo"

SAMPLE_PUBMED_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>77770001</PMID>
      <Article>
        <Journal>
          <ISOAbbreviation>Clin Trials</ISOAbbreviation>
          <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>{SAMPLE_TITLE}</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">This phase 3, randomized, double-blind, placebo-controlled clinical trial enrolled 240 adult patients across 2 arms receiving active oral drug or placebo for 24 weeks to evaluate primary clinical efficacy and safety endpoints.</AbstractText>
          <AbstractText Label="RESULTS">Primary endpoint improved significantly in the drug group versus placebo.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
""".encode()


def _sample_trial() -> TrialRecord:
    parsed = parse_pubmed_xml(SAMPLE_PUBMED_XML, filter_exclusions=False)["77770001"]
    return TrialRecord(
        nct_id="NCT00007777",
        pmid="77770001",
        pub_year=2025,
        journal="Clin Trials",
        article_title=parsed["article_title"],
        abstract_text=parsed["abstract_text"],
        abstract_sections=parsed["abstract_sections"],
        abstract_sha256=parsed["abstract_sha256"],
        conditions=["Test Condition"],
        registry_labels=RegistryLabels(
            enrollment_n=240,
            enrollment_type="ACTUAL",
            study_phase="PHASE3",
            is_randomized=True,
            allocation_raw="RANDOMIZED",
            masking_level="DOUBLE_BLIND",
            masking_raw="DOUBLE",
            arm_count=2,
            intervention_type="DRUG",
        ),
        fetched_at_utc="2026-12-02T00:00:00Z",
    )


def test_manifest_strips_abstract_prose_and_hydrates_with_sha256_verification(
    tmp_path: Path,
) -> None:
    trial = _sample_trial()
    sm_path, gm_path = write_manifest_files(tmp_path, [trial], [trial])

    # Manifests contain zero publisher abstract prose
    raw_manifest_text = sm_path.read_text(encoding="utf-8") + gm_path.read_text(encoding="utf-8")
    assert "abstract_text" not in raw_manifest_text
    assert "abstract_sections" not in raw_manifest_text
    assert "enrolled 240 adult patients" not in raw_manifest_text

    loaded = load_jsonl_models(sm_path, TrialManifestRecord)
    assert len(loaded) == 1
    assert loaded[0].abstract_sha256 == compute_abstract_sha256(trial.abstract_text)
    assert loaded[0].article_title_sha256 == compute_title_sha256(trial.article_title)

    # Hydrate from mocked PubMed XML
    fetch_calls = 0

    def fake_fetcher(pmids: list[str]) -> dict[str, dict]:
        nonlocal fetch_calls
        fetch_calls += 1
        assert pmids == ["77770001"]
        return parse_pubmed_xml(SAMPLE_PUBMED_XML, filter_exclusions=False)

    h_silver, h_gold = hydrate_from_manifests(tmp_path, fetcher=fake_fetcher)
    assert fetch_calls == 1
    assert len(h_silver) == 1 and len(h_gold) == 1
    assert h_silver[0].abstract_text == trial.abstract_text
    assert h_silver[0].actual_abstract_sha256() == loaded[0].abstract_sha256

    # Second call with force=False reuses verified local files without refetching
    h_silver2, _ = hydrate_from_manifests(tmp_path, fetcher=fake_fetcher, force=False)
    assert fetch_calls == 1
    assert h_silver2[0].abstract_sha256 == trial.abstract_sha256

    # P1 #2 regression (cached path): modified registry enrollment label with matching prose hashes
    # MUST invalidate the cache and trigger re-hydration from the committed manifest!
    silver_path = tmp_path / "silver_trials_200.jsonl"
    tampered_label_rec = h_silver2[0].model_copy(
        update={
            "registry_labels": h_silver2[0].registry_labels.model_copy(
                update={"enrollment_n": 99999}
            )
        }
    )
    silver_path.write_text(tampered_label_rec.model_dump_json() + "\n", encoding="utf-8")
    h_silver3, _ = hydrate_from_manifests(tmp_path, fetcher=fake_fetcher, force=False)
    assert fetch_calls == 2
    assert h_silver3[0].registry_labels.enrollment_n == 240


def test_hydrate_fails_closed_on_missing_pmid_or_digest_mismatch(tmp_path: Path) -> None:
    trial = _sample_trial()
    write_manifest_files(tmp_path, [trial], [trial])

    # Missing PMID fails closed
    with pytest.raises(ValueError, match="PMID missing"):
        hydrate_from_manifests(tmp_path, fetcher=lambda _ids: {}, force=True)

    # Altered abstract text fails closed
    tampered_xml = SAMPLE_PUBMED_XML.replace(b"240 adult patients", b"999 adult patients")
    with pytest.raises(ValueError, match="abstract_sha256 mismatch"):
        hydrate_from_manifests(
            tmp_path,
            fetcher=lambda _ids: parse_pubmed_xml(tampered_xml, filter_exclusions=False),
            force=True,
        )

    # Altered article title fails closed
    renamed_xml = SAMPLE_PUBMED_XML.replace(b"Oral Drug Versus Placebo", b"Changed Title Only")
    with pytest.raises(ValueError, match="article_title_sha256 mismatch"):
        hydrate_from_manifests(
            tmp_path,
            fetcher=lambda _ids: parse_pubmed_xml(renamed_xml, filter_exclusions=False),
            force=True,
        )

    # P1 #2 regression (cold path): gold queue manifest row with stale article_title_sha256 fails closed!
    gold_man_path = tmp_path / "gold_audit_queue_manifest_40.jsonl"
    stale_gold_man = trial.to_manifest().model_copy(update={"article_title_sha256": "0" * 64})
    gold_man_path.write_text(stale_gold_man.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Gold queue manifest"):
        hydrate_from_manifests(
            tmp_path,
            fetcher=lambda _ids: parse_pubmed_xml(SAMPLE_PUBMED_XML, filter_exclusions=False),
            force=True,
        )

    # TrialRecord.to_manifest fails closed if stored digest disagrees with live bytes
    tampered_trial = trial.model_copy(
        update={
            "abstract_text": "Different text " * 25,
            "abstract_sections": [AbstractSection(label=None, text="Different text " * 25)],
        }
    )
    with pytest.raises(ValueError, match="disagrees with live abstract_text bytes"):
        tampered_trial.to_manifest()
