from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "docs/CLEAVE_PAPER_REVIEW_R3/00_REVIEW_DECISIONS.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/02_PAPER_REWRITE.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/03_3060_S1_12H.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/04_3060_S2_10H.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/05_3060_S3_4H.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/07_RESERVE_AND_CONTRACT.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/REVIEW_S2.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/REVIEW_S3.md",
    "docs/CLEAVE_PAPER_REVIEW_R3/evidence/paper_results_r3.json",
    "docs/CLEAVE_PAPER_REVIEW_R3/evidence/a2_matched_content_drawwise_existing.json",
    "docs/CLEAVE_PAPER_REVIEW_R3/evidence/a3_same150_all_local_formal_arms.json",
    "docs/CLEAVE_PAPER_REVIEW_R3/evidence/b3_summary_reconciliation.json",
    "docs/performance/data/r3_evidence_points.json",
    "docs/performance/figures/cleave_pareto_latest.svg",
    "docs/performance/figures/cleave_pareto_triptych.svg",
    "exp/paper_evidence/finalize_r3.py",
    "exp/paper_evidence/audit_s1_existing.py",
]
out = ROOT / "tmp" / "r3_3060_sync.zip"
out.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=6) as archive:
    for rel in FILES:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        archive.write(path, rel)
print(out, out.stat().st_size, len(FILES))
