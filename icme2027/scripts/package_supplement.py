"""Package the anonymous ICME supplement from existing audited artifacts."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "icme2027"
FILES = {
    PAPER / "supplementary.pdf": "supplementary.pdf",
    PAPER / "supplementary.tex": "supplementary.tex",
    PAPER / "scripts/record_shanshui_demo.py": "scripts/record_shanshui_demo.py",
    PAPER / "supplementary/demo_shanshui.mp4": "video/demo_shanshui.mp4",
    PAPER / "FIGURE_PROVENANCE.md": "data/figure_provenance.md",
    PAPER / "figures/fig4_subtractive_all750.pdf": "figures/subtractive_audit_all750.pdf",
    PAPER / "figures/fig4_subtractive_all750.json": "data/subtractive_audit_all750.json",
    PAPER / "figures/fig_s2_mechanism_visual.pdf": "figures/mechanism_visual.pdf",
    PAPER / "figures/mechanism_task009/provenance.json": "data/mechanism_visual_provenance.json",
    PAPER / "scripts/mechanism/extract.py": "scripts/mechanism_extract.py",
    PAPER / "scripts/mechanism/render.py": "scripts/mechanism_render.py",
    ROOT / "docs/ablation/data/ablation_point_metrics_20261208.csv": "data/ablation_357_points_original_splits.csv",
    ROOT / "docs/ablation/impact_summary_20261208.md": "data/audit_findings.md",
    ROOT / "docs/ablation/metrics.md": "data/full_metric_tables.md",
    ROOT / "docs/ablation/metrics_small_batch_e_seed42.md": "data/e_core_seed42_metrics.md",
    ROOT / "docs/ablation/main_training_flow.md": "methods/training_flow.md",
    ROOT / "docs/ablation/training_contract.md": "methods/training_contract.md",
    ROOT / "docs/presentation/figures/shanshui_comparison_1.png": "figures/shanshui_examples_1.png",
    ROOT / "docs/presentation/figures/shanshui_comparison_2.png": "figures/shanshui_examples_2.png",
    ROOT / "docs/exp/data/shanshui_showcase10_manifest.json": "data/shanshui_examples_manifest.json",
}
for source in sorted((PAPER / "figures/mechanism_task009").glob("*.png")):
    FILES[source] = f"images/mechanism_task009/{source.name}"

with ZipFile(PAPER / "supplementary.zip", "w", ZIP_DEFLATED) as archive:
    for source, destination in FILES.items():
        archive.write(source, destination)
