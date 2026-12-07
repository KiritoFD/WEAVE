"""Standard result routing and artifact generation for the canonical plot CLI."""
from __future__ import annotations

from pathlib import Path
import sys


def run_standard(namespace: dict) -> None:
    """Keep the large historical plotting module below its source-size limit."""
    if '--phase-a-results' in sys.argv:
        from src.eval.reporting.ablation_pareto import render
        position = sys.argv.index('--phase-a-results')
        render(namespace, Path(sys.argv[position + 1]).resolve())
        return
    if sys.argv[1:2] == ["--r6-1-results"]:
        from src.eval.reporting.r6_training import cli
        cli(namespace["REPO"], namespace["FIG_DIR"], sys.argv[2:])
        return
    if sys.argv[1:] == ["--r6-1-canonical"]:
        from src.eval.reporting.r6_canonical import render
        render(namespace["REPO"], namespace["FIG_DIR"])
        return
    if "--stage1-results" in sys.argv:
        from exp.stage1_recipe.evaluation.final import render
        position = sys.argv.index("--stage1-results")
        if position + 1 >= len(sys.argv):
            raise ValueError("--stage1-results requires a verified pareto_points.json")
        render(Path(sys.argv[position + 1]))
        return
    if "--compare-aggregation" in sys.argv:
        from docs.performance.protocol_comparison.plot import main as compare_aggregation
        compare_aggregation()
        return
    repo, fig_dir = namespace["REPO"], namespace["FIG_DIR"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = namespace["collect_triptych_data"]()
    namespace["save_matplotlib_triptych"](data)
    namespace["save_focused"](data.get("deploy3060", {}), fig_dir / "3060_deploy_acceptance.svg")
    namespace["save_ecore_training_curve"](data)
    document = namespace["augment_html"](namespace["build_interactive_html"](data), data.get("deploy3060", {}))
    (fig_dir / "cleave_pareto_latest.html").write_text(document, encoding="utf-8")
    from docs.performance.plot_v37_extension import append_v37_views
    append_v37_views(repo, fig_dir, namespace["_collect_v36_reports"]()["i2"])
    print(f"Wrote 1x3 Triptych HTML+SVG+PNG ({len(data['ours_pcore'])} P-Core pts, "
          f"{len(data['ours_ecore'])} E-Core pts, {len(data['holdout'])} holdout pts)")
