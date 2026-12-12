# Reproducibility Notes

- All WikiArt evaluations use the frozen 750-task protocol (`data/evaluation_protocol.json`).
- Asset integrity hashes are recorded in `data/bootstrap_statistics.json`.
- Run `python scripts/reproduce_figures.py` inside this folder to regenerate the All750 frontier plot from `data/frontier_all750.csv`.
