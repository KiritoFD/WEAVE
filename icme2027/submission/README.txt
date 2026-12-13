HELIOS | Supplementary material for ICME 2027

Start with supplementary.pdf. The eight pages cover evaluation, implementation,
operating points, controls, visual examples, blinded scoring, generalization
and timing. demo.mp4 shows the separately retrained landscape system.

Data guide
  data/evaluation_results.csv     Main curves, external methods and holdout
  data/paired_sources.csv         Anonymous source means for paired resampling
  data/mechanistic_ablations.csv  Controlled comparisons for Table 3
  data/perceptual_evaluation.csv  Blinded VLM scores and paired intervals
  data/efficiency.csv             Reference measurements on RTX 3060
  methods/final_configuration.json  Model identities and inference settings

Use Python 3.10 or later with NumPy and Matplotlib 3.6+.
Extract the entire archive, then run from the extracted directory:
  python scripts/reproduce_results.py

The script uses frozen measurements to reconstruct reported comparisons
and write operating_curves.pdf to the working directory. It does not train models or generate images.
Reference timings and mechanistic controls use the configurations in S4
and S7. The final redraw model uses the two-branch graph at every strength.

