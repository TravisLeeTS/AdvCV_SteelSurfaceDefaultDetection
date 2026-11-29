# Paper and experimental exhibits

The [10-page submission PDF](MLR512-IEEE-manuscript-10pp.pdf) contains the complete study. The [matching Overleaf source ZIP](MLR512-IEEE-manuscript-10pp-overleaf.zip) builds with pdfLaTeX and BibTeX using `main.tex` as the main document.

To rebuild [Figure 4](generated/training-a-e-and-validation.pdf), run `python scripts/figure4_training.py` from the repository root. The left panel uses the [A and E epoch logs](../artifacts/runs). The right panel comes from the [original 15-run training and validation figure](../artifacts/study/report/figures/training_curves.pdf).

## Experimental exhibits

The study report renderer uses this template for the measured exhibits. The compiled faculty copy is [the eight-page evidence PDF](../artifacts/study/report/MLR512-experimental-materials.pdf). The checkpoint and table validation commands are in the [repository README](../README.md).

The table inputs and graphics are in [generated](generated/). The IEEEtran distribution retains its original notices. [IEEEtran on CTAN](https://ctan.org/pkg/ieeetran)

The later CPU comparison includes the four stock families, the matched-head measurements and the independently fitted class thresholds. The validation and test measurements behind those exhibits are in the CPU study. [Architecture diagram](generated/architecture.pdf) · [Measured policy tables and replay commands](../cpu_study/README.md)
