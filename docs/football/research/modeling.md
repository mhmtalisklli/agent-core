# Statistical modeling, backtesting and calibration

Baseline catalog `football-baselines-v1` uses the standard Python numerical
library. No accelerators, model weights or paid calls are needed.

- Historical frequencies apply a pseudocount of one per outcome.
- Elo computes a logistic home strength, adjusts draw mass by competition draw
  rate and rating disparity, then splits remaining mass across home and away.
- Poisson blends trailing venue attack and opponent defense with the league
  scoring prior. Rates are clipped to [0.12, 4.5]. A 0–12 goal grid is renormalized.
- Dixon–Coles applies the four low-score corrections to that grid. Rho is
  selected from a bounded grid using training likelihood. Positivity is checked.
- Logistic regression uses softmax and L2-regularized deterministic batch
  gradient descent. Only the training window contributes fitted coefficients.
- Equal and inverse-validation-log-loss ensembles are evaluated on the same
  held-out rows. No model is promoted automatically.

Sorted dates form chronological 60/20/20 windows by distinct eligible day.
Scores require two prior venue observations per team. A competition with fewer
than 20/8/8 train/validation/test rows abstains from the entire comparative
experiment. The features advance along the archive while all learned
parameters stay fixed at the relevant boundary. Per-model temperatures are
selected by validation log loss and applied only then to the final window.
Report both counts and conditional scores. These experiments fit separate
competition models and any pooled summary aggregates metrics, not coefficients.

Accuracy is the argmax hit rate. Balanced accuracy is the mean class recall
when all classes occur. Brier is the sum of squared errors across the three
classes averaged over matches. Log loss uses the natural logarithm of realized
class probability. Calibration uses five equal confidence bins and a
count-weighted absolute calibration gap. Wilson intervals are descriptive
because football observations are temporally dependent. Seasonal accuracy and
true-row / predicted-column confusion matrices are available in the report.

Dixon–Coles dependency follows the low-score adjustment in
[Dixon and Coles 1997](https://doi.org/10.1111/1467-9876.00065). The current
implementation uses rolling-rate features and is a baseline approximation.
