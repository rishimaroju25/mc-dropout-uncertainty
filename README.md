# Deep Learning Groundwork: Activations and MC Dropout

Rishi Maroju · Research Assistant, Explainable AI, UNC Charlotte (Fall 2026)

My research uses scalar-on-function regression to classify whether a brain shows Alzheimer's disease from brain activity patterns, with a focus on models whose predictions can be explained. This repository holds separate groundwork I built while learning the deep learning methods around that work: small Keras networks trained on a **simulated** dataset, used to understand how activation functions shape a network's internal representation and how MC dropout turns a regular network into one that reports uncertainty.

No brain data is used or included here. Every script generates its own data, so anyone can rerun it.

## Main results

| Experiment | Result |
|---|---|
| ReLU vs. GELU, same architecture and seed (`02`) | Test MSE fell from **1.40 (ReLU) to 0.51 (GELU)**, about **64% lower**. In the ReLU network, most layer-2 outputs sat at exactly zero (the "dead neuron" pattern in the activation histograms), which GELU's smooth curve avoids. |
| MC dropout, 500 stochastic passes (`04`) | Averaging the passes lowered test MSE from 0.51 to **0.39**. |
| Raw MC dropout 95% interval (`04`) | Covered 99.7% of test points: too wide, so the raw dropout spread is not calibrated. |
| Calibrated 95% interval (`04`) | After fitting one scale factor on the **validation** set only, test coverage was **94.1%**, close to the 95% target, and intervals were about 43% narrower. |
| Does uncertainty track error? (`04`) | Spearman correlation between a point's dropout spread and its absolute error: **0.42**. |

Numbers are from the run saved in `outputs/` (Python 3, Keras 3.16, TensorFlow 2.22, CPU). Neural network training is not bit-for-bit identical across machines and library versions, so a rerun on another computer can differ in the second decimal place.

![MC dropout intervals](outputs/04_mc_dropout_uncertainty/mc_dropout_intervals.png)

## The simulated data

5,000 observations of 20 standard-normal inputs (120 in the first script). The target is deliberately nonlinear, so a linear model cannot fit it:

```
y = 1.5·x1² + 2·x2·x3 + 3·sin(x4) + 0.5·x5 + noise(sd 0.3)
```

Split 60% train, 20% validation, 20% test. The validation set is used for tuning and calibration, and the test set only for the final scores.

## Scripts

Run in order. Each one is heavily commented, since these were learning exercises.

| Script | What it does |
|---|---|
| `src/01_funnel_network.py` | First pipeline: a 120 → 8 → 4 → 2 → 1 funnel with a different dropout rate and activation per layer. Plots training curves, actual vs. predicted, and layer activation histograms. |
| `src/02_relu_vs_gelu.py` | 20 → 16 → 8 → 4 → 2 → 1 funnel. Trains the same network with ReLU and with GELU from the same starting weights and compares them. |
| `src/03_tanh_latent_features.py` | Same network with tanh. Pulls out the 2-node "latent" bottleneck layer and plots how its values are distributed. |
| `src/04_mc_dropout_uncertainty.py` | The GELU network with MC dropout (Gal & Ghahramani, 2016): dropout stays on at prediction time, each input is run 500 times, and the spread of the 500 outputs becomes a prediction interval. Checks the interval's real coverage on the test set. |

## Run it

```bash
python -m pip install -r requirements.txt
mkdir -p outputs/04_mc_dropout_uncertainty
cd outputs/04_mc_dropout_uncertainty
python ../../src/04_mc_dropout_uncertainty.py
```

Each script writes its figures and CSV files to the folder it is run from. `outputs/<script name>/run_log.txt` has the printed output of the saved run.

## What I took from this

- **Activation choice matters even on a small network.** With only 2 to 16 nodes per layer, ReLU outputs stuck at zero remove a large share of the network's capacity. GELU never outputs a hard zero for negative inputs and fit the curved parts of the target far better.
- **MC dropout gives uncertainty almost for free,** but the raw intervals need calibrating before they mean what they say. Fitting the scale on validation data and checking on test data kept the check honest.
- **How this connects to the research:** the research itself uses scalar-on-function regression on real brain-activity data. These experiments were for learning the deep learning and uncertainty methods discussed alongside it.

## References

- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. *Proceedings of the 33rd International Conference on Machine Learning (ICML)*.
- Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). *arXiv:1606.08415*.
- Damianou, A., & Lawrence, N. (2013). Deep Gaussian processes. *Proceedings of the 16th International Conference on Artificial Intelligence and Statistics (AISTATS)*.
- Sauer, A., Cooper, A., & Gramacy, R. B. (2023). Vecchia-approximated deep Gaussian processes for computer experiments. *Journal of Computational and Graphical Statistics*.
