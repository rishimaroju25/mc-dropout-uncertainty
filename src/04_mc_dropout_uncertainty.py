"""
MC Dropout predictive distribution -- GELU model
==================================================

Same data, split, architecture and dropout schedule as the earlier
v2/tanh scripts (20 inputs, 20->16->8->4->2->1, dropout 0.10/0.05/0.05/0.05),
but with GELU activation, and with MC dropout used at prediction time.

MC dropout recipe (Gal & Ghahramani, 2016):
  1. Train the network normally, dropout on during training.
  2. At prediction time, KEEP dropout on (training=True) and run the same
     input through the network T times. Each pass uses a different random
     dropout mask, so each pass is a slightly different "thinned" network.
  3. The T outputs for one input are samples from an approximate
     predictive distribution for that input.
       predictive mean     = average of the T outputs
       predictive variance = sample variance of the T outputs  (+ noise term)

Two intervals are reported:
  A) Raw interval: predictive mean +/- 1.96 x (std across the T passes).
     This is what MC dropout gives directly, with no tuning.
  B) Calibrated interval: predictive mean +/- s x (std across the T passes),
     where the multiplier s is fitted on the VALIDATION set so that 95% of
     validation points are covered. Test labels are never used to fit s.
Empirical coverage on the TEST set is printed for both, because the raw
dropout spread has no guarantee of being correctly scaled.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import keras
from keras import layers, models

# ---------------------------------------------------------------------------
# 0. Reproducibility + settings
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)

T = 500            # number of Monte Carlo (stochastic) forward passes
LEVEL = 0.95       # interval level
Z = 1.96           # normal quantile for 95%

# ---------------------------------------------------------------------------
# 1. Data (identical generation to the earlier scripts)
# ---------------------------------------------------------------------------
n_observations = 5000
n_dimensions = 20

X = np.random.randn(n_observations, n_dimensions).astype(np.float32)
y = (
    1.5 * (X[:, 0] ** 2)
    + 2.0 * (X[:, 1] * X[:, 2])
    + 3.0 * np.sin(X[:, 3])
    + 0.5 * X[:, 4]
    + 0.3 * np.random.randn(n_observations)
).astype(np.float32).reshape(-1, 1)

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=SEED)
print(f"Train {len(X_train)} / Validation {len(X_val)} / Test {len(X_test)}")

# ---------------------------------------------------------------------------
# 2. GELU model
# ---------------------------------------------------------------------------
inputs = keras.Input(shape=(n_dimensions,), name="input")
x = layers.Dense(16, activation="gelu", name="dense_1")(inputs)
x = layers.Dropout(0.10, name="dropout_1")(x)
x = layers.Dense(8, activation="gelu", name="dense_2")(x)
x = layers.Dropout(0.05, name="dropout_2")(x)
x = layers.Dense(4, activation="gelu", name="dense_3")(x)
x = layers.Dropout(0.05, name="dropout_3")(x)
x = layers.Dense(2, activation="gelu", name="dense_4")(x)
x = layers.Dropout(0.05, name="dropout_4")(x)
outputs = layers.Dense(1, activation="linear", name="output")(x)

model = models.Model(inputs, outputs, name="funnel_gelu_mc")
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=150, batch_size=32, verbose=0,
)

# Standard (deterministic) prediction: dropout OFF. Used as a baseline.
det_test_mse = float(np.mean((model.predict(X_test, verbose=0) - y_test) ** 2))
print(f"Deterministic (dropout off) Test MSE: {det_test_mse:.4f}")


# ---------------------------------------------------------------------------
# 3. Monte Carlo sampling: T stochastic forward passes, dropout ON
# ---------------------------------------------------------------------------
def mc_predict(inputs_array, n_passes):
    """Return array of shape (n_passes, n_samples) of stochastic predictions."""
    draws = [model(inputs_array, training=True).numpy().ravel() for _ in range(n_passes)]
    return np.stack(draws, axis=0)


mc_val = mc_predict(X_val, T)      # (T, 1000)
mc_test = mc_predict(X_test, T)    # (T, 1000)

# Predictive mean and dropout-only spread for the test set
pred_mean = mc_test.mean(axis=0)
pred_std_dropout = mc_test.std(axis=0, ddof=1)

mc_test_mse = float(np.mean((pred_mean - y_test.ravel()) ** 2))
print(f"MC-mean (T={T}) Test MSE:              {mc_test_mse:.4f}")

# ---------------------------------------------------------------------------
# 4. Calibration factor, fitted on VALIDATION data only.
#    The raw dropout spread can be too wide or too narrow depending on the
#    dropout rates and layer widths. We find the multiplier s such that
#    mean +/- s * dropout_std covers 95% of the VALIDATION points, then
#    apply that same s to the TEST set (test labels are never used to fit it).
# ---------------------------------------------------------------------------
val_mean = mc_val.mean(axis=0)
val_std = mc_val.std(axis=0, ddof=1)
val_resid_var = float(np.mean((val_mean - y_val.ravel()) ** 2))
val_dropout_var = float(np.mean(mc_val.var(axis=0, ddof=1)))
print(f"\nValidation residual variance:   {val_resid_var:.4f}")
print(f"Validation mean dropout var:    {val_dropout_var:.4f}")

scaled_abs_err_val = np.abs(val_mean - y_val.ravel()) / np.maximum(val_std, 1e-8)
s_cal = float(np.quantile(scaled_abs_err_val, LEVEL))
print(f"Calibrated multiplier s (validation, {LEVEL:.0%}): {s_cal:.3f}   (vs. nominal z = {Z})")

pred_std_total = pred_std_dropout  # kept for CSV column compatibility

# ---------------------------------------------------------------------------
# 5. Intervals + empirical coverage on the TEST set
#    A) raw:        mean +/- 1.96 * dropout_std      (what the method gives directly)
#    B) calibrated: mean +/- s_cal * dropout_std     (s_cal fitted on validation)
# ---------------------------------------------------------------------------
y_true = y_test.ravel()

lo_A, hi_A = pred_mean - Z * pred_std_dropout, pred_mean + Z * pred_std_dropout
lo_B, hi_B = pred_mean - s_cal * pred_std_dropout, pred_mean + s_cal * pred_std_dropout

cov_A = float(np.mean((y_true >= lo_A) & (y_true <= hi_A)))
cov_B = float(np.mean((y_true >= lo_B) & (y_true <= hi_B)))

print(f"\nNominal coverage:                              {LEVEL:.0%}")
print(f"A) Raw dropout interval,   actual test coverage: {cov_A:.1%}   mean width {np.mean(hi_A - lo_A):.3f}")
print(f"B) Calibrated interval,    actual test coverage: {cov_B:.1%}   mean width {np.mean(hi_B - lo_B):.3f}")

# Does the uncertainty actually track the error? (rank correlation of
# per-point dropout std with per-point absolute error on the test set)
from scipy.stats import spearmanr
rho, _ = spearmanr(pred_std_dropout, np.abs(pred_mean - y_true))
print(f"Spearman corr(dropout std, |error|) on test: {rho:.3f}")

out = pd.DataFrame({
    "y_actual": y_true, "pred_mean": pred_mean,
    "std_dropout": pred_std_dropout,
    "lo_raw": lo_A, "hi_raw": hi_A, "lo_calibrated": lo_B, "hi_calibrated": hi_B,
})
out.to_csv("mc_dropout_predictions.csv", index_label="test_sample_id")
print("Saved: mc_dropout_predictions.csv")

# ---------------------------------------------------------------------------
# 6. FIGURE 1: predicted y with intervals
#    (a) 100 test points sorted by actual y: prediction, both intervals, truth
#    (b) actual vs predicted mean, error bars = interval B, 100 random points
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
subset = rng.choice(len(y_true), size=100, replace=False)
order = subset[np.argsort(y_true[subset])]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

ax = axes[0]
idx = np.arange(len(order))
ax.fill_between(idx, lo_A[order], hi_A[order], color="seagreen", alpha=0.18,
                label=f"Raw 95% interval, 1.96 x std (covers {cov_A:.0%})")
ax.fill_between(idx, lo_B[order], hi_B[order], color="seagreen", alpha=0.55,
                label=f"Calibrated 95% interval (covers {cov_B:.0%})")
ax.plot(idx, pred_mean[order], color="darkgreen", linewidth=1.5, label="Predicted mean (MC)")
ax.scatter(idx, y_true[order], color="black", s=14, zorder=3, label="Actual y")
ax.set_xlabel("Test observations (100 random, sorted by actual y)")
ax.set_ylabel("y")
ax.set_title("Predicted y with 95% Intervals (GELU, MC dropout)")
ax.legend(fontsize=8, loc="upper left")

ax = axes[1]
err_low = pred_mean[subset] - lo_B[subset]
err_high = hi_B[subset] - pred_mean[subset]
ax.errorbar(y_true[subset], pred_mean[subset], yerr=[err_low, err_high],
            fmt="o", markersize=3, color="seagreen", ecolor="lightgreen",
            elinewidth=1, capsize=0, label="Predicted mean, calibrated 95% interval")
lims = [min(y_true.min(), pred_mean.min()), max(y_true.max(), pred_mean.max())]
ax.plot(lims, lims, color="red", linestyle="--", linewidth=1.3, label="y = y_hat")
ax.set_xlabel("Actual y")
ax.set_ylabel("Predicted y_hat")
ax.set_title("Actual vs Predicted with Intervals")
ax.legend(fontsize=8, loc="upper left")

plt.tight_layout()
plt.savefig("mc_dropout_intervals.png", dpi=150)
plt.close()
print("Saved: mc_dropout_intervals.png")

# ---------------------------------------------------------------------------
# 7. FIGURE 2: the predictive distribution itself for 3 individual test points
#    (histogram of the T stochastic outputs for ONE input each)
# ---------------------------------------------------------------------------
# pick low / middle / high actual-y examples from the subset for illustration
picks = [order[5], order[len(order) // 2], order[-6]]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, i in zip(axes, picks):
    ax.hist(mc_test[:, i], bins=30, color="seagreen", edgecolor="black", alpha=0.8)
    ax.axvline(pred_mean[i], color="darkgreen", linewidth=2, label="MC mean")
    ax.axvline(y_true[i], color="black", linestyle="--", linewidth=2, label="Actual y")
    ax.axvspan(lo_B[i], hi_B[i], color="gold", alpha=0.25, label="Calibrated 95% interval")
    ax.set_title(f"Test obs #{i}  (std = {pred_std_dropout[i]:.3f})", fontsize=10)
    ax.set_xlabel(f"Predicted y over {T} MC passes")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7)
plt.suptitle("Predictive Distribution for Individual Test Points (T = %d dropout-on passes)" % T)
plt.tight_layout()
plt.savefig("mc_dropout_predictive_distributions.png", dpi=150)
plt.close()
print("Saved: mc_dropout_predictive_distributions.png")

print("\nDone.")
