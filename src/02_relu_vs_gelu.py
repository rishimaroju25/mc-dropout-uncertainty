"""
Keras Deep Neural Network -- v2, per new spec
================================================

Changes from the previous version:
  1. Input: 20 covariates / 20 dimensions (was 120).
  2. Funnel: 20 -> 16 -> 8 -> 4 -> 2 -> 1 (one more layer than before).
  3. Dropout rates scaled DOWN to match the smaller/denser layers:
     0.10, 0.05, 0.05, 0.05 (one per hidden layer) -- previously 0.3/0.2/0.1.
     Small dropout is appropriate here because these layers already have
     very few nodes; a large fraction of a tiny layer being dropped can
     destabilize training, so the rates are kept modest per your request.
  4. Activation: ReLU kept CONSISTENT across all hidden layers.
     A second, parallel model using GELU is trained alongside it, purely
     as a diagnostic -- if the ReLU model's y vs y_hat scatter shows a
     clearly non-straight (curved/bent) relationship, that is evidence
     of unmodeled nonlinearity, and the GELU comparison shows whether a
     smoother activation fits that curvature better. GELU was substituted
     for "jell", which is not a standard activation function name.
  5. Scatter plot: true y vs predicted y_hat on the test set (both models).
  6. Histograms: layer 2 (16 -> 8) and layer 3 (8 -> 4) activation
     distributions, since the architecture now has 4 hidden dense layers
     and these are the literal 2nd and 3rd ones.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import keras
from keras import layers, models

# ---------------------------------------------------------------------------
# 0. Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)

# ---------------------------------------------------------------------------
# 1. Generate NONLINEAR simulated data: 20 covariates / 20 dimensions
# ---------------------------------------------------------------------------
n_observations = 5000
n_dimensions = 20  # <-- changed from 120

X = np.random.randn(n_observations, n_dimensions).astype(np.float32)

# Nonlinear target: squared term + interaction term + sine term + linear term
# (same structure as before, just indexing into the smaller 20-dim input)
y = (
    1.5 * (X[:, 0] ** 2)
    + 2.0 * (X[:, 1] * X[:, 2])
    + 3.0 * np.sin(X[:, 3])
    + 0.5 * X[:, 4]
    + 0.3 * np.random.randn(n_observations)
).astype(np.float32)
y = y.reshape(-1, 1)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"y range: [{y.min():.2f}, {y.max():.2f}], mean = {y.mean():.2f}\n")

# ---------------------------------------------------------------------------
# 2. Train (60%) / Validation (20%) / Test (20%) split
# ---------------------------------------------------------------------------
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=SEED)

print(f"Train:      {X_train.shape[0]} ({X_train.shape[0]/n_observations:.0%})")
print(f"Validation: {X_val.shape[0]} ({X_val.shape[0]/n_observations:.0%})")
print(f"Test:       {X_test.shape[0]} ({X_test.shape[0]/n_observations:.0%})\n")


# ---------------------------------------------------------------------------
# 3. Model builder -- lets us build the same architecture with a different
#    activation function, so we can compare ReLU vs GELU on the same data.
# ---------------------------------------------------------------------------
def build_model(activation="relu", name="funnel_network"):
    inputs = keras.Input(shape=(n_dimensions,), name="input")

    # Layer 1: 20 -> 16, dropout 0.10
    x = layers.Dense(16, activation=activation, use_bias=True, name="dense_1")(inputs)
    x = layers.Dropout(0.10, name="dropout_1")(x)

    # Layer 2: 16 -> 8, dropout 0.05
    x = layers.Dense(8, activation=activation, use_bias=True, name="dense_2")(x)
    x = layers.Dropout(0.05, name="dropout_2")(x)

    # Layer 3: 8 -> 4, dropout 0.05
    x = layers.Dense(4, activation=activation, use_bias=True, name="dense_3")(x)
    x = layers.Dropout(0.05, name="dropout_3")(x)

    # Layer 4: 4 -> 2, dropout 0.05
    x = layers.Dense(2, activation=activation, use_bias=True, name="dense_4")(x)
    x = layers.Dropout(0.05, name="dropout_4")(x)

    # Output: 2 -> 1, linear (regression)
    outputs = layers.Dense(1, activation="linear", use_bias=True, name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=name)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


# ---------------------------------------------------------------------------
# 4. Train the primary (ReLU) model
# ---------------------------------------------------------------------------
relu_model = build_model(activation="relu", name="funnel_relu")
relu_model.summary()

history_relu = relu_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=32,
    verbose=0,
)

print(f"\n[ReLU] Final train loss (MSE):      {history_relu.history['loss'][-1]:.4f}")
print(f"[ReLU] Final validation loss (MSE): {history_relu.history['val_loss'][-1]:.4f}")

test_loss_relu, test_mae_relu = relu_model.evaluate(X_test, y_test, verbose=0)
print(f"[ReLU] Test MSE: {test_loss_relu:.4f}   Test MAE: {test_mae_relu:.4f}")
y_pred_relu = relu_model.predict(X_test, verbose=0)

# ---------------------------------------------------------------------------
# 5. Train the comparison (GELU) model -- same architecture, same data,
#    same seed -- to check whether a smoother activation captures the
#    nonlinearity in y better than ReLU does.
# ---------------------------------------------------------------------------
keras.utils.set_random_seed(SEED)  # reset so both models start from equivalent init
gelu_model = build_model(activation="gelu", name="funnel_gelu")

history_gelu = gelu_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=32,
    verbose=0,
)

print(f"\n[GELU] Final train loss (MSE):      {history_gelu.history['loss'][-1]:.4f}")
print(f"[GELU] Final validation loss (MSE): {history_gelu.history['val_loss'][-1]:.4f}")

test_loss_gelu, test_mae_gelu = gelu_model.evaluate(X_test, y_test, verbose=0)
print(f"[GELU] Test MSE: {test_loss_gelu:.4f}   Test MAE: {test_mae_gelu:.4f}")
y_pred_gelu = gelu_model.predict(X_test, verbose=0)

# ---------------------------------------------------------------------------
# 6. Training curves, both models
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history_relu.history["loss"], label="Train")
axes[0].plot(history_relu.history["val_loss"], label="Validation")
axes[0].set_title("ReLU: Train vs Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE Loss")
axes[0].legend()

axes[1].plot(history_gelu.history["loss"], label="Train")
axes[1].plot(history_gelu.history["val_loss"], label="Validation")
axes[1].set_title("GELU: Train vs Validation Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MSE Loss")
axes[1].legend()

plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
plt.close()
print("\nSaved: training_curve.png")

# ---------------------------------------------------------------------------
# 7. Scatter plot: true y vs predicted y_hat, both models side by side
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))

lims = [
    min(y_test.min(), y_pred_relu.min(), y_pred_gelu.min()),
    max(y_test.max(), y_pred_relu.max(), y_pred_gelu.max()),
]

axes[0].scatter(y_test, y_pred_relu, alpha=0.4, s=15, edgecolor="none", color="steelblue")
axes[0].plot(lims, lims, color="red", linestyle="--", linewidth=1.5, label="y = y_hat")
axes[0].set_xlabel("Actual y")
axes[0].set_ylabel("Predicted y_hat")
axes[0].set_title(f"ReLU (Test MSE = {test_loss_relu:.3f})")
axes[0].legend()

axes[1].scatter(y_test, y_pred_gelu, alpha=0.4, s=15, edgecolor="none", color="darkorange")
axes[1].plot(lims, lims, color="red", linestyle="--", linewidth=1.5, label="y = y_hat")
axes[1].set_xlabel("Actual y")
axes[1].set_ylabel("Predicted y_hat")
axes[1].set_title(f"GELU (Test MSE = {test_loss_gelu:.3f})")
axes[1].legend()

plt.suptitle("Test Set: Actual vs Predicted, ReLU vs GELU")
plt.tight_layout()
plt.savefig("test_scatter.png", dpi=150)
plt.close()
print("Saved: test_scatter.png")

# ---------------------------------------------------------------------------
# 8. Extract layer 2 (16->8) and layer 3 (8->4) activations, plot histograms
#    (using the ReLU model, since it's the primary/consistent-activation model)
# ---------------------------------------------------------------------------
layer2_model = models.Model(inputs=relu_model.input, outputs=relu_model.get_layer("dense_2").output)
layer3_model = models.Model(inputs=relu_model.input, outputs=relu_model.get_layer("dense_3").output)

layer2_activations = layer2_model.predict(X_test, verbose=0)  # shape: (n_test, 8)
layer3_activations = layer3_model.predict(X_test, verbose=0)  # shape: (n_test, 4)

print(f"\nLayer 2 activations shape: {layer2_activations.shape}  (8 nodes, ReLU)")
print(f"Layer 3 activations shape: {layer3_activations.shape}  (4 nodes, ReLU)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(layer2_activations.flatten(), bins=50, color="steelblue", edgecolor="black")
axes[0].set_title("Layer 2 Activations (16->8, ReLU)")
axes[0].set_xlabel("Activation value")
axes[0].set_ylabel("Count")

axes[1].hist(layer3_activations.flatten(), bins=50, color="darkorange", edgecolor="black")
axes[1].set_title("Layer 3 Activations (8->4, ReLU)")
axes[1].set_xlabel("Activation value")

plt.suptitle("Activation Distributions: Layer 2 vs Layer 3")
plt.tight_layout()
plt.savefig("layer2_layer3_histogram.png", dpi=150)
plt.close()
print("Saved: layer2_layer3_histogram.png")

print("\nDone.")
