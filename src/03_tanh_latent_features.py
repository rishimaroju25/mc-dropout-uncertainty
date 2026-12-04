"""
Keras Deep Neural Network -- tanh variant + latent feature histogram
========================================================================

Changes from the previous (ReLU/GELU comparison) version:
  1. Primary activation switched from ReLU to tanh, applied consistently
     across all hidden layers (dense_1 through dense_4).
  2. New: extracts the LATENT FEATURE layer -- the 2-node bottleneck
     (dense_4, the 4 -> 2 layer immediately before the output) -- and
     plots its activation distribution, both aggregated (both nodes
     pooled) and per-node (each of the 2 nodes separately). This is the
     most compressed internal representation the network builds before
     making its final prediction, which is why it's called "latent" --
     it's not observed directly, only inferred by the network itself.

Same data (5000 obs, 20 dims, nonlinear target), same 60/20/20 split,
same funnel shape (20 -> 16 -> 8 -> 4 -> 2 -> 1), same dropout schedule
(0.10, 0.05, 0.05, 0.05) as the previous version -- only the activation
function and the extraction target have changed.
"""

import numpy as np
import pandas as pd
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
#    (identical to the previous version, so results are directly comparable)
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
# 3. Build the model -- tanh activation, consistent across all hidden layers
# ---------------------------------------------------------------------------
inputs = keras.Input(shape=(n_dimensions,), name="input")

x = layers.Dense(16, activation="tanh", use_bias=True, name="dense_1")(inputs)
x = layers.Dropout(0.10, name="dropout_1")(x)

x = layers.Dense(8, activation="tanh", use_bias=True, name="dense_2")(x)
x = layers.Dropout(0.05, name="dropout_2")(x)

x = layers.Dense(4, activation="tanh", use_bias=True, name="dense_3")(x)
x = layers.Dropout(0.05, name="dropout_3")(x)

# This is the LATENT FEATURE layer: 4 -> 2, the most compressed
# representation in the network, immediately before the output.
x = layers.Dense(2, activation="tanh", use_bias=True, name="dense_4_latent")(x)
x = layers.Dropout(0.05, name="dropout_4")(x)

outputs = layers.Dense(1, activation="linear", use_bias=True, name="output")(x)

model = models.Model(inputs=inputs, outputs=outputs, name="funnel_tanh")
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
model.summary()

# ---------------------------------------------------------------------------
# 4. Train
# ---------------------------------------------------------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=32,
    verbose=0,
)

print(f"\nFinal train loss (MSE):      {history.history['loss'][-1]:.4f}")
print(f"Final validation loss (MSE): {history.history['val_loss'][-1]:.4f}")

test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"Test MSE: {test_loss:.4f}   Test MAE: {test_mae:.4f}")
y_pred = model.predict(X_test, verbose=0)

# ---------------------------------------------------------------------------
# 5. Training curve
# ---------------------------------------------------------------------------
plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="Train loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Tanh Model: Training vs Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("tanh_training_curve.png", dpi=150)
plt.close()
print("\nSaved: tanh_training_curve.png")

# ---------------------------------------------------------------------------
# 6. Scatter plot: true y vs predicted y_hat
# ---------------------------------------------------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.4, s=15, edgecolor="none", color="seagreen")
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, color="red", linestyle="--", linewidth=1.5, label="y = y_hat")
plt.xlabel("Actual y")
plt.ylabel("Predicted y_hat")
plt.title(f"Tanh Model -- Test Set: Actual vs Predicted (MSE = {test_loss:.3f})")
plt.legend()
plt.tight_layout()
plt.savefig("tanh_test_scatter.png", dpi=150)
plt.close()
print("Saved: tanh_test_scatter.png")

# ---------------------------------------------------------------------------
# 7. Extract the LATENT FEATURE layer (dense_4_latent, the 2-node bottleneck)
# ---------------------------------------------------------------------------
latent_model = models.Model(inputs=model.input, outputs=model.get_layer("dense_4_latent").output)
latent_activations = latent_model.predict(X_test, verbose=0)  # shape: (n_test, 2)

print(f"\nLatent layer activations shape: {latent_activations.shape}  (2 nodes, tanh)")

latent_node_names = [f"node_{i+1}" for i in range(latent_activations.shape[1])]
latent_df = pd.DataFrame(latent_activations, columns=latent_node_names)
latent_df.to_csv("latent_node_values.csv", index_label="test_sample_id")
print("Saved: latent_node_values.csv")

latent_summary = pd.DataFrame({
    "mean": latent_df.mean(),
    "std": latent_df.std(),
    "min": latent_df.min(),
    "max": latent_df.max(),
})
latent_summary.index.name = "node"
print("\n--- Latent layer per-node summary ---")
print(latent_summary.round(4).to_string())
latent_summary.to_csv("latent_node_summary.csv")
print("Saved: latent_node_summary.csv")

# --- 7a. Aggregated histogram: both latent nodes pooled together ------------
plt.figure(figsize=(7, 5))
plt.hist(latent_df.values.flatten(), bins=50, color="seagreen", edgecolor="black")
plt.xlabel("Activation value")
plt.ylabel("Count")
plt.title("Latent Feature Layer (4->2, tanh) -- both nodes aggregated")
plt.tight_layout()
plt.savefig("latent_aggregated_histogram.png", dpi=150)
plt.close()
print("Saved: latent_aggregated_histogram.png")

# --- 7b. Per-node histograms: each of the 2 latent nodes separately --------
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for i, node_name in enumerate(latent_node_names):
    axes[i].hist(latent_df[node_name], bins=30, color="seagreen", edgecolor="black")
    axes[i].set_title(f"Latent {node_name}", fontsize=11)
    axes[i].set_xlabel("Activation value")
    axes[i].set_ylabel("Count")
plt.suptitle("Latent Feature Layer: Individual Node Distributions (tanh)")
plt.tight_layout()
plt.savefig("latent_per_node_histograms.png", dpi=150)
plt.close()
print("Saved: latent_per_node_histograms.png")

# ---------------------------------------------------------------------------
# 8. Layer 3 (dense_3, 8->4) and Layer 4 (dense_4_latent, 4->2) -- AGGREGATED
#    only (all nodes pooled per layer, no per-node breakout).
#    Pulled from the DENSE layer's output specifically -- i.e. after the
#    linear transform + tanh activation, but NOT after the Dropout layer
#    that follows it. (At inference time Dropout is a no-op anyway, so
#    this distinction doesn't change the numbers -- but the model tap
#    below points at "dense_3" / "dense_4_latent" explicitly, not
#    "dropout_3" / "dropout_4", per your instruction.)
# ---------------------------------------------------------------------------
layer3_model = models.Model(inputs=model.input, outputs=model.get_layer("dense_3").output)
layer4_model = models.Model(inputs=model.input, outputs=model.get_layer("dense_4_latent").output)

layer3_activations = layer3_model.predict(X_test, verbose=0)  # shape: (n_test, 4)
layer4_activations = layer4_model.predict(X_test, verbose=0)  # shape: (n_test, 2)  (same as latent_activations above)

print(f"\nLayer 3 (dense_3) activations shape: {layer3_activations.shape}  (4 nodes, tanh)")
print(f"Layer 4 (dense_4_latent) activations shape: {layer4_activations.shape}  (2 nodes, tanh)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(layer3_activations.flatten(), bins=50, color="mediumpurple", edgecolor="black")
axes[0].set_title("Layer 3 (dense_3, 8->4, tanh) -- 4 nodes aggregated")
axes[0].set_xlabel("Activation value")
axes[0].set_ylabel("Count")

axes[1].hist(layer4_activations.flatten(), bins=50, color="seagreen", edgecolor="black")
axes[1].set_title("Layer 4 (dense_4_latent, 4->2, tanh) -- 2 nodes aggregated")
axes[1].set_xlabel("Activation value")

plt.suptitle("Aggregated Activation Distributions: Layer 3 vs Layer 4 (dense output only)")
plt.tight_layout()
plt.savefig("layer3_layer4_aggregated_tanh.png", dpi=150)
plt.close()
print("Saved: layer3_layer4_aggregated_tanh.png")

print("\nDone.")
