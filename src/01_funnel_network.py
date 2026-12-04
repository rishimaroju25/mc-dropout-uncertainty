"""
Keras Deep Neural Network -- Full Research Pipeline
=====================================================

What this script does, step by step:
  1. Generates a NONLINEAR simulated dataset: 5000 observations, 120 input
     dimensions, with a target y that is a nonlinear function of the inputs
     (not just a weighted sum -- includes squares, an interaction term,
     and a sine wave, so a purely linear model could not fit it well).
  2. Splits into Train (60%) / Validation (20%) / Test (20%).
  3. Builds a Keras funnel network: 120 -> 8 -> 4 -> 2 -> 1
       - Each Dense layer has an explicit bias term (use_bias=True)
       - Each hidden layer has its OWN dropout rate
       - Each hidden layer has its OWN activation function
  4. Trains the model, tracking train/validation loss.
  5. Evaluates on the held-out TEST set and plots true y vs. predicted y_hat.
  6. Extracts the activations of layer 1 and layer 2 on test data, and
     plots histograms to see how the distribution of values changes after
     each activation function is applied.

Everything below is heavily commented since this is a learning exercise.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import keras
from keras import layers, models

# ---------------------------------------------------------------------------
# 0. Reproducibility
# ---------------------------------------------------------------------------
np.random.seed(42)
keras.utils.set_random_seed(42)

# ---------------------------------------------------------------------------
# 1. Generate NONLINEAR simulated data
# ---------------------------------------------------------------------------
n_observations = 5000
n_dimensions = 120

# Raw random inputs: 5000 rows, 120 columns, each feature ~ standard normal
X = np.random.randn(n_observations, n_dimensions).astype(np.float32)

# Build a target y that is a genuinely NONLINEAR function of X.
# We only use a handful of the 120 features to define the "true" signal --
# this mimics realistic data where most dimensions are noise/irrelevant,
# and only a subset actually drives the outcome.
#
#   - A squared term:         X[:, 0] ** 2
#   - An interaction term:    X[:, 1] * X[:, 2]
#   - A sine wave term:       sin(X[:, 3])
#   - A plain linear term:    0.5 * X[:, 4]
#   - Small Gaussian noise added on top
y = (
    1.5 * (X[:, 0] ** 2)
    + 2.0 * (X[:, 1] * X[:, 2])
    + 3.0 * np.sin(X[:, 3])
    + 0.5 * X[:, 4]
    + 0.3 * np.random.randn(n_observations)
).astype(np.float32)

y = y.reshape(-1, 1)  # Keras expects shape (n_samples, 1) for a single output

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"y range: [{y.min():.2f}, {y.max():.2f}], mean = {y.mean():.2f}\n")

# ---------------------------------------------------------------------------
# 2. Train (60%) / Validation (20%) / Test (20%) split
# ---------------------------------------------------------------------------
# First split off the test set (20%), keeping 80% for train+validation.
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Now split the remaining 80% into 60% train / 20% validation.
# 0.25 of the remaining 80% = 20% of the original total.
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42
)

print(f"Train samples:      {X_train.shape[0]} ({X_train.shape[0]/n_observations:.0%})")
print(f"Validation samples: {X_val.shape[0]} ({X_val.shape[0]/n_observations:.0%})")
print(f"Test samples:       {X_test.shape[0]} ({X_test.shape[0]/n_observations:.0%})\n")

# ---------------------------------------------------------------------------
# 3. Build the Keras model
#    120 -> 8 -> 4 -> 2 -> 1
#    Different activation AND different dropout rate at each hidden layer.
#
# We use the FUNCTIONAL API (rather than Sequential) because it gives each
# layer's output an explicit handle we can tap into later -- this is what
# makes extracting layer-1 / layer-2 activations straightforward in step 6.
# ---------------------------------------------------------------------------
inputs = keras.Input(shape=(n_dimensions,), name="input")

# Layer 1: 120 -> 8, ReLU activation, bias on, dropout 0.3 after it
x = layers.Dense(8, activation="relu", use_bias=True, name="dense_1")(inputs)
x = layers.Dropout(0.3, name="dropout_1")(x)

# Layer 2: 8 -> 4, tanh activation, bias on, dropout 0.2 after it
x = layers.Dense(4, activation="tanh", use_bias=True, name="dense_2")(x)
x = layers.Dropout(0.2, name="dropout_2")(x)

# Layer 3: 4 -> 2, ReLU activation, bias on, dropout 0.1 after it
x = layers.Dense(2, activation="relu", use_bias=True, name="dense_3")(x)
x = layers.Dropout(0.1, name="dropout_3")(x)

# Output layer: 2 -> 1, NO activation (linear), for regression
outputs = layers.Dense(1, activation="linear", use_bias=True, name="output")(x)

model = models.Model(inputs=inputs, outputs=outputs, name="funnel_network")

model.summary()

# ---------------------------------------------------------------------------
# 4. Compile and train
# ---------------------------------------------------------------------------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse",
    metrics=["mae"],
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    verbose=0,   # set to 1 if you want per-epoch printouts in the terminal
)

print(f"\nFinal train loss (MSE):      {history.history['loss'][-1]:.4f}")
print(f"Final validation loss (MSE): {history.history['val_loss'][-1]:.4f}")

# Plot training curves (train vs validation loss over epochs)
plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="Train loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
plt.close()
print("Saved: training_curve.png")

# ---------------------------------------------------------------------------
# 5. Evaluate on TEST data, plot y vs y_hat
# ---------------------------------------------------------------------------
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest MSE: {test_loss:.4f}   Test MAE: {test_mae:.4f}")

y_pred = model.predict(X_test, verbose=0)

plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.4, s=15, edgecolor="none")

# Reference diagonal line: perfect predictions would land exactly on this
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, color="red", linestyle="--", linewidth=1.5, label="Perfect prediction (y = y_hat)")

plt.xlabel("Actual y (test set)")
plt.ylabel("Predicted y_hat")
plt.title("Test Set: Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig("test_scatter.png", dpi=150)
plt.close()
print("Saved: test_scatter.png")

# ---------------------------------------------------------------------------
# 6. Extract layer-1 and layer-2 activations, plot histograms
# ---------------------------------------------------------------------------
# A Keras "intermediate model" lets you tap the output of any layer by
# building a new model that shares the same input but stops at that layer.
layer1_model = models.Model(inputs=model.input, outputs=model.get_layer("dense_1").output)
layer2_model = models.Model(inputs=model.input, outputs=model.get_layer("dense_2").output)

# Run test data through, up to each of those layers, to see what each
# layer's nodes actually output once the activation function is applied.
layer1_activations = layer1_model.predict(X_test, verbose=0)  # shape: (n_test, 8)
layer2_activations = layer2_model.predict(X_test, verbose=0)  # shape: (n_test, 4)

print(f"\nLayer 1 activations shape: {layer1_activations.shape}  (8 nodes, ReLU)")
print(f"Layer 2 activations shape: {layer2_activations.shape}  (4 nodes, tanh)")

# Histogram of ALL layer-1 node outputs pooled together (post-ReLU)
plt.figure(figsize=(6, 4))
plt.hist(layer1_activations.flatten(), bins=50, color="steelblue", edgecolor="black")
plt.xlabel("Activation value")
plt.ylabel("Count")
plt.title("Layer 1 Activations (post-ReLU) -- all 8 nodes pooled")
plt.tight_layout()
plt.savefig("layer1_histogram.png", dpi=150)
plt.close()
print("Saved: layer1_histogram.png")

# Histogram of ALL layer-2 node outputs pooled together (post-tanh)
plt.figure(figsize=(6, 4))
plt.hist(layer2_activations.flatten(), bins=50, color="darkorange", edgecolor="black")
plt.xlabel("Activation value")
plt.ylabel("Count")
plt.title("Layer 2 Activations (post-tanh) -- all 4 nodes pooled")
plt.tight_layout()
plt.savefig("layer2_histogram.png", dpi=150)
plt.close()
print("Saved: layer2_histogram.png")

# Bonus: side-by-side comparison makes the ReLU-vs-tanh contrast obvious
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(layer1_activations.flatten(), bins=50, color="steelblue", edgecolor="black")
axes[0].set_title("Layer 1 (ReLU)")
axes[0].set_xlabel("Activation value")
axes[0].set_ylabel("Count")

axes[1].hist(layer2_activations.flatten(), bins=50, color="darkorange", edgecolor="black")
axes[1].set_title("Layer 2 (tanh)")
axes[1].set_xlabel("Activation value")

plt.suptitle("How Activation Distributions Change Layer to Layer")
plt.tight_layout()
plt.savefig("layer_comparison_histogram.png", dpi=150)
plt.close()
print("Saved: layer_comparison_histogram.png")

print("\nDone.")
