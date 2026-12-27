# STINK 3014 - Neural Networks
# Chap 06 - Deep Learning (Experiment 6: Baseline Code Style + Chap 06 Slide Hyperparameters)

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, MaxPooling2D,
    Dropout, Flatten, Dense,
    RandomFlip, RandomRotation, RandomZoom
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Data source
EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
data = pd.read_csv(PROJECT_ROOT / "Pack01a_BaselineCode" / "fer2013.csv")

images = []
labels = []

# Select a record by index (sample preview saved to file)
record_index = 10
row = data.iloc[record_index]
emotion_label = int(row['emotion'])
pixels = np.array(row['pixels'].split(), dtype=np.uint8)
img = pixels.reshape(48, 48)

plt.imshow(img, cmap='inferno')
plt.title(f'FER2013 Record {record_index} - Emotion {emotion_label}')
plt.axis('off')
plt.savefig(EXP_DIR / "sample_fer2013_record10.png", dpi=150, bbox_inches="tight")
plt.close()

# FER2013 mapping: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
stress_classes = [0, 2, 4]  # Angry, Fear, Sad -> Stress (1)
calm_classes   = [3, 5, 6]  # Happy, Surprise, Neutral -> Calm (0)

for index, row in data.iterrows():
    emotion = int(row['emotion'])
    pixels = np.array(row['pixels'].split(), dtype=np.uint8)
    img = pixels.reshape(48, 48)

    if emotion in stress_classes:
        label = 1  # Stress
    elif emotion in calm_classes:
        label = 0  # Calm
    else:
        continue   # Exclude class 1 (Disgust)
    images.append(img)
    labels.append(label)

X = np.array(images, dtype=np.float32).reshape(-1, 48, 48, 1) / 255.0
y = to_categorical(labels, num_classes=2)

# Split dataset (80/20 train/test split, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=labels
)

# Build CNN (Same Sequential style as baseline, using Chap 06 Slide hyperparameters)
# - Slide 37: Filters = 16, 32, 64, 128 | Kernel = (3, 3) | Stride = (1, 1) | Padding = 'same'
# - Slide 65: MaxPooling2D((2, 2))
# - Slide 74-80 & 83-97: Dropout(0.25) -> Flatten() -> Dense(128, 'relu') -> Dropout(0.5) -> Softmax
model = Sequential([
    Input(shape=(48, 48, 1)),

    # Light data augmentation (active only during training to reduce overfitting)
    RandomFlip("horizontal"),
    RandomRotation(0.04),
    RandomZoom(0.1),

    # Block 1: 16 filters (48x48 -> 24x24)
    Conv2D(16, (3, 3), strides=(1, 1), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(16, (3, 3), strides=(1, 1), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Block 2: 32 filters (24x24 -> 12x12)
    Conv2D(32, (3, 3), strides=(1, 1), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(32, (3, 3), strides=(1, 1), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Block 3: 64 filters (12x12 -> 6x6)
    Conv2D(64, (3, 3), strides=(1, 1), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(64, (3, 3), strides=(1, 1), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Block 4: 128 filters (6x6 -> 3x3)
    Conv2D(128, (3, 3), strides=(1, 1), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(128, (3, 3), strides=(1, 1), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Flattening + Fully Connected + Softmax Output (Slides 74-80, 83, 97)
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(2, activation='softmax')
])

# Compile (Slide 83: Adam(learning_rate=0.001), categorical_crossentropy)
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# Train CNN (Slide 83 & 95: batch_size=32, EarlyStopping, ReduceLROnPlateau)
callbacks = [
    EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6),
    ModelCheckpoint(str(EXP_DIR / "emotion_stress_cnn.h5"), monitor='val_accuracy', save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    epochs=80,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks
)

# Evaluate on held-out test set
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

y_true = np.argmax(y_test, axis=1)
preds_orig = model.predict(X_test, verbose=0)
y_pred = np.argmax(preds_orig, axis=1)

# Horizontal-flip Test-Time Augmentation (TTA)
preds_flip = model.predict(X_test[:, :, ::-1, :], verbose=0)
tta_acc = np.mean(np.argmax(0.5 * (preds_orig + preds_flip), axis=1) == y_true)
print(f"Test Accuracy (with Flip TTA): {tta_acc:.4f}")

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
stress_detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

print("\nConfusion Matrix (rows=True [Calm, Stress], cols=Pred [Calm, Stress]):")
print(cm)
print(f"Stress Detection Rate (Recall/TPR): {stress_detection_rate:.4f}")
print(f"False Alarm Rate (FPR):             {false_alarm_rate:.4f}\n")
print(classification_report(y_true, y_pred, target_names=["Calm", "Stress"]))

# Plot and save training & validation accuracy/loss curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
axes[0].set_title('Model Accuracy (Experiment 6 - Slide CNN)')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Val Loss')
axes[1].set_title('Model Loss (Experiment 6 - Slide CNN)')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig(EXP_DIR / "training_history_exp6.png", dpi=150)
plt.close()
print("Training curves saved as training_history_exp6.png")

# Save trained model
model.save(str(EXP_DIR / "stress_detector_cnn_exp6.h5"))
print("Model saved as stress_detector_cnn_exp6.h5")
