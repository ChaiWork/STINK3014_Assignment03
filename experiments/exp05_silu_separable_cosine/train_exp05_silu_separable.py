#STINK 3014 - Neural Networks
#Chap 06 - Deep Learning (Stress Detection Model - Experiment 5: Sequential SiLU + SeparableConv2D + Cosine Annealing + Class Weights)


from pathlib import Path
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, SeparableConv2D, BatchNormalization, Activation,
    MaxPooling2D, SpatialDropout2D, GlobalAveragePooling2D, Dense, Dropout,
    RandomFlip, RandomRotation, RandomZoom, RandomTranslation, RandomContrast
)

# data source
EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
data = pd.read_csv(PROJECT_ROOT / "Pack01a_BaselineCode" / "fer2013.csv")
images = []
labels = []

# Select a record by index
record_index = 10  # change this to view any row
row = data.iloc[record_index]

# Get emotion label
emotion_label = int(row['emotion'])

# Convert pixels string to numpy array
pixels = np.array(row['pixels'].split(), dtype=np.uint8)
img = pixels.reshape(48,48)  # FER2013 images are 48x48

# Display using matplotlib
plt.imshow(img, cmap='inferno')
plt.title(f'FER2013 Record {record_index} - Emotion {emotion_label}')
plt.axis('off')
plt.show()


# FER2013 mapping: 0=Angry,1=Disgust,2=Fear,3=Happy,4=Sad,5=Surprise,6=Neutral
stress_classes = [0,2,4]  # Angry, Fear, Sad -> stress
calm_classes   = [3,5,6]  # Happy, Surprise, Neutral -> calm

for index, row in data.iterrows():
    emotion = int(row['emotion'])
    pixels = np.array(row['pixels'].split(), dtype=np.uint8)
    img = pixels.reshape(48,48)

    if emotion in stress_classes:
        label = 1  # Stress
    elif emotion in calm_classes:
        label = 0  # Calm
    else:
        continue  # Exclude class 1 (Disgust) rather than mislabeling it as Calm
    images.append(img)
    labels.append(label)
X = np.array(images, dtype=np.float32).reshape(-1,48,48,1)/255.0
y = to_categorical(labels, num_classes=2)

# Split dataset (stratified to preserve Stress/Calm ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=labels
)

# Compute balanced class weights to address Calm vs. Stress sample imbalance
y_train_int = np.argmax(y_train, axis=1)
weights = compute_class_weight(class_weight='balanced', classes=np.array([0, 1]), y=y_train_int)
class_weights = {0: float(weights[0]), 1: float(weights[1])}
print(f"Balanced Class Weights -> Calm (0): {class_weights[0]:.4f}, Stress (1): {class_weights[1]:.4f}")

# Build CNN (Sequential style: Conv -> BatchNorm(momentum=0.95) -> SiLU + 5th SeparableConv2D block)

model = Sequential([
    Input(shape=(48, 48, 1)),

    # Lighting + Geometry data augmentation (active only during training)
    RandomFlip("horizontal"),
    RandomRotation(0.04),
    RandomZoom(0.1),
    RandomTranslation(0.08, 0.08),
    RandomContrast(0.15),

    # Block 1 (48x48 -> 24x24)
    Conv2D(32, (3, 3), padding='same', use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    Conv2D(32, (3, 3), padding='same', use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    MaxPooling2D((2, 2)),
    SpatialDropout2D(0.15),

    # Block 2 (24x24 -> 12x12)
    Conv2D(64, (3, 3), padding='same', use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    Conv2D(64, (3, 3), padding='same', use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    MaxPooling2D((2, 2)),
    SpatialDropout2D(0.20),

    # Block 3 (12x12 -> 6x6)
    Conv2D(128, (3, 3), padding='same', use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    Conv2D(128, (3, 3), padding='same', use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    MaxPooling2D((2, 2)),
    SpatialDropout2D(0.25),

    # Block 4 (6x6 -> 3x3)
    Conv2D(256, (3, 3), padding='same', use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    Conv2D(256, (3, 3), padding='same', use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    MaxPooling2D((2, 2)),
    SpatialDropout2D(0.30),

    # Block 5: Finer-scale depthwise-separable refinement at 3x3 (no extra pooling)
    SeparableConv2D(
        256, (3, 3), padding='same', use_bias=False,
        depthwise_initializer='he_normal', pointwise_initializer='he_normal'
    ),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    SpatialDropout2D(0.30),

    # Trimmed Classifier head
    GlobalAveragePooling2D(),
    Dense(128, use_bias=False, kernel_initializer='he_normal'),
    BatchNormalization(momentum=0.95),
    Activation('silu'),
    Dropout(0.50),
    Dense(2, activation='softmax')
])

TOTAL_EPOCHS = 120
INITIAL_LR = 5e-4
MIN_LR = 5e-6
WARMUP_EPOCHS = 4


def cosine_warmup_schedule(epoch):
    if epoch < WARMUP_EPOCHS:
        return INITIAL_LR * float(epoch + 1) / float(WARMUP_EPOCHS)
    progress = float(epoch - WARMUP_EPOCHS) / float(max(1, TOTAL_EPOCHS - WARMUP_EPOCHS))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return MIN_LR + (INITIAL_LR - MIN_LR) * cosine_decay


model.compile(
    optimizer=AdamW(learning_rate=INITIAL_LR, weight_decay=3e-4),
    loss=CategoricalCrossentropy(label_smoothing=0.08),
    metrics=['accuracy']
)

model.summary()

# Train CNN
callbacks = [
    LearningRateScheduler(cosine_warmup_schedule, verbose=0),
    EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True),
    ModelCheckpoint(str(EXP_DIR / "emotion_stress_cnn_exp5.h5"), monitor='val_accuracy', save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    epochs=TOTAL_EPOCHS,
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=callbacks
)

# Evaluate on held-out test set
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss: {test_loss:.4f} | Test Accuracy (Standard): {test_acc:.4f}")

y_true = np.argmax(y_test, axis=1)
preds_orig = model.predict(X_test, verbose=0)
y_pred = np.argmax(preds_orig, axis=1)

# Horizontal-flip Test-Time Augmentation (TTA)
preds_flip = model.predict(X_test[:, :, ::-1, :], verbose=0)
preds_tta = 0.5 * (preds_orig + preds_flip)
y_pred_tta = np.argmax(preds_tta, axis=1)
tta_acc = np.mean(y_pred_tta == y_true)
print(f"Test Accuracy (with Flip TTA):    {tta_acc:.4f}")

# Report Confusion Matrix & Classification Report with Flip TTA enabled
cm = confusion_matrix(y_true, y_pred_tta)
tn, fp, fn, tp = cm.ravel()
stress_detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

print("\nConfusion Matrix [Flip TTA] (rows=True [Calm, Stress], cols=Pred [Calm, Stress]):")
print(cm)
print(f"Stress Detection Rate (Recall/TPR): {stress_detection_rate:.4f}")
print(f"False Alarm Rate (FPR):             {false_alarm_rate:.4f}\n")
print(classification_report(y_true, y_pred_tta, target_names=["Calm", "Stress"]))

# Plot and save training & validation accuracy/loss curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
axes[0].set_title('Model Accuracy (Experiment 5)')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Val Loss')
axes[1].set_title('Model Loss (Experiment 5)')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig(EXP_DIR / "training_history_exp5.png", dpi=150)
plt.close()
print("Training curves saved as training_history_exp5.png")

# Save trained model
model.save(str(EXP_DIR / "stress_detector_cnn_exp5.h5"))
print("Model saved as stress_detector_cnn_exp5.h5")
