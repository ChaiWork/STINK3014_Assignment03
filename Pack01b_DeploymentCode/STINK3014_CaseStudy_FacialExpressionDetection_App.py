# STINK 3014 - Neural Networks
# Chap 06 - Deep Learning: Real-Time Facial Stress Detection Deployment App (Part I-B)
#
# Features Implemented:
#   1. Trained CNN Loading (Experiment 4 default; press '4' or '6' live to switch Exp 4 <-> Exp 6 Slide CNN)
#   2. Real-time Webcam Capture & Haar Cascade Frontal Face Detection
#   3. Fast CNN Emotion/Stress Inference (optional Horizontal-Flip TTA toggle with 't')
#   4. Consecutive-Frame Stress Tracking & EMA Smoothing to suppress false alarms
#   5. On-Screen Visual Stress Level Meter HUD + Per-Face Probability Bars (fixed 'w' scope bug)
#   6. Non-Blocking Audio Beep Alerts (threaded winsound.Beep with cooldown; mute toggle with 'm')
#   7. Timestamped CSV Stress Logging (stress_events_log.csv)

import csv
import time
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


# ==============================================================================
# 1. PATHS & DEPLOYMENT CONFIGURATION
# ==============================================================================
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

MODEL_PATHS = {
    "exp4": [
        PROJECT_ROOT / "experiments" / "exp04_spatial_dropout_contrast" / "stress_detector_cnn_exp4.h5",
        APP_DIR / "emotion_stress_cnn.h5",
    ],
    "exp6": [
        PROJECT_ROOT / "experiments" / "exp06_slide_cnn_hyperparam_tuned" / "emotion_stress_cnn.h5",
        PROJECT_ROOT / "experiments" / "exp06_slide_cnn_hyperparam_tuned" / "stress_detector_cnn_exp6.h5",
    ],
}

CASCADE_Candidates = [
    APP_DIR / "haarcascade_frontalface_default.xml",
    Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
]

LOG_CSV_PATH = APP_DIR / "stress_events_log.csv"
LABELS_DICT = {0: "Calm", 1: "Stressed"}

# Stress tracking & false-alarm reduction thresholds
FRAME_STRESS_PROB_THRESHOLD = 0.55   # Frame counts as stressed when P(Stress) >= 0.55
EMA_ALPHA = 0.25                     # Exponential moving average smoothing factor
ALERT_CONSECUTIVE_FRAMES = 15        # Consecutive stressed frames needed for full duration weight
MAX_CONSECUTIVE_FRAMES = 30          # Cap on consecutive frame counter
ELEVATED_LEVEL_THRESHOLD = 0.30      # 0.00-0.30 = Calm, 0.30-0.70 = Elevated
HIGH_STRESS_ALERT_THRESHOLD = 0.70   # >= 0.70 = High Stress Alert!

# Audio alert & CSV logging intervals
ALERT_COOLDOWN_SEC = 2.5             # Minimum seconds between audio beeps
LOG_INTERVAL_SEC = 1.0               # Periodic logging interval during sustained stress


# ==============================================================================
# 2. HELPER FUNCTIONS (Model Loader, Audio Alert, CSV Logger, HUD Drawing)
# ==============================================================================
def resolve_existing_path(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None


def load_selected_model(key):
    path = resolve_existing_path(MODEL_PATHS.get(key, []))
    if path is None:
        raise FileNotFoundError(f"Could not find trained model for '{key}'. Checked: {MODEL_PATHS.get(key)}")
    print(f"[*] Loading CNN model [{key.upper()}] from: {path}")
    loaded = tf.keras.models.load_model(str(path), compile=False)
    # Warm up graph once with a dummy 48x48x1 input so first webcam frame has no lag
    _ = loaded(np.zeros((1, 48, 48, 1), dtype=np.float32), training=False)
    return loaded, path.name


def trigger_audio_beep_async(freq=1050, duration_ms=260):
    """Play warning beep on a daemon thread so webcam FPS never stutters."""
    def _beep():
        if HAS_WINSOUND:
            try:
                winsound.Beep(freq, duration_ms)
            except RuntimeError:
                pass
        else:
            print("\a", end="", flush=True)

    threading.Thread(target=_beep, daemon=True).start()


def init_csv_logger(csv_path):
    is_new = not csv_path.exists()
    f = open(csv_path, mode="a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if is_new:
        writer.writerow([
            "timestamp",
            "model",
            "predicted_label",
            "raw_stress_prob",
            "stress_level_pct",
            "stress_tier",
            "consecutive_stress_frames",
            "alert_triggered",
        ])
        f.flush()
    return f, writer


def get_stress_tier(stress_level):
    if stress_level >= HIGH_STRESS_ALERT_THRESHOLD:
        return "HIGH STRESS", (0, 0, 255)       # Red (BGR)
    if stress_level >= ELEVATED_LEVEL_THRESHOLD:
        return "ELEVATED", (0, 180, 255)        # Orange/Amber (BGR)
    return "CALM", (0, 210, 0)                  # Green (BGR)


def draw_emotion_bars(frame, x, y, w, predictions):
    """Draw mini Calm/Stressed probability bars next to the detected face (fixed 'w' parameter)."""
    frame_h, frame_w = frame.shape[:2]
    bar_width = 105
    bar_height = 18
    spacing = 32

    # Keep chart inside frame bounds when face is close to the right edge
    start_x = x + w + 12
    if start_x + bar_width + 10 > frame_w:
        start_x = max(10, x - bar_width - 12)
    start_y = max(25, min(y + 10, frame_h - 80))

    for i, prob in enumerate(predictions):
        label = LABELS_DICT[i]
        prob_percent = int(round(float(prob) * 100))
        top_y = start_y + i * (bar_height + spacing)

        # Background bar
        cv2.rectangle(
            frame,
            (start_x, top_y),
            (start_x + bar_width, top_y + bar_height),
            (70, 70, 70),
            -1,
        )

        # Foreground probability fill
        bar_length = int(bar_width * float(prob))
        color = (0, 210, 0) if i == 0 else (0, 0, 240)
        cv2.rectangle(
            frame,
            (start_x, top_y),
            (start_x + bar_length, top_y + bar_height),
            color,
            -1,
        )
        cv2.rectangle(
            frame,
            (start_x, top_y),
            (start_x + bar_width, top_y + bar_height),
            (210, 210, 210),
            1,
        )

        cv2.putText(
            frame,
            f"{label}: {prob_percent}%",
            (start_x, top_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def draw_stress_hud(frame, stress_level, consecutive_frames, model_key, use_tta, audio_muted, fps, alert_active):
    """Render top Head-Up Display with color-coded Stress Level Meter and status indicators."""
    frame_h, frame_w = frame.shape[:2]
    tier_name, tier_color = get_stress_tier(stress_level)

    # Semi-transparent top HUD banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame_w, 92), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Stress Level Meter Bar
    meter_x, meter_y = 18, 42
    meter_w, meter_h = min(360, frame_w - 220), 22
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x + meter_w, meter_y + meter_h), (75, 75, 75), -1)

    fill_w = int(meter_w * np.clip(stress_level, 0.0, 1.0))
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x + fill_w, meter_y + meter_h), tier_color, -1)
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x + meter_w, meter_y + meter_h), (220, 220, 220), 1)

    # Threshold tick marks at 30% (Elevated) and 70% (High Stress)
    for thresh in (ELEVATED_LEVEL_THRESHOLD, HIGH_STRESS_ALERT_THRESHOLD):
        tx = meter_x + int(meter_w * thresh)
        cv2.line(frame, (tx, meter_y - 3), (tx, meter_y + meter_h + 3), (255, 255, 255), 1)

    # Meter title & percentage
    pct_text = f"STRESS LEVEL: {stress_level * 100:5.1f}%  [{tier_name}]"
    cv2.putText(
        frame, pct_text, (meter_x, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, tier_color, 2, cv2.LINE_AA
    )

    # Consecutive frame counter & controls line
    sub_text = (
        f"Consecutive Frames: {consecutive_frames}/{ALERT_CONSECUTIVE_FRAMES}  |  "
        f"Keys: [4] Exp4  [6] Exp6  [T] TTA:{'ON' if use_tta else 'OFF'}  "
        f"[M] Sound:{'OFF' if audio_muted else 'ON'}  [Q] Quit"
    )
    cv2.putText(
        frame, sub_text, (meter_x, 82),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (215, 215, 215), 1, cv2.LINE_AA
    )

    # Right-side runtime stats (Model + FPS)
    stats_x = frame_w - 175
    cv2.putText(
        frame, f"Model: {model_key.upper()}", (stats_x, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 230, 255), 1, cv2.LINE_AA
    )
    cv2.putText(
        frame, f"FPS  : {fps:4.1f}", (stats_x, 56),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 230, 255), 1, cv2.LINE_AA
    )

    # Flashing red border cue during active High Stress Alert
    if alert_active:
        cv2.rectangle(frame, (2, 2), (frame_w - 3, frame_h - 3), (0, 0, 255), 4)
        cv2.putText(
            frame, "! HIGH STRESS ALERT !", (frame_w // 2 - 135, frame_h - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA
        )


def predict_face_probabilities(model, roi_norm, use_tta=False):
    """Fast direct forward pass (backend-agnostic for both TF and PyTorch CUDA backends)."""
    if use_tta:
        batch = np.concatenate([roi_norm, roi_norm[:, :, ::-1, :]], axis=0)
        preds = tf.keras.ops.convert_to_numpy(model(batch, training=False))
        return 0.5 * (preds[0] + preds[1])
    preds = tf.keras.ops.convert_to_numpy(model(roi_norm, training=False))
    return preds[0]


# ==============================================================================
# 3. MAIN REAL-TIME DETECTION LOOP
# ==============================================================================
def main():
    cascade_path = resolve_existing_path(CASCADE_Candidates)
    if cascade_path is None:
        raise FileNotFoundError("Could not locate haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(str(cascade_path))

    current_model_key = "exp4"
    model, model_filename = load_selected_model(current_model_key)

    csv_file, csv_writer = init_csv_logger(LOG_CSV_PATH)
    print(f"[*] Logging stress events to: {LOG_CSV_PATH}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        csv_file.close()
        raise RuntimeError("Could not open webcam (cv2.VideoCapture(0)). Check camera permissions.")

    use_tta = False
    audio_muted = False
    ema_stress_prob = 0.0
    consecutive_stress_frames = 0
    last_beep_time = 0.0
    last_log_time = 0.0
    prev_frame_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[!] Webcam frame read failed; exiting loop.")
                break

            now = time.perf_counter()
            dt = max(1e-6, now - prev_frame_time)
            prev_frame_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(48, 48))

            primary_stress_prob = None
            primary_label = "NoFace"

            if len(faces) > 0:
                # Sort detected faces largest-first so primary user drives the stress meter
                faces_sorted = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)

                for idx, (x, y, w, h) in enumerate(faces_sorted):
                    roi = cv2.resize(gray[y:y + h, x:x + w], (48, 48))
                    roi_norm = (roi.astype(np.float32) / 255.0).reshape(1, 48, 48, 1)

                    predictions = predict_face_probabilities(model, roi_norm, use_tta=use_tta)
                    class_id = int(np.argmax(predictions))
                    conf = float(predictions[class_id])
                    stress_prob = float(predictions[1])

                    if idx == 0:
                        primary_stress_prob = stress_prob
                        primary_label = LABELS_DICT[class_id]

                    box_color = (0, 210, 0) if class_id == 0 else (0, 0, 245)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

                    label_text = f"{LABELS_DICT[class_id]} ({conf * 100:.1f}%)"
                    cv2.putText(
                        frame, label_text, (x, max(105, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, box_color, 2, cv2.LINE_AA
                    )
                    draw_emotion_bars(frame, x, y, w, predictions)

                # Update consecutive-frame counter & EMA smoothed probability
                ema_stress_prob = EMA_ALPHA * primary_stress_prob + (1.0 - EMA_ALPHA) * ema_stress_prob
                if primary_stress_prob >= FRAME_STRESS_PROB_THRESHOLD:
                    consecutive_stress_frames = min(MAX_CONSECUTIVE_FRAMES, consecutive_stress_frames + 1)
                else:
                    consecutive_stress_frames = max(0, consecutive_stress_frames - 1)
            else:
                # Graceful recovery when face temporarily leaves frame
                ema_stress_prob *= 0.92
                consecutive_stress_frames = max(0, consecutive_stress_frames - 1)

            # Combined Stress Level (50% smoothed CNN probability + 50% sustained duration ratio)
            duration_ratio = min(1.0, consecutive_stress_frames / float(ALERT_CONSECUTIVE_FRAMES))
            stress_level = 0.5 * ema_stress_prob + 0.5 * duration_ratio
            tier_name, _ = get_stress_tier(stress_level)

            alert_active = (
                stress_level >= HIGH_STRESS_ALERT_THRESHOLD
                and consecutive_stress_frames >= ALERT_CONSECUTIVE_FRAMES
            )

            # Audio Beep Alert (with cooldown so it does not spam continuously)
            alert_just_triggered = False
            if alert_active and (now - last_beep_time >= ALERT_COOLDOWN_SEC):
                last_beep_time = now
                alert_just_triggered = True
                if not audio_muted:
                    trigger_audio_beep_async()

            # CSV Logging (logs immediately on alert trigger, or every LOG_INTERVAL_SEC when elevated/stressed)
            should_log = alert_just_triggered or (
                primary_stress_prob is not None
                and stress_level >= ELEVATED_LEVEL_THRESHOLD
                and (now - last_log_time >= LOG_INTERVAL_SEC)
            )
            if should_log:
                last_log_time = now
                csv_writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    model_filename,
                    primary_label,
                    f"{(primary_stress_prob or 0.0):.4f}",
                    f"{stress_level * 100:.2f}",
                    tier_name,
                    consecutive_stress_frames,
                    int(alert_just_triggered),
                ])
                csv_file.flush()

            # Draw Top Stress Meter HUD
            draw_stress_hud(
                frame, stress_level, consecutive_stress_frames,
                current_model_key, use_tta, audio_muted, fps, alert_active
            )

            cv2.imshow("STINK3014 - Real-Time Facial Stress Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("4") and current_model_key != "exp4":
                model, model_filename = load_selected_model("exp4")
                current_model_key = "exp4"
            elif key == ord("6") and current_model_key != "exp6":
                model, model_filename = load_selected_model("exp6")
                current_model_key = "exp6"
            elif key == ord("t"):
                use_tta = not use_tta
            elif key == ord("m"):
                audio_muted = not audio_muted

    finally:
        cap.release()
        cv2.destroyAllWindows()
        csv_file.close()
        print("[*] Webcam released and stress_events_log.csv saved cleanly.")


if __name__ == "__main__":
    main()
