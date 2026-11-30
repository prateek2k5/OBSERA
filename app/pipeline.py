from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

log = logging.getLogger("obsera.pipeline")

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

# Keep these exact mouth landmark indices aligned with train_mouth_svm.py.
MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT = 13, 14, 308, 78

YAWN_FEATURE_ORDER = [
    "mar",
    "mar_roll_mean_3", "mar_roll_std_3", "mar_roll_max_3", "mar_roll_min_3",
    "mar_roll_mean_5", "mar_roll_std_5", "mar_roll_max_5", "mar_roll_min_5",
    "mar_roll_mean_10", "mar_roll_std_10", "mar_roll_max_10", "mar_roll_min_10",
    "mar_delta_1", "mar_delta_3", "mar_sq",
]


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(landmarks, indices):
    pts = [(landmarks[i].x, landmarks[i].y) for i in indices]
    horizontal = distance(pts[0], pts[3])
    if not horizontal:
        return 0.0
    return (
        distance(pts[1], pts[5]) + distance(pts[2], pts[4])
    ) / (2 * horizontal)


def mouth_aspect_ratio(landmarks):
    top, bottom = landmarks[MOUTH_TOP], landmarks[MOUTH_BOTTOM]
    left, right = landmarks[MOUTH_LEFT], landmarks[MOUTH_RIGHT]
    horizontal = math.hypot(left.x - right.x, left.y - right.y)
    vertical = math.hypot(top.x - bottom.x, top.y - bottom.y)
    return vertical / horizontal if horizontal else 0.0


def crop_eye(frame, landmarks, indices, pad=6):
    h, w = frame.shape[:2]
    points = [
        (int(landmarks[i].x * w), int(landmarks[i].y * h))
        for i in indices
    ]
    x1 = max(0, min(p[0] for p in points) - pad)
    x2 = min(w, max(p[0] for p in points) + pad)
    y1 = max(0, min(p[1] for p in points) - pad)
    y2 = min(h, max(p[1] for p in points) + pad)

    if x2 - x1 < 8 or y2 - y1 < 8:
        return None

    return frame[y1:y2, x1:x2]


class DrowsinessEngine:
    """One isolated inference engine per browser monitoring session."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.eye_model = None
        self.yawn_model = None

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.frame_index = 0
        self.baseline = None
        self.cnn_open_baseline = None

        # Per-user calibration starts when the first face is detected.
        self.calibration_seconds = 5.0
        self.calibration_started_at = None
        self.calibration_ear_samples = []
        self.calibration_cnn_samples = []
        self.calibration_light_samples = []

        self.eye_closed_since = None
        self.score_history = deque()
        self.last_alert = 0.0
        self.last_cnn_prob = None
        self.last_yawn_prob = None
        self.last_yawn_flag = 0
        self.mar_history = deque(maxlen=10)
        self.last_inference = 0.0

        self.cooldown = float(os.getenv("ALARM_COOLDOWN_SECONDS", "15"))
        self.ear_threshold = float(os.getenv("EAR_THRESHOLD", "0.21"))
        self.closed_seconds = float(os.getenv("EYE_CLOSED_SECONDS", "3"))
        self.score_threshold = float(os.getenv("SCORE_THRESHOLD", "60"))
        self.window_seconds = float(os.getenv("SCORE_WINDOW_SECONDS", "60"))
        self.required_high_seconds = float(os.getenv("HIGH_SCORE_SECONDS", "10"))

        self._load_models()

    def _load_models(self):
        eye_path = self.model_dir / "eye_cnn_premade.h5"

        if eye_path.exists():
            try:
                # Import lazily so the API can still start if TensorFlow is absent.
                import tensorflow as tf
                from tensorflow.keras.models import load_model

                # Older H5 MobileNetV2 files can contain `groups: 1` in the
                # DepthwiseConv2D config. Some newer Keras versions reject it.
                # Remove that redundant value while deserializing the old model.
                class CompatibleDepthwiseConv2D(
                    tf.keras.layers.DepthwiseConv2D
                ):
                    @classmethod
                    def from_config(cls, config):
                        config = dict(config)
                        config.pop("groups", None)
                        return cls(**config)

                self.eye_model = load_model(
                    str(eye_path),
                    compile=False,
                    custom_objects={
                        "DepthwiseConv2D": CompatibleDepthwiseConv2D,
                        "keras.layers.DepthwiseConv2D": CompatibleDepthwiseConv2D,
                    },
                )
                log.info("Eye CNN loaded: %s", eye_path)

            except Exception:
                log.exception(
                    "Eye CNN could not be loaded; EAR-only eye scoring will be used"
                )
        else:
            log.warning("Eye CNN not found at %s", eye_path)

        yawn_path = self.model_dir / "yawn_svm.joblib"

        if yawn_path.exists():
            try:
                candidate = joblib.load(yawn_path)
                expected = getattr(candidate, "n_features_in_", None)

                if expected == len(YAWN_FEATURE_ORDER):
                    self.yawn_model = candidate
                    log.info("Yawn SVM loaded with its 16-feature training schema")
                else:
                    log.warning(
                        "Yawn SVM expects %s features; project feature schema has %s. "
                        "Using geometric MAR fallback.",
                        expected,
                        len(YAWN_FEATURE_ORDER),
                    )

            except Exception:
                log.exception("Yawn SVM could not be loaded; MAR fallback will be used")
        else:
            log.warning("Yawn SVM not found at %s", yawn_path)

    def _eye_probability(self, frame, landmarks):
        if self.eye_model is None:
            return None

        patches = [
            crop_eye(frame, landmarks, LEFT_EYE),
            crop_eye(frame, landmarks, RIGHT_EYE),
        ]

        if any(patch is None for patch in patches):
            return None

        batch = np.stack(
            [
                cv2.cvtColor(
                    cv2.resize(patch, (96, 96)),
                    cv2.COLOR_BGR2RGB,
                ).astype(np.float32) / 127.5 - 1.0
                for patch in patches
            ],
            axis=0,
        )

        try:
            predictions = np.asarray(
                self.eye_model.predict(batch, verbose=0)
            ).reshape(-1)

            if predictions.size == 0:
                return None

            return float(np.clip(np.mean(predictions[:2]), 0.0, 1.0))

        except Exception:
            log.exception("Eye CNN inference failed")
            return None

    def _yawn_features(self, mar):
        """Reproduce build_rolling_features() from train_mouth_svm.py."""
        self.mar_history.append(float(mar))
        values = np.asarray(self.mar_history, dtype=np.float64)

        features = [float(mar)]

        for window in (3, 5, 10):
            sample = values[-window:]
            features.extend(
                [
                    float(np.mean(sample)),
                    float(np.std(sample, ddof=1)) if len(sample) > 1 else 0.0,
                    float(np.max(sample)),
                    float(np.min(sample)),
                ]
            )

        features.append(
            float(mar - values[-2]) if len(values) >= 2 else 0.0
        )

        # pandas s.shift(3).fillna(s): first three rows have delta 0.
        features.append(
            float(mar - values[-4]) if len(values) >= 4 else 0.0
        )
        features.append(float(mar ** 2))

        return np.asarray(features, dtype=np.float32).reshape(1, -1)

    def _yawn_probability(self, mar):
        features = self._yawn_features(mar)

        if self.yawn_model is not None:
            try:
                probability = float(
                    self.yawn_model.predict_proba(features)[0][1]
                )
                return probability, int(probability >= 0.6)

            except Exception:
                log.exception("Yawn SVM inference failed; using MAR fallback")

        # Geometric fallback; threshold can be tuned after observing live MAR.
        probability = float(np.clip((mar - 0.30) / 0.35, 0.0, 1.0))
        return probability, int(mar > 0.45)

    def _alert_state(self, score, ear, now):
        self.score_history.append((now, score))

        while (
            self.score_history
            and self.score_history[0][0] < now - self.window_seconds
        ):
            self.score_history.popleft()

        cumulative = 0.0
        entries = list(self.score_history)

        for index in range(1, len(entries)):
            previous_time, previous_score = entries[index - 1]
            current_time, _ = entries[index]

            if previous_score > self.score_threshold:
                cumulative += max(0.0, current_time - previous_time)

        ear_trigger = False

        if ear is not None and ear < self.ear_threshold:
            if self.eye_closed_since is None:
                self.eye_closed_since = now

            ear_trigger = (
                now - self.eye_closed_since
            ) >= self.closed_seconds
        else:
            self.eye_closed_since = None

        score_trigger = cumulative >= self.required_high_seconds
        alert = (
            ear_trigger or score_trigger
        ) and (now - self.last_alert >= self.cooldown)

        if alert:
            self.last_alert = now
            self.score_history.clear()
            self.eye_closed_since = None

        return alert, cumulative

    def process_jpeg(self, payload: bytes):
        encoded = np.frombuffer(payload, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        if frame is None:
            return {"type": "error", "message": "Invalid camera frame"}

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        now = time.monotonic()
        self.frame_index += 1

        if not result.multi_face_landmarks:
            self.eye_closed_since = None
            if self.baseline is None:
                self.calibration_started_at = None
                self.calibration_ear_samples.clear()
                self.calibration_cnn_samples.clear()
                self.calibration_light_samples.clear()

            return {
                "type": "metrics",
                "face_detected": False,
                "status": "NO FACE",
                "ear": None,
                "mar": None,
                "eye_probability": self.last_cnn_prob,
                "yawn_probability": self.last_yawn_prob,
                "yawn": 0,
                "score": 0,
                "fps": 0,
                "alert": False,
                "calibrated": self.baseline is not None,
                "calibration_remaining": (
                    None
                    if self.baseline is not None
                    or self.calibration_started_at is None
                    else round(
                        max(
                            0.0,
                            self.calibration_seconds
                            - (now - self.calibration_started_at),
                        ),
                        1,
                    )
                ),
            }

        landmarks = result.multi_face_landmarks[0].landmark

        ear = (
            eye_aspect_ratio(landmarks, LEFT_EYE)
            + eye_aspect_ratio(landmarks, RIGHT_EYE)
        ) / 2.0

        mar = mouth_aspect_ratio(landmarks)

        # Estimate brightness inside the detected face region.
        h, w = frame.shape[:2]
        face_x = [int(point.x * w) for point in landmarks]
        face_y = [int(point.y * h) for point in landmarks]
        fx1, fx2 = max(0, min(face_x)), min(w, max(face_x))
        fy1, fy2 = max(0, min(face_y)), min(h, max(face_y))
        if fx2 > fx1 and fy2 > fy1:
            face_gray = cv2.cvtColor(
                frame[fy1:fy2, fx1:fx2], cv2.COLOR_BGR2GRAY
            )
            face_brightness = float(np.mean(face_gray))
        else:
            face_brightness = 0.0

        # CNN is relatively expensive; run it every fifth processed frame.
        if self.frame_index % 5 == 0 or self.last_cnn_prob is None:
            self.last_cnn_prob = self._eye_probability(frame, landmarks)

        # Start the five-second timer on the first frame with a detected face.
        if self.calibration_started_at is None:
            self.calibration_started_at = now

        calibration_elapsed = now - self.calibration_started_at

        if self.baseline is None:
            # Ignore obviously closed/blink frames while learning the user's
            # normal open-eye EAR. CNN samples are collected alongside EAR.
            if ear > 0.12:
                self.calibration_ear_samples.append(float(ear))
                self.calibration_light_samples.append(face_brightness)
                if self.last_cnn_prob is not None:
                    self.calibration_cnn_samples.append(
                        float(self.last_cnn_prob)
                    )

            if calibration_elapsed >= self.calibration_seconds:
                ear_count = len(self.calibration_ear_samples)
                median_ear = (
                    float(np.median(self.calibration_ear_samples))
                    if ear_count else 0.0
                )
                median_light = (
                    float(np.median(self.calibration_light_samples))
                    if self.calibration_light_samples else 0.0
                )
                median_cnn = (
                    float(np.median(self.calibration_cnn_samples))
                    if self.calibration_cnn_samples else None
                )

                failure_reason = None
                if ear_count < 20:
                    failure_reason = "Not enough clear eye samples. Keep your face centered."
                elif median_light < 35:
                    failure_reason = "Low light. Move to a brighter area."
                elif median_ear < 0.15:
                    failure_reason = "Eyes appear closed. Keep your eyes naturally open."
                elif median_cnn is not None and median_cnn > 0.70:
                    failure_reason = "Eyes appear closed. Keep your eyes naturally open."

                if failure_reason:
                    log.info("Eye calibration retry: %s (samples=%d)", failure_reason, ear_count)
                    self.calibration_started_at = now
                    self.calibration_ear_samples.clear()
                    self.calibration_cnn_samples.clear()
                    self.calibration_light_samples.clear()
                    return {
                        "type": "metrics",
                        "face_detected": True,
                        "status": "CALIBRATION_RETRY",
                        "ear": round(float(ear), 4),
                        "mar": round(float(mar), 4),
                        "eye_probability": (
                            None if self.last_cnn_prob is None
                            else round(self.last_cnn_prob, 3)
                        ),
                        "yawn_probability": None,
                        "yawn": 0,
                        "gaze": "Center",
                        "score": 0,
                        "fps": None,
                        "alert": False,
                        "calibrated": False,
                        "calibration_remaining": self.calibration_seconds,
                        "calibration_reason": failure_reason,
                        "calibration_samples": ear_count,
                    }

                self.baseline = median_ear
                if self.calibration_cnn_samples:
                    self.cnn_open_baseline = median_cnn

                self.ear_threshold = max(0.06, self.baseline * 0.72)

                log.info(
                    "Eye calibration complete: EAR baseline=%.4f, "
                    "CNN open baseline=%s, samples=%d",
                    self.baseline,
                    (
                        f"{self.cnn_open_baseline:.4f}"
                        if self.cnn_open_baseline is not None
                        else "unavailable"
                    ),
                    ear_count,
                )

        # Update rolling MAR features on every processed frame.
        yawn_probability, yawn_flag = self._yawn_probability(mar)
        self.last_yawn_prob = yawn_probability
        self.last_yawn_flag = yawn_flag

        if self.baseline is None:
            remaining = max(
                0.0, self.calibration_seconds - calibration_elapsed
            )
            return {
                "type": "metrics",
                "face_detected": True,
                "status": "CALIBRATING",
                "ear": round(float(ear), 4),
                "mar": round(float(mar), 4),
                "eye_probability": (
                    None if self.last_cnn_prob is None
                    else round(self.last_cnn_prob, 3)
                ),
                "yawn_probability": (
                    None if self.last_yawn_prob is None
                    else round(self.last_yawn_prob, 3)
                ),
                "yawn": 0,
                "gaze": "Center",
                "score": 0,
                "fps": None,
                "alert": False,
                "high_score_seconds": 0,
                "calibrated": False,
                "calibration_remaining": round(remaining, 1),
            }

        closed_threshold = max(0.06, self.baseline * 0.72)
        ear_score = float(
            np.clip(
                (closed_threshold - ear) / max(0.08, self.baseline * 0.55),
                0.0,
                1.0,
            )
        )

        # The trained eye model labels are open=0, closed=1. Remove the
        # user's measured open-eye probability before scoring closed eyes.
        if self.last_cnn_prob is None:
            cnn_score = None
        elif self.cnn_open_baseline is None:
            cnn_score = self.last_cnn_prob
        else:
            cnn_score = float(
                np.clip(
                    (self.last_cnn_prob - self.cnn_open_baseline)
                    / max(0.10, 1.0 - self.cnn_open_baseline),
                    0.0,
                    1.0,
                )
            )

        eye_score = (
            ear_score
            if cnn_score is None
            else (0.6 * cnn_score + 0.4 * ear_score)
        )

        eye_points = eye_score * 50.0
        yawn_points = (
            (self.last_yawn_prob or 0.0) * 30.0
            if self.last_yawn_flag
            else 0.0
        )

        left_x = float(np.mean([landmarks[i].x for i in LEFT_EYE]))
        right_x = float(np.mean([landmarks[i].x for i in RIGHT_EYE]))
        center_x = (left_x + right_x) / 2.0

        gaze = (
            "Left"
            if center_x < 0.45
            else ("Right" if center_x > 0.55 else "Center")
        )
        gaze_points = 2.0 if gaze != "Center" else 0.0

        score = float(min(100.0, eye_points + yawn_points + gaze_points))
        alert, high_seconds = self._alert_state(score, ear, now)

        return {
            "type": "metrics",
            "face_detected": True,
            "status": (
                "DROWSY"
                if score >= 60
                else ("WARNING" if score >= 35 else "NORMAL")
            ),
            "ear": round(float(ear), 4),
            "mar": round(float(mar), 4),
            "eye_probability": (
                None
                if self.last_cnn_prob is None
                else round(self.last_cnn_prob, 3)
            ),
            "yawn_probability": (
                None
                if self.last_yawn_prob is None
                else round(self.last_yawn_prob, 3)
            ),
            "yawn": int(self.last_yawn_flag),
            "gaze": gaze,
            "score": round(score, 1),
            "fps": None,
            "alert": bool(alert),
            "high_score_seconds": round(high_seconds, 1),
            "calibrated": self.baseline is not None,
            "calibration_remaining": 0.0,
        }

    def close(self):
        try:
            self.face_mesh.close()
        except Exception:
            pass
