# OBSERA — Real-time Driver Drowsiness Monitor

OBSERA 2.0 replaces the Streamlit camera workflow with a FastAPI application, browser-native camera capture, WebSocket frame transport, and a dedicated inference pipeline.

## What changed

- **Browser camera:** `getUserMedia()` captures the camera directly in the browser. Camera access works on `localhost` or an HTTPS deployment.
- **Low-latency transport:** JPEG frames travel over a WebSocket. The browser skips frames when its send buffer is busy, and the server uses a one-frame latest-wins queue. This prevents an ever-growing backlog.
- **Separated inference:** MediaPipe, EAR/MAR calculations, CNN inference and alert thresholds live in `app/pipeline.py`, not in UI code.
- **Browser alarm:** Web Audio generates the alert sound after the user presses Start monitoring (required by browser autoplay policies). A visible alert accompanies the sound.
- **Deployment:** Docker image and Render blueprint are included.

## Models

Place the supplied model files here:

```text
models/
  eye_cnn_premade.h5
  yawn_svm.joblib
```

The eye CNN expects `(96, 96, 3)` image patches, matching the preprocessing in the previous application.

### Yawn SVM feature compatibility

The uploaded `train_mouth_svm.py` defines the exact 16-feature schema. The runtime now reproduces its `FEATURE_ORDER` and rolling windows (3, 5 and 10), sample standard deviation, deltas and squared MAR. It also uses the same mouth landmark indices (13, 14, 308, 78). The trained SVM can therefore be loaded when its feature count is 16.

**Training-data caveat:** the supplied training script sorts all `yawn` images and then all `no_yawn` images, and calculates rolling features over that combined list. These are not necessarily chronological video sequences, so the rolling features at training time may not represent the same temporal behavior seen during live camera inference. The runtime follows the training feature formula, but the SVM should be re-evaluated and ideally retrained using temporally ordered clips/sequences before relying on its predictions.

The eye training script uses `label_map = {"open": 0, "closed": 1}`, RGB directory images resized to 96×96 and divided by 255. The runtime uses the same RGB / 96×96 / 1/255 input convention; its sigmoid output is interpreted as closed-eye probability.

## Run locally

Recommended: Python 3.11.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and press **Start monitoring**. Allow camera access and keep the tab open.

If TensorFlow cannot load the eye model, the service continues with EAR-based eye scoring. Check the server logs for model-loading details.

## Docker

```bash
docker build -t obsera .
docker run --rm -p 8000:8000 obsera
```

Then open http://localhost:8000.

## Deploy to Render

1. Push this project, including the `models/` directory, to your GitHub repository.
2. In Render, choose **New + → Blueprint** and select the repository.
3. Render reads `render.yaml`, builds the Docker image, and starts the web service.
4. Open the generated HTTPS URL and grant camera permission.

The app uses WebSockets, which Render supports. Do not deploy this camera application to a serverless function platform that does not support long-lived WebSocket connections.

## Configuration

The following environment variables can tune alert behavior:

| Variable | Default | Meaning |
|---|---:|---|
| `EAR_THRESHOLD` | `0.21` | EAR below this value starts the eye-closure timer |
| `EYE_CLOSED_SECONDS` | `3` | Continuous seconds below EAR threshold before alert |
| `SCORE_THRESHOLD` | `60` | Score threshold for cumulative alert |
| `SCORE_WINDOW_SECONDS` | `60` | Sliding score window |
| `HIGH_SCORE_SECONDS` | `10` | Seconds above score threshold within the window |
| `ALARM_COOLDOWN_SECONDS` | `15` | Minimum time between alerts |
| `MODEL_DIR` | `./models` | Model directory |

## Important operational notes

- Camera access requires HTTPS in production (localhost is treated as a secure context by browsers).
- The user must interact with the page before browser audio can play. Pressing Start monitoring initializes audio.
- The service processes frames in memory and does not save camera images or recordings.
- Use a persistent web service with enough RAM for TensorFlow + MediaPipe. A small CPU instance may have low inference FPS; tune capture resolution/rate or use a larger instance if required.
- This is a driver-assistance prototype, not a certified safety device. It can miss or incorrectly classify drowsiness. Drivers must not rely on it as the sole safety measure.
