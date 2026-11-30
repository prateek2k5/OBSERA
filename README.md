
# OBSERA — Real-Time Driver Drowsiness Monitor

OBSERA 2.0 is a real-time driver drowsiness monitoring application built using computer vision, machine learning, FastAPI, and WebSockets.

<p align="center">
  **Live Demo:** https://obsera-33jm.onrender.com/
</p>

OBSERA replaces the traditional Streamlit camera workflow with a FastAPI application, browser-native camera capture, WebSocket frame transport, and a dedicated inference pipeline.

## Live Deployment

**Try OBSERA:** https://obsera-33jm.onrender.com/

Open the application, allow camera access, and click **Start Monitoring** to begin.

## Features

- **Browser Camera:** `getUserMedia()` captures the camera directly in the browser. Camera access works on `localhost` or an HTTPS deployment.
- **Low-Latency Transport:** JPEG frames travel over a WebSocket. The browser skips frames when its send buffer is busy, and the server uses a one-frame latest-wins queue. This prevents an ever-growing backlog.
- **Personalized Eye Calibration:** An initial 5-second calibration analyzes the user's eyes and establishes a personalized baseline.
- **Eye Closure Detection:** Combines Eye Aspect Ratio (EAR) and CNN-based eye classification.
- **Yawn Detection:** Uses a trained SVM model and facial landmark features.
- **Gaze Monitoring:** Analyzes eye and face positioning.
- **Separated Inference:** MediaPipe, EAR/MAR calculations, CNN inference, and alert thresholds live in `app/pipeline.py`, not in UI code.
- **Browser Alarm:** Web Audio generates the alert sound after the user presses Start Monitoring (required by browser autoplay policies). A visible alert accompanies the sound.
- **Deployment:** Docker image and Render deployment configuration are included.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Real-time Communication | WebSockets |
| Face and Landmark Detection | MediaPipe |
| Eye Classification | TensorFlow / Keras |
| Yawn Classification | Scikit-learn SVM |
| Image Processing | OpenCV |
| Deployment | Docker, Render |

## Project Structure

```text
OBSERA/
├── app/
│   ├── main.py
│   ├── pipeline.py
│   └── static/
│       ├── app.js
│       ├── style.css
│       └── index.html
├── models/
│   ├── eye_cnn_premade.h5
│   └── yawn_svm.joblib
├── requirements.txt
├── Dockerfile
├── render.yaml
└── README.md
```

## Models

Place the supplied model files here:

```text
models/
  eye_cnn_premade.h5
  yawn_svm.joblib
```

### 1. Eye Classification CNN

The eye CNN expects `(96, 96, 3)` RGB image patches.

- Input images are resized to 96 × 96.
- The model classifies eyes as open or closed.
- The sigmoid output is interpreted as closed-eye probability.
- Runtime preprocessing must match the preprocessing used during model training.

### 2. Yawn SVM Feature Compatibility

The uploaded `train_mouth_svm.py` defines the exact 16-feature schema.

The runtime reproduces its:

- `FEATURE_ORDER`
- Rolling windows (3, 5 and 10)
- Sample standard deviation
- Feature deltas
- Squared MAR
- Mouth landmark indices (13, 14, 308, 78)

The trained SVM can therefore be loaded when its feature count is 16.

**Training-data caveat:** The supplied training script sorts all `yawn` images and then all `no_yawn` images, and calculates rolling features over that combined list. These are not necessarily chronological video sequences, so the rolling features at training time may not represent the same temporal behavior seen during live camera inference.

The runtime follows the training feature formula, but the SVM should be re-evaluated and ideally retrained using temporally ordered clips/sequences before relying on its predictions.

### 3. Eye Model Preprocessing Note

The original eye training script uses:

```python
label_map = {"open": 0, "closed": 1}
```

It resizes RGB directory images to 96 × 96 and divides pixel values by 255.

The deployed runtime uses MobileNetV2-style normalization:

```python
x = x / 127.5 - 1.0
```

Make sure the runtime preprocessing matches the actual model's training pipeline. The sigmoid output is interpreted as closed-eye probability.

## Personalized Eye Calibration

OBSERA performs an initial 5-second eye calibration when monitoring starts.

The calibration establishes an eye-related baseline for the individual user rather than relying entirely on a fixed eye measurement.

Calibration quality checks help identify unsuitable samples, and the application can retry calibration when necessary.

This makes the initial eye analysis more adaptable to differences between users, camera positioning, and eye appearance. It does not guarantee accurate detection for every person or environment.

## Run Locally

Recommended: Python 3.11.

### 1. Clone the Repository

```bash
git clone https://github.com/prateek2k5/OBSERA.git
cd OBSERA
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the Application

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 5. Open OBSERA

Visit:

http://127.0.0.1:8000

Press **Start Monitoring**, allow camera access, and keep the browser tab open.

If TensorFlow cannot load the eye model, the service continues with EAR-based eye scoring. Check the server logs for model-loading details.

## Docker

Build the Docker image:

```bash
docker build -t obsera .
```

Run the container:

```bash
docker run --rm -p 8000:8000 obsera
```

Then open:

http://localhost:8000

## Deploy to Render

1. Push this project, including the `models/` directory, to your GitHub repository.
2. In Render, choose **New + → Blueprint** and select the repository.
3. Render reads `render.yaml`, builds the Docker image, and starts the web service.
4. Open the generated HTTPS URL and grant camera permission.

**Live deployment:** https://obsera-33jm.onrender.com/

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

## How It Works

1. The browser requests webcam access.
2. The user presses Start Monitoring.
3. OBSERA performs an initial personalized eye calibration.
4. JPEG camera frames are captured and transmitted through a WebSocket.
5. The backend processes frames using MediaPipe and trained machine learning models.
6. Eye closure, yawning, and gaze-related signals are analyzed.
7. The application updates the monitoring dashboard and triggers alerts when configured conditions are met.

## Important Operational Notes

- Camera access requires HTTPS in production. Localhost is treated as a secure context by browsers.
- The user must interact with the page before browser audio can play. Pressing Start Monitoring initializes audio.
- The service processes frames in memory and does not save camera images or recordings.
- Use a persistent web service with enough RAM for TensorFlow + MediaPipe. A small CPU instance may have low inference FPS; tune capture resolution/rate or use a larger instance if required.
- This is a driver-assistance prototype, not a certified safety device. It can miss or incorrectly classify drowsiness. Drivers must not rely on it as the sole safety measure.

## Safety Disclaimer

OBSERA is an experimental driver-assistance prototype, not a certified automotive safety system or medical device.

It may miss signs of drowsiness or produce incorrect alerts. Always take appropriate breaks and stop driving when tired. Never rely on OBSERA as your sole safety measure.

## Author

**OBSERA — Real-Time Driver Drowsiness Monitor**

- GitHub: https://github.com/prateek2k5/OBSERA
- Live Demo: https://obsera-33jm.onrender.com/
