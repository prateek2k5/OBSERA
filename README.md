
# OBSERA 2.0 — Real-Time Driver Drowsiness Monitoring System

<p align="center">
  <strong>An AI-powered driver monitoring system that detects signs of drowsiness in real time using computer vision and machine learning.</strong>
</p>

<p align="center">
  <a href="https://obsera-33jm.onrender.com/">
    <img src="https://img.shields.io/badge/Live%20Demo-Visit%20OBSERA-16a34a?style=for-the-badge" alt="Live Demo">
  </a>
  <a href="https://github.com/prateek2k5/OBSERA">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/TensorFlow-ML-FF6F00?style=flat-square&logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/MediaPipe-Computer%20Vision-4285F4?style=flat-square&logo=google" alt="MediaPipe">
  <img src="https://img.shields.io/badge/Docker-Deployment-2496ED?style=flat-square&logo=docker" alt="Docker">
</p>

---

## Live Demo

**Deployed Application:** https://obsera-33jm.onrender.com/

OBSERA is accessible through a web browser. Open the application, allow camera permission, and select **Start Monitoring** to begin real-time monitoring.

---

## Overview

Driver fatigue and drowsiness are important road-safety concerns. OBSERA is designed to identify visual indicators of driver drowsiness through continuous webcam-based monitoring.

OBSERA 2.0 modernizes the original Streamlit application into a production-oriented web architecture using **FastAPI, browser-native camera capture, WebSockets, MediaPipe, and machine learning models**.

The system analyzes eye activity, mouth movement, and gaze-related signals to identify potential signs of fatigue and generate real-time visual and audio alerts.

The application also includes an initial **5-second personalized eye calibration** to establish an eye-related baseline for the individual user.

## Key Features

| Feature | Description |
|---|---|
| Real-Time Monitoring | Continuously analyzes webcam frames in the browser. |
| Personalized Calibration | Performs an initial 5-second eye analysis to establish a user-specific baseline. |
| Eye Closure Detection | Combines Eye Aspect Ratio (EAR) and CNN-based eye classification. |
| Yawn Detection | Uses facial landmarks, mouth features, and a trained SVM model. |
| Gaze Monitoring | Analyzes eye and face positioning for gaze-related indicators. |
| Smart Alert System | Generates visual warnings and audio alarms when configured conditions are reached. |
| Low-Latency Communication | Uses WebSockets for efficient camera frame transport. |
| Browser-Based Interface | Runs through a web browser without requiring a separate desktop application. |
| Docker Deployment | Includes container-based deployment configuration for Render. |

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Real-Time Communication | WebSockets |
| Computer Vision | OpenCV, MediaPipe |
| Eye Classification | TensorFlow, Keras |
| Yawn Classification | Scikit-learn, SVM |
| Facial Analysis | Facial Landmarks, EAR, MAR |
| Containerization | Docker |
| Cloud Deployment | Render |

---

## System Architecture

OBSERA follows a browser-to-backend inference architecture.

```mermaid
flowchart TD
    A[User opens OBSERA] --> B[Browser Camera]
    B --> C[5-Second Eye Calibration]
    C --> D[JPEG Frame Capture]
    D --> E[WebSocket Transport]
    E --> F[FastAPI Backend]
    F --> G[MediaPipe Face Landmarks]
    G --> H[Feature Extraction]
    H --> I[Eye CNN Model]
    H --> J[Yawn SVM Model]
    H --> K[Gaze Analysis]
    I --> L[Detection and Alert Logic]
    J --> L
    K --> L
    L --> M[Real-Time Dashboard]
    L --> N[Visual and Audio Alerts]
```

### Processing Pipeline

1. The user opens OBSERA and grants webcam access.
2. The browser captures video frames using `getUserMedia()`.
3. An initial 5-second calibration analyzes the user's eyes.
4. Frames are converted into JPEG images and transmitted over a WebSocket.
5. FastAPI receives frames and passes them to the inference pipeline.
6. MediaPipe extracts facial landmarks.
7. The pipeline calculates eye and mouth-related features.
8. The CNN, SVM, and gaze-related analysis contribute to monitoring.
9. Alert logic evaluates the detected signals.
10. The browser dashboard displays monitoring results and alerts.

---

## Project Structure

```text
OBSERA/
│
├── app/
│   ├── main.py
│   ├── pipeline.py
│   │
│   └── static/
│       ├── index.html
│       ├── style.css
│       └── app.js
│
├── models/
│   ├── eye_cnn_premade.h5
│   └── yawn_svm.joblib
│
├── requirements.txt
├── Dockerfile
├── render.yaml
└── README.md
```

---

## Machine Learning Models

OBSERA uses trained machine learning models alongside facial landmark analysis.

### 1. Eye Classification — CNN

**Model:** `eye_cnn_premade.h5`

The eye classification model analyzes image patches extracted from the user's eyes.

**Model characteristics:**
- Input shape: `(96, 96, 3)`
- Input format: RGB
- Output classes: Open and Closed
- Output interpretation: Closed-eye probability

The model is used alongside Eye Aspect Ratio (EAR) to improve eye-state analysis.

**Preprocessing compatibility:** The inference preprocessing must match the preprocessing used to train the actual saved model. For a model trained with MobileNetV2 preprocessing, the input normalization is:

```python
x = x / 127.5 - 1.0
```

For a model trained using division by 255, use:

```python
x = x / 255.0
```

The correct convention must be verified against the model's training pipeline.

### 2. Yawn Detection — SVM

**Model:** `yawn_svm.joblib`

The Yawn Detection module uses facial landmarks and mouth-related features to identify potential yawning behavior.

The runtime reproduces the feature schema defined in the supplied `train_mouth_svm.py` script.

**Feature compatibility includes:**
- 16-feature schema
- `FEATURE_ORDER`
- Rolling windows: 3, 5, and 10
- Sample standard deviation
- Feature deltas
- Squared MAR
- Mouth landmark indices: `13, 14, 308, 78`

The trained SVM can be loaded when its expected feature count is 16.

**Training-data limitation:**

The supplied training script sorts all `yawn` images and then all `no_yawn` images before calculating rolling features over the combined list.

These images may not represent chronological video sequences. Consequently, rolling features during training may not represent the same temporal behavior observed during live camera inference.

The runtime follows the training feature formula, but the SVM should be re-evaluated and ideally retrained using temporally ordered video clips or sequences before relying on its predictions.

### 3. Facial Landmark Analysis

MediaPipe is used to extract facial landmarks for:

- Eye Aspect Ratio (EAR)
- Mouth Aspect Ratio (MAR)
- Eye-region analysis
- Mouth movement analysis
- Face and gaze-related positioning

These features contribute to OBSERA's real-time monitoring and alert pipeline.

---

## Personalized Eye Calibration

OBSERA includes an initial **5-second personalized eye calibration**.

Instead of relying exclusively on a fixed eye measurement, the system analyzes the user's eye behavior during startup and establishes an individual baseline.

The calibration process is designed to:

- Analyze the user's eye appearance.
- Establish a personalized eye-related baseline.
- Check the quality of collected samples.
- Retry calibration when the collected samples are unsuitable.

This approach helps accommodate differences in eye appearance, camera positioning, and individual users.

Calibration improves adaptability but does not guarantee accurate detection in every environment.

---

## Real-Time Communication

OBSERA 2.0 uses WebSockets instead of repeatedly uploading images through traditional HTTP requests.

### Low-Latency Frame Transport

- The browser captures webcam frames.
- Frames are encoded as JPEG images.
- JPEG frames are transmitted over a WebSocket connection.
- The browser skips sending frames when its WebSocket send buffer is busy.
- The backend uses a one-frame latest-wins queue.

This design prevents an ever-growing frame backlog and helps the inference pipeline process recent frames rather than continuously processing stale frames.

### Browser Audio Alerts

OBSERA uses the Web Audio API to generate audio alarms.

Browsers restrict autoplay audio, so the user must interact with the application first. Clicking **Start Monitoring** initializes the audio system.

Visual alerts accompany the audio notifications.

---

## Installation and Local Setup

### Prerequisites

- Python 3.11
- Git
- Webcam
- Modern web browser
- Internet connection for initial dependency installation

### Step 1 — Clone the Repository

```bash
git clone https://github.com/prateek2k5/OBSERA.git
cd OBSERA
```

### Step 2 — Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Verify Model Files

Make sure the following files exist:

```text
models/
├── eye_cnn_premade.h5
└── yawn_svm.joblib
```

### Step 5 — Run the Application

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Step 6 — Open OBSERA

Navigate to:

http://127.0.0.1:8000

Allow webcam access and click **Start Monitoring**.

**Note:** If TensorFlow cannot load the eye model, the service can continue with EAR-based eye scoring, depending on the configured fallback behavior. Check the server logs for model-loading details.

---

## Docker Deployment

OBSERA includes a Dockerfile for containerized deployment.

### Build the Image

```bash
docker build -t obsera .
```

### Run the Container

```bash
docker run --rm -p 8000:8000 obsera
```

Open the application:

http://localhost:8000

---

## Deploying to Render

OBSERA is deployed on Render using Docker.

**Live URL:** https://obsera-33jm.onrender.com/

To deploy another instance:

1. Push the complete project to GitHub.
2. Ensure that the `models/` directory is included in the repository.
3. Open the [Render Dashboard](https://dashboard.render.com/).
4. Select **New + → Blueprint** if using `render.yaml`, or **New + → Web Service** for manual configuration.
5. Connect the GitHub repository.
6. Select Docker as the environment.
7. Set the Dockerfile path to `./Dockerfile`.
8. Deploy the service.
9. Open the generated HTTPS URL and grant camera permission.

### Deployment Requirements

- Include both trained model files in the Docker build context.
- Use a persistent web service that supports WebSocket connections.
- Ensure sufficient RAM for TensorFlow and MediaPipe.
- Use HTTPS for browser camera access in production.

**Note:** Small CPU instances may experience low inference FPS or memory limitations. A larger instance may be required for more reliable performance.

---

## Configuration

The following environment variables can be used to tune alert behavior:

| Environment Variable | Default | Description |
|---|---:|---|
| `EAR_THRESHOLD` | `0.21` | EAR below this value starts the eye-closure timer |
| `EYE_CLOSED_SECONDS` | `3` | Continuous seconds below the EAR threshold before an alert |
| `SCORE_THRESHOLD` | `60` | Score threshold for cumulative alerts |
| `SCORE_WINDOW_SECONDS` | `60` | Sliding score window |
| `HIGH_SCORE_SECONDS` | `10` | Time above the score threshold within the window |
| `ALARM_COOLDOWN_SECONDS` | `15` | Minimum time between alerts |
| `MODEL_DIR` | `./models` | Directory containing trained models |

---

## Important Operational Notes

- Camera access requires HTTPS in production. Browsers treat `localhost` as a secure context.
- The user must interact with the page before browser audio can play. Pressing Start Monitoring initializes audio.
- The service processes frames in memory and does not save camera images or recordings.
- TensorFlow and MediaPipe require sufficient CPU and RAM resources.
- Small deployment instances may have low inference FPS. Capture resolution and frame rate can be tuned where supported.
- The application requires a persistent service with WebSocket support.
- Model predictions may vary with lighting, camera quality, face positioning, and individual differences.

---

## Safety Disclaimer

OBSERA is an experimental driver-assistance prototype. It is not a certified automotive safety system or a medical device.

The system may miss signs of drowsiness or incorrectly classify a user's behavior. It must not be used as the sole safety measure while driving.

Drivers should always follow safe driving practices, take appropriate breaks, and stop driving when tired.

---

## Future Scope

Potential areas for further development include:

- Improved model generalization across different users.
- More robust temporal drowsiness analysis.
- Improved performance under varying lighting conditions.
- Expanded testing with diverse real-world datasets.
- Inference performance optimization for resource-constrained devices.

---

## Author & Project Links

**Project:** OBSERA 2.0 — Real-Time Driver Drowsiness Monitor

**GitHub Repository:** https://github.com/prateek2k5/OBSERA

**Live Application:** https://obsera-33jm.onrender.com/

---

<p align="center">
  <strong>OBSERA — Making Driver Monitoring Smarter with AI.</strong>
</p>
