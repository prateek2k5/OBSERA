const video = document.getElementById("video");
const canvas = document.getElementById("capture");
const ctx = canvas.getContext("2d", { alpha: false });
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const placeholder = document.getElementById("placeholder");
const alertOverlay = document.getElementById("alertOverlay");
const socketState = document.getElementById("connectionText");
const connectionDot = document.getElementById("connectionDot");
let stream = null, socket = null, sendTimer = null, audioContext = null;
let alarmTimer = null, lastAlertAt = 0, monitoring = false;
let calibrationPanel = null;
let lastCalibrationReason = "";

function ensureCalibrationPanel() {
  if (calibrationPanel) return calibrationPanel;
  calibrationPanel = document.createElement("div");
  calibrationPanel.id = "calibrationPanel";
  calibrationPanel.style.cssText = "display:none;margin:12px 0;padding:14px 16px;border:1px solid rgba(101,227,209,.35);border-radius:12px;background:rgba(101,227,209,.07);color:inherit;font-size:14px;line-height:1.5;";
  const hint = document.getElementById("hint");
  if (hint && hint.parentElement) hint.parentElement.insertBefore(calibrationPanel, hint.nextSibling);
  return calibrationPanel;
}
function showCalibration(data) {
  const panel = ensureCalibrationPanel();
  const status = data.status;
  if (status === "CALIBRATING") {
    const remaining = data.calibration_remaining == null ? 5 : Number(data.calibration_remaining);
    const done = Math.max(0, Math.min(100, ((5 - remaining) / 5) * 100));
    panel.style.display = "block";
    const reasonText = lastCalibrationReason
      ? `<div style="margin:5px 0 8px;color:#f4c66a">${lastCalibrationReason}</div>`
      : "";
    panel.innerHTML = `${reasonText}<strong>Personal eye calibration</strong><div style="margin:7px 0 5px;height:7px;border-radius:8px;background:rgba(128,128,128,.25);overflow:hidden"><div style="height:100%;width:${done}%;background:#65e3d1;transition:width .15s"></div></div><span>Keep your face centered and eyes naturally open · ${Math.ceil(remaining)}s</span>`;
    setText("hint", lastCalibrationReason ? "Fix the issue above. Calibration will retry automatically." : "Calibrating your eyes. Please look naturally at the camera.");
  } else if (status === "CALIBRATION_RETRY") {
    lastCalibrationReason = data.calibration_reason || "Calibration quality was insufficient.";
    panel.style.display = "block";
    panel.innerHTML = `<strong>Calibration needs another try</strong><div style="margin:5px 0 10px">${lastCalibrationReason}</div><button type="button" id="calibrationRetryBtn" style="border:0;border-radius:8px;padding:9px 14px;background:#65e3d1;color:#102321;font-weight:700;cursor:pointer">Retry calibration</button>`;
    document.getElementById("calibrationRetryBtn").addEventListener("click", () => {
      stop();
      start();
    }, { once: true });
    setText("hint", "Please correct the issue and retry calibration.");
  } else if (data.calibrated) {
    panel.style.display = "block";
    panel.innerHTML = "<strong style='color:#65e3d1'>Eye calibration complete</strong><div>Your personal eye baseline is active.</div>";
    setText("hint", "Personal eye calibration complete · live analysis active");
  } else if (status === "NO FACE") {
    panel.style.display = "block";
    panel.textContent = "Face not detected. Center your face in the camera to begin or continue calibration.";
  }
}

function setText(id, value) { document.getElementById(id).textContent = value; }
function setConnection(on) {
  connectionDot.classList.toggle("on", on);
  socketState.textContent = on ? "AI ENGINE CONNECTED" : "SYSTEM OFFLINE";
}
function setStatus(status, score) {
  const el = document.getElementById("statusValue");
  el.textContent = status || "ANALYSING";
  el.className = "status-value " + (status === "DROWSY" ? "drowsy" : status === "WARNING" ? "warning" : "");
  if (status === "CALIBRATING") el.textContent = "CALIBRATING";
  if (status === "CALIBRATION_RETRY") el.textContent = "RETRY SETUP";
  document.getElementById("statusIndicator").style.background = status === "DROWSY" ? "#ff5d6c" : status === "WARNING" ? "#f4c66a" : "#65e3d1";
  setText("statusDescription", status === "DROWSY" ? "High drowsiness risk detected. Stop and rest." : status === "WARNING" ? "Signs of fatigue detected. Stay cautious." : status === "NO FACE" ? "No face detected. Adjust your camera." : status === "CALIBRATING" ? "Learning your normal eye baseline." : status === "CALIBRATION_RETRY" ? "Calibration data was not reliable. Please retry." : "No immediate signs of drowsiness.");
  const bar = document.getElementById("scoreBar");
  bar.style.width = `${Math.max(0, Math.min(100, score || 0))}%`;
  bar.style.background = score >= 60 ? "#ff5d6c" : score >= 35 ? "#f4c66a" : "#65e3d1";
  setText("scoreValue", `${Math.round(score || 0)}/100`);
}
function initAudio() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  if (!audioContext) audioContext = new AudioCtx();
  if (audioContext.state === "suspended") audioContext.resume();
}
function beep() {
  if (!audioContext || audioContext.state !== "running") return;
  [0, 0.22, 0.44].forEach((delay, i) => {
    const osc = audioContext.createOscillator();
    const gain = audioContext.createGain();
    osc.type = "square"; osc.frequency.value = i === 1 ? 880 : 1180;
    gain.gain.setValueAtTime(0.0001, audioContext.currentTime + delay);
    gain.gain.exponentialRampToValueAtTime(0.14, audioContext.currentTime + delay + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, audioContext.currentTime + delay + 0.16);
    osc.connect(gain); gain.connect(audioContext.destination);
    osc.start(audioContext.currentTime + delay); osc.stop(audioContext.currentTime + delay + 0.18);
  });
}
function triggerAlarm() {
  const now = Date.now();
  if (now - lastAlertAt < 12000) return;
  lastAlertAt = now;
  alertOverlay.classList.add("show");
  beep();
  if (alarmTimer) clearInterval(alarmTimer);
  alarmTimer = setInterval(beep, 1300);
  setTimeout(() => {
    alertOverlay.classList.remove("show");
    if (alarmTimer) clearInterval(alarmTimer);
    alarmTimer = null;
  }, 12000);
}
function renderMetrics(data) {
  showCalibration(data);
  setStatus(data.status, data.score);
  setText("ear", data.ear == null ? "—" : Number(data.ear).toFixed(3));
  setText("mar", data.mar == null ? "—" : Number(data.mar).toFixed(3));
  setText("eyeProb", data.eye_probability == null ? "—" : Number(data.eye_probability).toFixed(2));
  setText("yawnProb", data.yawn_probability == null ? "—" : Number(data.yawn_probability).toFixed(2));
  setText("gaze", data.gaze || "—");
  setText("face", data.face_detected ? "DETECTED" : "NOT FOUND");
  if (data.alert && data.calibrated) triggerAlarm();
}
function sendFrame() {
  if (!socket || socket.readyState !== WebSocket.OPEN || !video.videoWidth) return;
  // Never queue frames in the browser: drop this capture if the network is busy.
  if (socket.bufferedAmount > 350000) return;
  canvas.width = Math.min(video.videoWidth, 640);
  canvas.height = Math.round(canvas.width * video.videoHeight / video.videoWidth);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(blob => {
    if (blob && socket && socket.readyState === WebSocket.OPEN && socket.bufferedAmount < 350000) {
      blob.arrayBuffer().then(buf => {
        if (socket && socket.readyState === WebSocket.OPEN) socket.send(buf);
      });
    }
  }, "image/jpeg", 0.72);
}
async function start() {
  startBtn.disabled = true;
  setText("hint", "Requesting camera permission…");
  try {
    initAudio(); // User gesture unlocks browser audio playback.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 12, max: 15 } }
    });
    video.srcObject = stream;
    await video.play();
    placeholder.style.display = "none";
    setText("resolution", `${video.videoWidth} × ${video.videoHeight}`);
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(`${protocol}//${location.host}/ws/monitor`);
    socket.binaryType = "arraybuffer";
    socket.onopen = () => {
      monitoring = true; setConnection(true);
      document.getElementById("cameraState").textContent = "CAMERA LIVE";
      document.getElementById("cameraState").classList.add("on");
      stopBtn.disabled = false;
      setText("hint", "Live analysis active · audio enabled");
      sendTimer = setInterval(sendFrame, 125);
    };
    socket.onmessage = event => {
      const data = JSON.parse(event.data);
      if (data.type === "metrics") renderMetrics(data);
      if (data.type === "error") setText("hint", data.message);
    };
    socket.onerror = () => setText("hint", "Connection error. Check server logs and retry.");
    socket.onclose = () => { setConnection(false); if (monitoring) stop(); };
  } catch (err) {
    console.error(err);
    setText("hint", err.name === "NotAllowedError" ? "Camera permission was denied. Allow access and retry." : `Unable to start: ${err.message}`);
    startBtn.disabled = false;
    stop();
  }
}
function stop() {
  monitoring = false;
  if (sendTimer) clearInterval(sendTimer);
  sendTimer = null;
  if (socket) { const old = socket; socket = null; if (old.readyState < 2) old.close(); }
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null; video.srcObject = null;
  placeholder.style.display = "flex";
  startBtn.disabled = false; stopBtn.disabled = true;
  document.getElementById("cameraState").textContent = "CAMERA OFF";
  document.getElementById("cameraState").classList.remove("on");
  setConnection(false); setText("hint", "Monitoring stopped");
  if (alarmTimer) clearInterval(alarmTimer);
  alarmTimer = null; alertOverlay.classList.remove("show");
  setStatus("STANDBY", 0);
  if (calibrationPanel) calibrationPanel.style.display = "none";
  lastCalibrationReason = "";
}
startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", stop);
window.addEventListener("beforeunload", stop);
