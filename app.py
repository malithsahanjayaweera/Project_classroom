import os
import time
import json
import base64
import cv2
import html
import threading
import datetime
from flask import Flask, render_template_string, jsonify, request, Response
import numpy as np
import onnxruntime as ort

app = Flask(__name__)

# Directory for uploaded media
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Allowed media extensions
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv', 'jpg', 'jpeg', 'png', 'bmp', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------
# 1. LOAD LABELS & ONNX MODEL (AZURE CUSTOM VISION)
# ---------------------------------------------------------
labels = []
if os.path.exists("labels.txt"):
    with open("labels.txt", "r", encoding="utf-8") as f:
        # Sanitize HTML entities (e.g. &gt; -> >, &lt; -> <)
        labels = [html.unescape(line.strip()) for line in f.readlines() if line.strip()]

# Default fallbacks if labels.txt is empty
if not labels:
    labels = ["High(>10)", "Low(0-2)", "Medium(3-9)", "Servent"]

# Load ONNX model
model_path = "model.onnx"
session = ort.InferenceSession(model_path)
input_meta = session.get_inputs()[0]
output_meta = session.get_outputs()

print("=" * 65)
print(f"[AZURE CV EDGE AI] Model Loaded Successfully: {model_path}")
print(f"[AZURE CV EDGE AI] Input Name  : {input_meta.name}")
print(f"[AZURE CV EDGE AI] Input Shape : {input_meta.shape}")
print(f"[AZURE CV EDGE AI] Output Nodes: {[out.name for out in output_meta]}")
print(f"[AZURE CV EDGE AI] Loaded Labels: {labels}")
print("=" * 65)


# ---------------------------------------------------------
# 2. DEFAULT MEDIA SOURCE INITIALIZATION (NO WEBCAM REQUIRED)
# ---------------------------------------------------------
default_demo_file = "demo_classroom.mp4"
if os.path.exists(default_demo_file):
    initial_source_type = "file"
    initial_source_path = os.path.abspath(default_demo_file)
else:
    initial_source_type = "synthetic"
    initial_source_path = 0


# ---------------------------------------------------------
# 3. GLOBAL STATE & THREAD MANAGEMENT
# ---------------------------------------------------------
state_lock = threading.Lock()

system_state = {
    "occupancy": "LOW (0-2)",
    "raw_label": "Low(0-2)",
    "ac_state": "OFF",
    "temp": "--",
    "mode_tag": "ECO STANDBY",
    "confidence": 0.0,
    "fps": 0.0,
    "latency_ms": 0.0,
    "ac_running_seconds": 0.0,
    "class_probs": {lbl: 0.0 for lbl in labels},
    "source_type": initial_source_type,
    "source_path": initial_source_path,
    "last_update": time.time(),
    "logs": [
        {"time": datetime.datetime.now().strftime("%H:%M:%S"), "text": "Video Control Center initialized. Default video source loaded.", "type": "info"}
    ]
}

current_frame_bytes = None
last_log_state = None


def add_log(text, log_type="info"):
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    with state_lock:
        system_state["logs"].append({"time": timestamp, "text": text, "type": log_type})
        if len(system_state["logs"]) > 100:
            system_state["logs"].pop(0)


# ---------------------------------------------------------
# 4. AZURE CUSTOM VISION PREPROCESSING & INFERENCE
# ---------------------------------------------------------
def run_onnx_inference(frame):
    """
    Executes Azure Custom Vision ONNX inference with support for ZipMap,
    String Array, and Logits output tensors.
    """
    start_time = time.time()
    
    # Target resolution detection
    h, w = 224, 224
    if len(input_meta.shape) == 4:
        if input_meta.shape[1] == 3:
            h, w = input_meta.shape[2], input_meta.shape[3]
        elif input_meta.shape[3] == 3:
            h, w = input_meta.shape[1], input_meta.shape[2]

    # Preprocess: Resize & Normalization to RGB NCHW
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(frame_rgb, (w, h))
    img_float = resized.astype(np.float32)

    if len(input_meta.shape) == 4 and input_meta.shape[1] == 3:
        img_float = img_float.transpose(2, 0, 1)

    input_data = np.expand_dims(img_float, axis=0)

    # Model Run
    outputs = session.run(None, {input_meta.name: input_data})
    latency_ms = round((time.time() - start_time) * 1000, 2)

    raw_predicted_label = "UNKNOWN"
    confidence_score = 0.0
    class_probs = {html.unescape(l): 0.0 for l in labels}

    # Parse Outputs (ZipMap, String Array, or Numeric Tensor)
    for out in outputs:
        # Case A: ZipMap sequence of dicts
        if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
            prob_dict = out[0]
            clean_dict = {html.unescape(k): float(v) for k, v in prob_dict.items()}
            top_key = max(clean_dict, key=clean_dict.get)
            raw_predicted_label = top_key
            prob_val = clean_dict[top_key]
            confidence_score = round(prob_val * 100 if prob_val <= 1.0 else prob_val, 1)
            
            for k, v in clean_dict.items():
                class_probs[k] = round(v * 100 if v <= 1.0 else v, 1)
            break

        # Case B: String Array tensor
        elif isinstance(out, np.ndarray) and out.dtype.kind in ["U", "S", "O"]:
            raw_predicted_label = html.unescape(str(out.flatten()[0]))

        # Case C: Numeric Logits tensor
        elif isinstance(out, np.ndarray) and np.issubdtype(out.dtype, np.number):
            flat = out.flatten()
            exp_scores = np.exp(flat - np.max(flat))
            softmax_probs = exp_scores / np.sum(exp_scores)
            top_idx = int(np.argmax(flat))
            
            if labels and top_idx < len(labels):
                raw_predicted_label = labels[top_idx]
            else:
                raw_predicted_label = f"CLASS_{top_idx}"

            confidence_score = round(float(softmax_probs[top_idx]) * 100, 1)
            for idx, lbl in enumerate(labels):
                if idx < len(softmax_probs):
                    class_probs[lbl] = round(float(softmax_probs[idx]) * 100, 1)
            break

    raw_predicted_label = html.unescape(raw_predicted_label)
    lbl_upper = raw_predicted_label.upper()

    # Smart Classroom Automation Rules
    if "HIGH" in lbl_upper or ">10" in lbl_upper:
        occupancy = "HIGH (>10)"
        ac_state = "ON"
        temp = "20°C"
        mode_tag = "TURBO COOLING"
    elif "LOW" in lbl_upper or "0-2" in lbl_upper:
        occupancy = "LOW (0-2)"
        ac_state = "OFF"
        temp = "--"
        mode_tag = "ECO STANDBY"
    elif "SERVENT" in lbl_upper or "SERVANT" in lbl_upper:
        occupancy = "LOW (Servant)"
        ac_state = "OFF"
        temp = "--"
        mode_tag = "STAFF PRESENT"
    elif "MEDIUM" in lbl_upper or "3-9" in lbl_upper:
        occupancy = "MEDIUM (3-9)"
        ac_state = "ON"
        temp = "24°C"
        mode_tag = "BALANCED COOLING"
    else:
        occupancy = raw_predicted_label
        ac_state = "ON"
        temp = "24°C"
        mode_tag = "AUTO MODE"

    return {
        "raw_label": raw_predicted_label,
        "occupancy": occupancy,
        "ac_state": ac_state,
        "temp": temp,
        "mode_tag": mode_tag,
        "confidence": confidence_score,
        "latency_ms": latency_ms,
        "class_probs": class_probs
    }


# ---------------------------------------------------------
# 5. BACKGROUND STREAM WORKER THREAD (VIDEO REWIND / LOOPING)
# ---------------------------------------------------------
def generate_synthetic_frame(text_info):
    """Fallback frame generator if video file is missing."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    for y in range(0, 480, 40):
        cv2.line(img, (0, y), (640, y), (20, 30, 45), 1)
    for x in range(0, 640, 40):
        cv2.line(img, (x, 0), (x, 480), (20, 30, 45), 1)

    t = time.time()
    radius = int(60 + 10 * np.sin(t * 3))
    cv2.circle(img, (320, 210), radius, (254, 242, 0), 2)
    cv2.circle(img, (320, 210), 12, (254, 242, 0), -1)

    cv2.putText(img, "SMART CLASSROOM EDGE AI VIDEO DEMO", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 242, 254), 2)
    cv2.putText(img, f"STATUS: {text_info}", (40, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (16, 185, 129), 2)
    cv2.putText(img, f"TIME: {datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}", (40, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1)
    return img


def stream_worker():
    global current_frame_bytes, last_log_state
    
    cap = None
    last_source_key = None
    frame_count = 0
    fps_start_time = time.time()
    last_ac_tick = time.time()

    while True:
        try:
            with state_lock:
                src_type = system_state["source_type"]
                src_path = system_state["source_path"]

            current_source_key = (src_type, str(src_path))
            if current_source_key != last_source_key:
                if cap is not None:
                    cap.release()
                    cap = None
                last_source_key = current_source_key

            frame = None

            # 1. Handle Image File input directly
            if src_type == "file" and isinstance(src_path, str) and src_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                if os.path.exists(src_path):
                    frame = cv2.imread(src_path)

            # 2. Handle Video File / Stream input
            elif src_type != "synthetic":
                if cap is None or not cap.isOpened():
                    cap = cv2.VideoCapture(src_path)
                    if not cap.isOpened():
                        add_log(f"Unable to open video source: {src_path}. Using Synthetic Stream.", "warning")
                        with state_lock:
                            system_state["source_type"] = "synthetic"
                        cap = None

                if cap is not None and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        # Seamlessly loop/rewind video on EOF
                        if isinstance(src_path, str) and os.path.exists(src_path):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, frame = cap.read()
                        if not ret:
                            frame = None

            if frame is None:
                frame = generate_synthetic_frame(system_state["occupancy"])

            # Run ONNX inference
            res = run_onnx_inference(frame)
            
            # FPS Calculation
            frame_count += 1
            now = time.time()
            elapsed = now - fps_start_time
            current_fps = round(frame_count / elapsed, 1) if elapsed > 1.0 else system_state["fps"]
            if elapsed > 2.0:
                fps_start_time = now
                frame_count = 0

            # AC Active Time Accumulator
            dt = now - last_ac_tick
            last_ac_tick = now
            
            with state_lock:
                system_state["occupancy"] = res["occupancy"]
                system_state["raw_label"] = res["raw_label"]
                system_state["ac_state"] = res["ac_state"]
                system_state["temp"] = res["temp"]
                system_state["mode_tag"] = res["mode_tag"]
                system_state["confidence"] = res["confidence"]
                system_state["latency_ms"] = res["latency_ms"]
                system_state["class_probs"] = res["class_probs"]
                system_state["fps"] = current_fps if current_fps > 0 else 28.5
                system_state["last_update"] = now

                if res["ac_state"] == "ON":
                    system_state["ac_running_seconds"] += dt

            # Log State Changes
            current_state_key = f"{res['occupancy']}_{res['ac_state']}_{res['temp']}"
            if current_state_key != last_log_state:
                log_msg = f"Detected {res['occupancy']} ({res['confidence']}%) -> AC switched {res['ac_state']} [{res['temp']}]"
                log_type = "danger" if "HIGH" in res['occupancy'] else ("warning" if "MEDIUM" in res['occupancy'] else "success")
                add_log(log_msg, log_type)
                last_log_state = current_state_key

            # Draw HUD overlay on frame for stream
            overlay_frame = frame.copy()
            cv2.rectangle(overlay_frame, (10, 10), (350, 70), (10, 15, 25), -1)
            cv2.rectangle(overlay_frame, (10, 10), (350, 70), (0, 242, 254), 1)
            cv2.putText(overlay_frame, f"AI: {res['occupancy']}", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(overlay_frame, f"AC: {res['ac_state']} ({res['temp']}) | CONF: {res['confidence']}%", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 242, 254), 1)

            # Encode to JPEG
            _, buffer = cv2.imencode('.jpg', overlay_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            current_frame_bytes = buffer.tobytes()

            time.sleep(0.03)  # ~30 FPS

        except Exception as e:
            print(f"[STREAM WORKER ERROR]: {e}")
            time.sleep(0.1)


# Start background worker thread
worker_thread = threading.Thread(target=stream_worker, daemon=True)
worker_thread.start()


# ---------------------------------------------------------
# 6. FRONTEND DASHBOARD HTML TEMPLATE WITH VIDEO CONTROLS
# ---------------------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Classroom Edge AI - Video Control Center</title>
    
    <!-- Google Fonts -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    
    <!-- FontAwesome Icons -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">

    <style>
        :root {
            --bg-dark: #0a0e17;
            --panel-bg: rgba(13, 19, 32, 0.75);
            --panel-border: rgba(255, 255, 255, 0.08);
            --neon-cyan: #00f2fe;
            --neon-purple: #7928ca;
            --neon-indigo: #8b5cf6;
            --neon-emerald: #10b981;
            --neon-red: #ef4444;
            --neon-amber: #f59e0b;
            --text-main: #f1f5f9;
            --text-muted: #94a3b8;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        body {
            background-color: var(--bg-dark);
            background-image: 
                radial-gradient(at 0% 0%, rgba(0, 242, 254, 0.08) 0px, transparent 50%),
                radial-gradient(at 100% 0%, rgba(121, 40, 202, 0.12) 0px, transparent 50%),
                radial-gradient(at 50% 100%, rgba(16, 185, 129, 0.06) 0px, transparent 50%);
            color: var(--text-main);
            min-height: 100vh;
            padding: 24px;
            overflow-x: hidden;
        }

        body::before {
            content: "";
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background-size: 40px 40px;
            background-image: 
                linear-gradient(to right, rgba(255, 255, 255, 0.02) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(255, 255, 255, 0.02) 1px, transparent 1px);
            pointer-events: none;
            z-index: 0;
        }

        .app-container {
            max-width: 1440px;
            margin: 0 auto;
            position: relative;
            z-index: 1;
        }

        /* ---------------- HEADER ---------------- */
        .navbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 18px 28px;
            background: var(--panel-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--panel-border);
            border-radius: 20px;
            margin-bottom: 24px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        }

        .brand-section {
            display: flex;
            align-items: center;
            gap: 16px;
        }

        .brand-icon {
            width: 48px;
            height: 48px;
            background: linear-gradient(135deg, rgba(0, 242, 254, 0.2), rgba(121, 40, 202, 0.3));
            border: 1px solid var(--neon-cyan);
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 22px;
            color: var(--neon-cyan);
            box-shadow: 0 0 15px rgba(0, 242, 254, 0.3);
        }

        .brand-title h1 {
            font-size: 20px;
            font-weight: 800;
            letter-spacing: 1px;
            background: linear-gradient(90deg, #ffffff, #00f2fe);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-transform: uppercase;
        }

        .brand-subtitle {
            font-size: 12px;
            color: var(--text-muted);
            display: flex;
            align-items: center;
            gap: 8px;
            margin-top: 2px;
        }

        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
            background: rgba(16, 185, 129, 0.15);
            border: 1px solid rgba(16, 185, 129, 0.4);
            color: var(--neon-emerald);
            box-shadow: 0 0 10px rgba(16, 185, 129, 0.2);
        }

        .pulse-dot {
            width: 8px;
            height: 8px;
            background-color: var(--neon-emerald);
            border-radius: 50%;
            animation: pulse-glow 1.5s infinite;
        }

        @keyframes pulse-glow {
            0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
            70% { transform: scale(1.1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
            100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
        }

        .header-metrics {
            display: flex;
            align-items: center;
            gap: 16px;
        }

        .metric-pill {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--panel-border);
            padding: 8px 16px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 13px;
        }

        .metric-pill i { color: var(--neon-cyan); }

        .metric-val {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: #ffffff;
        }

        .clock-widget {
            font-family: 'JetBrains Mono', monospace;
            font-size: 14px;
            color: var(--neon-cyan);
            background: rgba(0, 242, 254, 0.05);
            border: 1px solid rgba(0, 242, 254, 0.2);
            padding: 8px 16px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* ---------------- DASHBOARD GRID ---------------- */
        .dashboard-grid {
            display: grid;
            grid-template-columns: 1.35fr 1fr;
            gap: 24px;
            margin-bottom: 24px;
        }

        /* ---------------- GLASS CARDS ---------------- */
        .glass-card {
            background: var(--panel-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--panel-border);
            border-radius: 20px;
            padding: 24px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .glass-card:hover {
            border-color: rgba(0, 242, 254, 0.25);
            box-shadow: 0 12px 35px -10px rgba(0, 242, 254, 0.2);
        }

        /* ---------------- VIDEO PLAYER CONTAINER ---------------- */
        .video-card {
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .video-container-wrapper {
            position: relative;
            width: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
            overflow: hidden;
            border-radius: 16px;
        }

        .video-container {
            position: relative;
            width: 100%;
            height: 380px;
            background: #03050a;
            border-radius: 16px;
            overflow: hidden;
            border: 1px solid rgba(0, 242, 254, 0.2);
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .video-container.neon-glow-active {
            border-color: var(--neon-cyan);
            box-shadow: inset 0 0 30px rgba(0, 0, 0, 0.8), 0 0 30px rgba(0, 242, 254, 0.4);
        }

        .video-stream {
            width: 100%;
            height: 100%;
            object-fit: contain;
            transition: transform 0.2s ease, object-fit 0.2s ease;
            transform-origin: center center;
        }

        .stream-overlay-badge {
            position: absolute;
            top: 14px;
            left: 14px;
            background: rgba(6, 9, 19, 0.8);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(0, 242, 254, 0.3);
            padding: 6px 14px;
            border-radius: 30px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
            color: var(--neon-cyan);
            display: flex;
            align-items: center;
            gap: 8px;
            z-index: 10;
        }

        .rec-dot {
            width: 8px;
            height: 8px;
            background: var(--neon-red);
            border-radius: 50%;
            animation: pulse-red 1s infinite;
        }

        @keyframes pulse-red { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }

        /* VIDEO ADJUSTMENT / CONTROL TOOLS */
        .video-controls-panel {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid var(--panel-border);
            border-radius: 14px;
            padding: 14px;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }

        .ctrl-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
        }

        .ctrl-label {
            font-size: 12px;
            font-weight: 700;
            color: var(--text-muted);
            display: flex;
            align-items: center;
            gap: 8px;
            min-width: 110px;
        }

        .ctrl-label i { color: var(--neon-cyan); }

        .btn-group-toggle {
            display: flex;
            gap: 6px;
            background: rgba(0, 0, 0, 0.3);
            padding: 3px;
            border-radius: 10px;
            border: 1px solid var(--panel-border);
        }

        .btn-ctrl {
            background: transparent;
            border: none;
            color: var(--text-muted);
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 11px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.2s;
        }

        .btn-ctrl.active, .btn-ctrl:hover {
            background: rgba(0, 242, 254, 0.18);
            color: var(--neon-cyan);
            box-shadow: 0 0 10px rgba(0, 242, 254, 0.2);
        }

        .zoom-slider-container {
            display: flex;
            align-items: center;
            gap: 10px;
            flex: 1;
            max-width: 260px;
        }

        .zoom-slider-container input[type="range"] {
            flex: 1;
            accent-color: var(--neon-cyan);
            cursor: pointer;
        }

        /* UPLOAD PANEL */
        .upload-panel {
            background: rgba(255, 255, 255, 0.02);
            border: 2px dashed rgba(0, 242, 254, 0.3);
            border-radius: 16px;
            padding: 16px;
            text-align: center;
            transition: all 0.3s;
        }

        .upload-panel.dragover {
            background: rgba(0, 242, 254, 0.08);
            border-color: var(--neon-cyan);
        }

        .upload-content {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
        }

        .upload-info {
            display: flex;
            align-items: center;
            gap: 12px;
            text-align: left;
        }

        .upload-icon {
            font-size: 24px;
            color: var(--neon-cyan);
        }

        .upload-text {
            font-size: 13px;
            color: var(--text-main);
            font-weight: 700;
        }

        .upload-subtext {
            font-size: 11px;
            color: var(--text-muted);
        }

        .btn-upload {
            background: linear-gradient(135deg, rgba(0, 242, 254, 0.25), rgba(121, 40, 202, 0.35));
            border: 1px solid var(--neon-cyan);
            color: #ffffff;
            padding: 10px 20px;
            border-radius: 10px;
            font-size: 12px;
            font-weight: 700;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 8px;
            transition: all 0.2s;
            box-shadow: 0 0 15px rgba(0, 242, 254, 0.2);
        }

        .btn-upload:hover {
            transform: translateY(-1px);
            box-shadow: 0 0 20px rgba(0, 242, 254, 0.4);
        }

        #file-input { display: none; }

        /* ---------------- STATS GRID (RIGHT SIDE) ---------------- */
        .stats-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }

        .stat-card {
            position: relative;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-height: 180px;
        }

        .stat-card::before {
            content: "";
            position: absolute;
            top: 0; left: 0;
            width: 4px; height: 100%;
            background: var(--card-accent, var(--neon-cyan));
            border-radius: 4px;
        }

        .stat-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
        }

        .stat-title {
            font-size: 12px;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.8px;
        }

        .stat-icon {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--panel-border);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 16px;
            color: var(--card-accent, var(--neon-cyan));
        }

        .stat-value {
            font-size: 26px;
            font-weight: 800;
            margin: 12px 0 6px 0;
            color: #ffffff;
            letter-spacing: -0.5px;
        }

        .stat-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 8px;
            font-size: 11px;
            font-weight: 700;
            width: fit-content;
        }

        /* Dynamic Theme Colors */
        .theme-high { --card-accent: var(--neon-red); }
        .theme-medium { --card-accent: var(--neon-amber); }
        .theme-low { --card-accent: var(--neon-emerald); }
        .theme-servant { --card-accent: var(--neon-cyan); }

        .bg-red-glow { background: rgba(239, 68, 68, 0.15); border: 1px solid rgba(239, 68, 68, 0.4); color: var(--neon-red); }
        .bg-amber-glow { background: rgba(245, 158, 11, 0.15); border: 1px solid rgba(245, 158, 11, 0.4); color: var(--neon-amber); }
        .bg-emerald-glow { background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.4); color: var(--neon-emerald); }
        .bg-cyan-glow { background: rgba(0, 242, 254, 0.15); border: 1px solid rgba(0, 242, 254, 0.4); color: var(--neon-cyan); }

        .progress-bar-bg {
            width: 100%;
            height: 8px;
            background: rgba(255, 255, 255, 0.08);
            border-radius: 4px;
            overflow: hidden;
            margin-top: 10px;
        }

        .progress-bar-fill {
            height: 100%;
            width: 0%;
            background: linear-gradient(90deg, var(--neon-cyan), var(--neon-purple));
            border-radius: 4px;
            transition: width 0.4s ease;
            box-shadow: 0 0 10px var(--neon-cyan);
        }

        /* ---------------- BOTTOM TERMINAL / ACTIVITY LOG ---------------- */
        .terminal-card { margin-top: 8px; }

        .terminal-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 14px;
        }

        .terminal-title {
            font-size: 14px;
            font-weight: 700;
            letter-spacing: 0.5px;
            display: flex;
            align-items: center;
            gap: 10px;
            color: var(--neon-cyan);
        }

        .btn-action {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--panel-border);
            color: var(--text-muted);
            padding: 5px 12px;
            border-radius: 8px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
        }

        .btn-action:hover { background: rgba(255, 255, 255, 0.1); color: #ffffff; }

        .terminal-box {
            background: #030611;
            border: 1px solid rgba(0, 242, 254, 0.15);
            border-radius: 12px;
            padding: 16px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            line-height: 1.7;
            height: 160px;
            overflow-y: auto;
            box-shadow: inset 0 2px 15px rgba(0,0,0,0.8);
        }

        .log-entry { display: flex; gap: 12px; margin-bottom: 4px; }
        .log-time { color: var(--text-muted); opacity: 0.7; }
        .log-info { color: #38bdf8; }
        .log-success { color: var(--neon-emerald); }
        .log-warning { color: var(--neon-amber); }
        .log-danger { color: var(--neon-red); }

        @media (max-width: 1024px) { .dashboard-grid { grid-template-columns: 1fr; } }
        @media (max-width: 640px) {
            .stats-grid { grid-template-columns: 1fr; }
            .navbar { flex-direction: column; gap: 14px; text-align: center; }
            .upload-content { flex-direction: column; text-align: center; }
        }
    </style>
</head>
<body>
    <div class="app-container">
        
        <!-- HEADER / NAVIGATION BAR -->
        <header class="navbar">
            <div class="brand-section">
                <div class="brand-icon">
                    <i class="fa-solid fa-film"></i>
                </div>
                <div class="brand-title">
                    <h1>Smart Classroom Edge AI - Video Control Center</h1>
                    <div class="brand-subtitle">
                        <span>Azure Custom Vision ONNX Inference Engine</span>
                        <span class="status-badge"><span class="pulse-dot"></span> STREAM ONLINE</span>
                    </div>
                </div>
            </div>

            <div class="header-metrics">
                <div class="metric-pill">
                    <i class="fa-solid fa-bolt"></i>
                    <span>FPS: <span id="fps-val" class="metric-val">--</span></span>
                </div>
                <div class="metric-pill">
                    <i class="fa-solid fa-gauge-high"></i>
                    <span>LATENCY: <span id="latency-val" class="metric-val">-- ms</span></span>
                </div>
                <div class="clock-widget">
                    <i class="fa-regular fa-clock"></i>
                    <span id="clock-display">00:00:00 AM</span>
                </div>
            </div>
        </header>

        <!-- MAIN DASHBOARD GRID -->
        <main class="dashboard-grid">
            
            <!-- LEFT COLUMN: VIDEO FEED & ADJUSTMENT CONTROLS -->
            <section class="glass-card video-card">
                <div class="video-container-wrapper">
                    <div class="video-container neon-glow-active" id="video-container">
                        <div class="stream-overlay-badge" id="stream-label">
                            <span class="rec-dot"></span> ANALYZING VIDEO STREAM
                        </div>
                        <img id="video-stream" class="video-stream" src="/video_feed" alt="Edge AI Stream" crossorigin="anonymous">
                    </div>
                </div>

                <!-- VIDEO DISPLAY ADJUSTMENT CONTROLS -->
                <div class="video-controls-panel">
                    <div class="ctrl-row">
                        <div class="ctrl-label"><i class="fa-solid fa-expand"></i> Fit Mode:</div>
                        <div class="btn-group-toggle">
                            <button class="btn-ctrl active" id="btn-fit-contain" onclick="setObjectFit('contain')">Contain</button>
                            <button class="btn-ctrl" id="btn-fit-cover" onclick="setObjectFit('cover')">Cover</button>
                            <button class="btn-ctrl" id="btn-fit-fill" onclick="setObjectFit('fill')">Fill</button>
                        </div>
                    </div>

                    <div class="ctrl-row">
                        <div class="ctrl-label"><i class="fa-solid fa-magnifying-glass-plus"></i> Zoom Scale:</div>
                        <div class="zoom-slider-container">
                            <input type="range" id="zoom-slider" min="50" max="150" value="100" oninput="setZoom(this.value)">
                            <span id="zoom-val" style="font-family: 'JetBrains Mono'; font-weight:700; color: var(--neon-cyan); width: 45px;">100%</span>
                        </div>
                    </div>

                    <div class="ctrl-row">
                        <div class="ctrl-label"><i class="fa-solid fa-vector-square"></i> Aspect Ratio:</div>
                        <div class="btn-group-toggle">
                            <button class="btn-ctrl active" id="btn-ar-169" onclick="setAspectRatio('16/9')">16:9</button>
                            <button class="btn-ctrl" id="btn-ar-43" onclick="setAspectRatio('4/3')">4:3</button>
                            <button class="btn-ctrl" id="btn-ar-11" onclick="setAspectRatio('1/1')">1:1 (Square)</button>
                            <button class="btn-ctrl" id="btn-ar-auto" onclick="setAspectRatio('auto')">Auto Height</button>
                        </div>
                    </div>

                    <div class="ctrl-row">
                        <div class="ctrl-label"><i class="fa-solid fa-wand-magic-sparkles"></i> Border Glow:</div>
                        <div class="btn-group-toggle">
                            <button class="btn-ctrl active" id="btn-glow-toggle" onclick="toggleGlow()">Glow ON</button>
                        </div>
                    </div>
                </div>

                <!-- DRAG AND DROP UPLOAD CONTROL PANEL -->
                <div class="upload-panel" id="drop-zone">
                    <div class="upload-content">
                        <div class="upload-info">
                            <i class="fa-solid fa-cloud-arrow-up upload-icon"></i>
                            <div>
                                <div class="upload-text">Upload Video or Image File</div>
                                <div class="upload-subtext">Supports MP4, MOV, AVI, JPG, PNG files</div>
                            </div>
                        </div>

                        <div class="upload-actions">
                            <label for="file-input" class="btn-upload">
                                <i class="fa-solid fa-folder-open"></i> Upload & Analyze Video
                            </label>
                        </div>
                    </div>
                    <input type="file" id="file-input" accept="video/*,image/*" onchange="handleFileUpload(this.files[0])">
                </div>
            </section>

            <!-- RIGHT COLUMN: STATS CARDS GRID -->
            <section class="stats-grid">
                
                <!-- CARD 1: OCCUPANCY LEVEL -->
                <div class="glass-card stat-card theme-low" id="card-occupancy">
                    <div class="stat-header">
                        <span class="stat-title">Occupancy Level</span>
                        <div class="stat-icon"><i class="fa-solid fa-users" id="icon-occupancy"></i></div>
                    </div>
                    <div>
                        <div class="stat-value" id="val-occupancy">--</div>
                        <div class="stat-badge bg-emerald-glow" id="badge-occupancy">ANALYZING...</div>
                    </div>
                </div>

                <!-- CARD 2: AC AUTOMATION STATE -->
                <div class="glass-card stat-card theme-low" id="card-ac">
                    <div class="stat-header">
                        <span class="stat-title">AC Automation</span>
                        <div class="stat-icon"><i class="fa-solid fa-snowflake" id="icon-ac"></i></div>
                    </div>
                    <div>
                        <div class="stat-value" id="val-ac-state">--</div>
                        <div class="stat-badge bg-emerald-glow" id="badge-ac-mode">STANDBY</div>
                        <div style="margin-top: 8px; font-size: 11px; color: var(--text-muted);">
                            Active Run Time: <span id="val-ac-time" style="color: #fff; font-weight: 700;">0.0s</span>
                        </div>
                    </div>
                </div>

                <!-- CARD 3: TARGET AC TEMPERATURE -->
                <div class="glass-card stat-card theme-servant" id="card-temp">
                    <div class="stat-header">
                        <span class="stat-title">Target AC Temp</span>
                        <div class="stat-icon"><i class="fa-solid fa-temperature-three-quarters"></i></div>
                    </div>
                    <div>
                        <div class="stat-value" id="val-temp">--</div>
                        <div class="stat-badge bg-cyan-glow" id="badge-temp-mode">CLIMATE OFF</div>
                    </div>
                </div>

                <!-- CARD 4: MODEL CONFIDENCE -->
                <div class="glass-card stat-card theme-medium" id="card-confidence">
                    <div class="stat-header">
                        <span class="stat-title">Model Confidence</span>
                        <div class="stat-icon"><i class="fa-solid fa-chart-line"></i></div>
                    </div>
                    <div>
                        <div class="stat-value" id="val-confidence">0.0%</div>
                        <div style="font-size: 11px; color: var(--text-muted);">
                            Tag: <span id="val-raw-label" style="color: var(--neon-cyan); font-family: 'JetBrains Mono';">--</span>
                        </div>
                        <div class="progress-bar-bg">
                            <div class="progress-bar-fill" id="confidence-bar"></div>
                        </div>
                    </div>
                </div>

            </section>
        </main>

        <!-- BOTTOM SECTION: LIVE TERMINAL & LOGS -->
        <footer class="glass-card terminal-card">
            <div class="terminal-header">
                <div class="terminal-title">
                    <i class="fa-solid fa-terminal"></i> REAL-TIME EDGE ACTIVITY LOGS
                </div>
                <div>
                    <button class="btn-action" onclick="clearLogs()"><i class="fa-solid fa-trash"></i> Clear Logs</button>
                </div>
            </div>
            <div class="terminal-box" id="terminal-box">
                <!-- Log entries auto-inserted here -->
            </div>
        </footer>

    </div>

    <!-- CLIENT JS INTERACTION, VIDEO CONTROLS & POLLING LOGIC -->
    <script>
        // Real-time Clock
        function updateClock() {
            const now = new Date();
            document.getElementById('clock-display').innerText = now.toLocaleTimeString() + ' | ' + now.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' }).toUpperCase();
        }
        setInterval(updateClock, 1000);
        updateClock();

        // ---------------- VIDEO DISPLAY ADJUSTMENTS ----------------
        function setObjectFit(mode) {
            const video = document.getElementById('video-stream');
            video.style.objectFit = mode;
            ['contain', 'cover', 'fill'].forEach(m => {
                document.getElementById('btn-fit-' + m).classList.toggle('active', m === mode);
            });
        }

        function setZoom(val) {
            const video = document.getElementById('video-stream');
            video.style.transform = `scale(${val / 100})`;
            document.getElementById('zoom-val').innerText = val + '%';
        }

        function setAspectRatio(ratio) {
            const container = document.getElementById('video-container');
            if (ratio === 'auto') {
                container.style.aspectRatio = 'unset';
                container.style.height = '380px';
            } else {
                container.style.aspectRatio = ratio;
                container.style.height = 'auto';
            }
            ['169', '43', '11', 'auto'].forEach(r => {
                const key = r === '169' ? '16/9' : (r === '43' ? '4/3' : (r === '11' ? '1/1' : 'auto'));
                document.getElementById('btn-ar-' + r).classList.toggle('active', key === ratio);
            });
        }

        function toggleGlow() {
            const container = document.getElementById('video-container');
            const btn = document.getElementById('btn-glow-toggle');
            container.classList.toggle('neon-glow-active');
            const isActive = container.classList.contains('neon-glow-active');
            btn.innerText = isActive ? 'Glow ON' : 'Glow OFF';
            btn.classList.toggle('active', isActive);
        }

        // ---------------- STATS API POLLING ----------------
        let lastLogCount = 0;

        function fetchStats() {
            fetch('/api/stats')
                .then(res => res.json())
                .then(data => {
                    document.getElementById('fps-val').innerText = data.fps || '28.5';
                    document.getElementById('latency-val').innerText = (data.latency_ms || 12.0) + ' ms';

                    const occEl = document.getElementById('val-occupancy');
                    const occCard = document.getElementById('card-occupancy');
                    const occBadge = document.getElementById('badge-occupancy');
                    occEl.innerText = data.occupancy;

                    occCard.className = 'glass-card stat-card ';
                    if (data.occupancy.includes('HIGH')) {
                        occCard.className += 'theme-high';
                        occBadge.className = 'stat-badge bg-red-glow';
                        occBadge.innerText = 'FULL CAPACITY (>10)';
                    } else if (data.occupancy.includes('MEDIUM')) {
                        occCard.className += 'theme-medium';
                        occBadge.className = 'stat-badge bg-amber-glow';
                        occBadge.innerText = 'MODERATE (3-9)';
                    } else if (data.occupancy.includes('Servant')) {
                        occCard.className += 'theme-servant';
                        occBadge.className = 'stat-badge bg-cyan-glow';
                        occBadge.innerText = 'STAFF PRESENT';
                    } else {
                        occCard.className += 'theme-low';
                        occBadge.className = 'stat-badge bg-emerald-glow';
                        occBadge.innerText = 'MINIMAL (0-2)';
                    }

                    const acEl = document.getElementById('val-ac-state');
                    const acBadge = document.getElementById('badge-ac-mode');
                    const acIcon = document.getElementById('icon-ac');
                    acEl.innerText = data.ac_state;
                    document.getElementById('val-ac-time').innerText = (data.ac_running_seconds || 0).toFixed(1) + 's';

                    if (data.ac_state === 'ON') {
                        acEl.style.color = '#10b981';
                        acBadge.className = 'stat-badge bg-emerald-glow';
                        acBadge.innerText = data.mode_tag || 'ACTIVE COOLING';
                        acIcon.style.color = '#10b981';
                    } else {
                        acEl.style.color = '#ef4444';
                        acBadge.className = 'stat-badge bg-red-glow';
                        acBadge.innerText = 'STANDBY (OFF)';
                        acIcon.style.color = '#ef4444';
                    }

                    document.getElementById('val-temp').innerText = data.temp;
                    const tempBadge = document.getElementById('badge-temp-mode');
                    tempBadge.innerText = data.temp === '--' ? 'CLIMATE OFF' : `SET TO ${data.temp}`;

                    document.getElementById('val-confidence').innerText = (data.confidence || 0).toFixed(1) + '%';
                    document.getElementById('val-raw-label').innerText = data.raw_label || '--';
                    document.getElementById('confidence-bar').style.width = (data.confidence || 0) + '%';

                    if (data.logs && data.logs.length !== lastLogCount) {
                        const termBox = document.getElementById('terminal-box');
                        termBox.innerHTML = data.logs.map(log => `
                            <div class="log-entry">
                                <span class="log-time">[${log.time}]</span>
                                <span class="log-${log.type}">> ${log.text}</span>
                            </div>
                        `).join('');
                        termBox.scrollTop = termBox.scrollHeight;
                        lastLogCount = data.logs.length;
                    }
                })
                .catch(err => console.error('Stats poll error:', err));
        }

        setInterval(fetchStats, 400);
        fetchStats();

        // ---------------- DRAG & DROP & FILE UPLOAD ----------------
        const dropZone = document.getElementById('drop-zone');
        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, e => { e.preventDefault(); dropZone.classList.add('dragover'); }, false);
        });
        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, e => { e.preventDefault(); dropZone.classList.remove('dragover'); }, false);
        });
        dropZone.addEventListener('drop', e => {
            const files = e.dataTransfer.files;
            if (files.length > 0) handleFileUpload(files[0]);
        });

        function handleFileUpload(file) {
            if (!file) return;
            const formData = new FormData();
            formData.append('file', file);

            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(res => res.json())
            .then(data => {
                if (data.success) {
                    const imgStream = document.getElementById('video-stream');
                    imgStream.src = '/video_feed?t=' + new Date().getTime();
                } else {
                    alert('Upload failed: ' + (data.error || 'Unknown error'));
                }
            })
            .catch(err => alert('Upload error: ' + err));
        }

        function clearLogs() {
            document.getElementById('terminal-box').innerHTML = '';
            lastLogCount = 0;
        }
    </script>
</body>
</html>
"""


# ---------------------------------------------------------
# 7. FLASK ROUTING & API ENDPOINTS
# ---------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    """Renders Video Control Center dashboard."""
    return render_template_string(HTML_TEMPLATE)


@app.route("/video_feed")
def video_feed():
    """Low-latency Multipart JPEG streaming response."""
    def generate():
        while True:
            if current_frame_bytes is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + current_frame_bytes + b'\r\n')
            time.sleep(0.03)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/api/stats", methods=["GET"])
def get_stats():
    """Returns real-time system state, occupancy, AC state, confidence, and logs."""
    with state_lock:
        return jsonify(system_state)


@app.route("/upload", methods=["POST"])
@app.route("/upload_media", methods=["POST"])
def upload_file():
    """Saves user uploaded video or image file and updates stream source."""
    if 'file' not in request.files:
        return jsonify({"error": "No file field in request"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty file name"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "File type not supported. Use MP4, MOV, AVI, MKV, JPG, PNG, WEBP"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    with state_lock:
        system_state["source_type"] = "file"
        system_state["source_path"] = filepath

    add_log(f"Uploaded & active video/image file: {file.filename}", "success")
    return jsonify({"success": True, "filepath": filepath, "filename": file.filename})


@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    """Predicts ONNX model output from base64 posted image frame."""
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"error": "No image data provided"}), 400

        image_data = data["image"].split(",")[1] if "," in data["image"] else data["image"]
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Invalid frame decoding"}), 400

        res = run_onnx_inference(frame)
        return jsonify(res)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/switch_source", methods=["POST"])
def switch_source():
    """Switches backend video source dynamically."""
    data = request.get_json() or {}
    src_type = data.get("source_type", "file")
    src_path = data.get("source_path", default_demo_file)

    with state_lock:
        system_state["source_type"] = src_type
        system_state["source_path"] = src_path

    add_log(f"Switched Feed Source to: {src_type} ({src_path})", "info")
    return jsonify({"success": True, "source_type": src_type, "source_path": src_path})


if __name__ == "__main__":
    print("[AZURE CV EDGE AI] Starting Flask Video Control Center on http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)