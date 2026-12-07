import os
import time
import json
import pathlib
import numpy as np
import tensorflow as tf
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="PhytoVision | Edge-Native Agro-Diagnostics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT_DIR = pathlib.Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"

TFLITE_MODEL_PATH = MODELS_DIR / "phytovision_int8.tflite"
REMEDIATION_DB_PATH = SRC_DIR / "remediation_db.json"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

DEFAULT_CLASS_NAMES = ["Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy"]

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0E1117;
        color: #E2E8F0;
    }

    .app-header {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 24px;
        border-radius: 16px;
        border: 1px solid #334155;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .brand-title {
        font-size: 26px;
        font-weight: 700;
        background: linear-gradient(90deg, #10B981 0%, #34D399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }

    .brand-subtitle {
        font-size: 13px;
        color: #94A3B8;
        margin-top: 4px;
    }

    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        color: #34D399;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
    }

    .arch-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(59, 130, 246, 0.1);
        border: 1px solid rgba(59, 130, 246, 0.3);
        color: #60A5FA;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
    }

    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 20px;
    }

    .metric-container {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 16px;
        margin-bottom: 20px;
    }

    .metric-box {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }

    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #10B981;
    }

    .metric-label {
        font-size: 12px;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }

    .severity-badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 8px;
        font-size: 14px;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 16px;
        text-transform: uppercase;
    }

    .severity-GREEN {
        background: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid #10B981;
    }

    .severity-AMBER {
        background: rgba(245, 158, 11, 0.15);
        color: #F59E0B;
        border: 1px solid #F59E0B;
    }

    .severity-RED {
        background: rgba(239, 68, 68, 0.15);
        color: #EF4444;
        border: 1px solid #EF4444;
    }

    .severity-PURPLE {
        background: rgba(168, 85, 247, 0.15);
        color: #C084FC;
        border: 1px solid #A855F7;
    }

    .protocol-step {
        background: rgba(15, 23, 42, 0.5);
        border-left: 3px solid #10B981;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-radius: 0 8px 8px 0;
        font-size: 14px;
        line-height: 1.5;
    }

    .management-tip {
        background: rgba(15, 23, 42, 0.5);
        border-left: 3px solid #3B82F6;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-radius: 0 8px 8px 0;
        font-size: 14px;
        line-height: 1.5;
    }

    .telemetry-item {
        display: flex;
        justify-content: space-between;
        padding: 10px 0;
        border-bottom: 1px solid #1E293B;
        font-size: 13px;
    }

    .telemetry-key {
        color: #94A3B8;
    }

    .telemetry-val {
        color: #38BDF8;
        font-weight: 600;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

@st.cache_resource
def load_tflite_interpreter(model_path_str):
    if not os.path.exists(model_path_str):
        return None
    interpreter = tf.lite.Interpreter(model_path=model_path_str)
    interpreter.allocate_tensors()
    return interpreter

@st.cache_data
def load_remediation_db(db_path_str):
    if os.path.exists(db_path_str):
        with open(db_path_str, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_class_names(class_path_str):
    if os.path.exists(class_path_str):
        with open(class_path_str, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASS_NAMES

def run_tflite_inference(interpreter, image: Image.Image):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    resized_img = image.convert("RGB").resize((224, 224))
    img_array = np.array(resized_img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    start_time = time.perf_counter()
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    probs = output_data[0]
    if np.sum(probs) > 1.05 or np.min(probs) < 0.0:
        exp_probs = np.exp(probs - np.max(probs))
        probs = exp_probs / np.sum(exp_probs)

    top_idx = int(np.argmax(probs))
    top_confidence = float(probs[top_idx])

    return top_idx, top_confidence, probs, latency_ms

remediation_db = load_remediation_db(str(REMEDIATION_DB_PATH))
class_names = load_class_names(str(CLASS_NAMES_PATH))
interpreter = load_tflite_interpreter(str(TFLITE_MODEL_PATH))

with st.sidebar:
    st.markdown("<h3 style='color: #10B981; margin-bottom: 0;'>⚙️ Edge Hardware Specs</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 12px; color: #64748B;'>PhytoVision Edge Runtime Metrics</p>", unsafe_allow_html=True)
    
    if TFLITE_MODEL_PATH.exists():
        model_size_mb = os.path.getsize(TFLITE_MODEL_PATH) / (1024 * 1024)
        model_size_str = f"{model_size_mb:.2f} MB"
    else:
        model_size_str = "< 15 MB"

    st.markdown(f"""
    <div style='background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 12px; border: 1px solid #1E293B;'>
        <div class='telemetry-item'><span class='telemetry-key'>Model Footprint</span><span class='telemetry-val'>{model_size_str}</span></div>
        <div class='telemetry-item'><span class='telemetry-key'>Quantization</span><span class='telemetry-val'>INT8 (PTQ)</span></div>
        <div class='telemetry-item'><span class='telemetry-key'>Edge Engine</span><span class='telemetry-val'>TFLite Interpreter</span></div>
        <div class='telemetry-item'><span class='telemetry-key'>Network Status</span><span class='telemetry-val'>Zero-Cloud / Offline</span></div>
        <div class='telemetry-item'><span class='telemetry-key'>Target Resolution</span><span class='telemetry-val'>224 × 224 × 3</span></div>
        <div class='telemetry-item'><span class='telemetry-key'>Backbone</span><span class='telemetry-val'>MobileNetV2</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<h4 style='color: #E2E8F0;'>📁 Quick Sample Selector</h4>", unsafe_allow_html=True)
    
    sample_images = list(DATA_DIR.rglob("*.jpg"))[:6]
    selected_sample_path = None
    
    if sample_images:
        sample_names = [f"{p.parent.name} (Sample #{i+1})" for i, p in enumerate(sample_images)]
        selected_option = st.selectbox("Choose field leaf sample:", ["-- None (Upload Custom Image) --"] + sample_names)
        if selected_option != "-- None (Upload Custom Image) --":
            selected_idx = sample_names.index(selected_option)
            selected_sample_path = sample_images[selected_idx]

st.markdown("""
<div class='app-header'>
    <div>
        <h1 class='brand-title'>🌿 PhytoVision | Edge-Native Agro-Diagnostics</h1>
        <div class='brand-subtitle'>Quantized Edge Framework for Plant Pathology Detection & Organic Remediation</div>
    </div>
    <div style='display: flex; gap: 10px; align-items: center;'>
        <span class='status-chip'>🟢 Offline Mode: Active (Localhost)</span>
        <span class='arch-chip'>⚡ INT8 Quantized • MobileNetV2</span>
    </div>
</div>
""", unsafe_allow_html=True)

if interpreter is None:
    st.warning("⚠️ Quantized model (`models/phytovision_int8.tflite`) not detected. Please run `python src/train.py` and `python src/quantize.py` to generate the INT8 edge model.")

col1, col2 = st.columns([1, 1], gap="large")

image_to_process = None

with col1:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='color: #38BDF8; margin-top: 0;'>📸 Field Leaf Input</h3>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Drag & drop a crop leaf image for instant edge diagnosis:",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image_to_process = Image.open(uploaded_file)
    elif selected_sample_path is not None and selected_sample_path.exists():
        image_to_process = Image.open(selected_sample_path)
        st.info(f"Loaded sample image: `{selected_sample_path.name}`")

    if image_to_process is not None:
        st.image(image_to_process, caption="Target Foliage Scan", use_container_width=True)
    else:
        st.markdown("""
        <div style='border: 2px dashed #334155; border-radius: 12px; padding: 40px; text-align: center; color: #64748B;'>
            <p style='font-size: 32px; margin-bottom: 8px;'>🍃</p>
            <p>Upload a foliage photograph or select a sample image from the sidebar to begin analysis.</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='color: #10B981; margin-top: 0;'>📊 Telemetry & Diagnostic Center</h3>", unsafe_allow_html=True)

    if image_to_process is not None and interpreter is not None:
        top_idx, top_confidence, probs, latency_ms = run_tflite_inference(interpreter, image_to_process)
        predicted_class_name = class_names[top_idx] if top_idx < len(class_names) else "UNKNOWN_FALLBACK"

        st.markdown(f"""
        <div class='metric-container'>
            <div class='metric-box'>
                <div class='metric-value'>{latency_ms:.1f} ms</div>
                <div class='metric-label'>Inference Latency</div>
            </div>
            <div class='metric-box'>
                <div class='metric-value'>{top_confidence * 100:.1f}%</div>
                <div class='metric-label'>Confidence Score</div>
            </div>
            <div class='metric-box'>
                <div class='metric-value'>{model_size_str}</div>
                <div class='metric-label'>INT8 Footprint</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        CONFIDENCE_THRESHOLD = 0.60
        
        if top_confidence < CONFIDENCE_THRESHOLD:
            key_name = "UNKNOWN_FALLBACK"
            remediation_info = remediation_db.get(key_name, {})
            severity_code = remediation_info.get("severity_code", "PURPLE")
            display_title = remediation_info.get("display_name", "Anomalous Condition / Low Confidence")
            
            st.markdown(f"<div class='severity-badge severity-{severity_code}'>⚠️ {severity_code}: {display_title}</div>", unsafe_allow_html=True)
            st.warning(f"Confidence score ({top_confidence*100:.1f}%) is below safety threshold (60.0%). Universal non-toxic bio-safety first-aid protocol activated.")

        else:
            key_name = predicted_class_name
            remediation_info = remediation_db.get(key_name, remediation_db.get("UNKNOWN_FALLBACK", {}))
            severity_code = remediation_info.get("severity_code", "AMBER")
            display_title = remediation_info.get("display_name", predicted_class_name)

            st.markdown(f"<div class='severity-badge severity-{severity_code}'>🛡️ Status: {display_title}</div>", unsafe_allow_html=True)

        tab1, tab2 = st.tabs(["🔬 Pathogen Profile", "🌱 Actionable Organic Remediation"])

        with tab1:
            st.markdown(f"**Target Pathogen / Organism:** `{remediation_info.get('pathogen', 'N/A')}`")
            st.markdown(f"**Assessed Severity Level:** `{remediation_info.get('severity', 'N/A')}`")
            st.markdown("---")
            st.markdown("**Class Confidence Probability Distribution:**")
            
            for idx, cname in enumerate(class_names):
                prob_val = float(probs[idx]) if idx < len(probs) else 0.0
                st.progress(prob_val, text=f"{cname}: {prob_val * 100:.1f}%")

        with tab2:
            st.markdown("<h4 style='color: #10B981;'>📋 Organic Bio-Remediation Protocol Steps</h4>", unsafe_allow_html=True)
            steps = remediation_info.get("organic_protocol_steps", [])
            for step in steps:
                st.markdown(f"<div class='protocol-step'>✅ {step}</div>", unsafe_allow_html=True)

            st.markdown("<h4 style='color: #3B82F6; margin-top: 20px;'>💡 Cultural Management & Prevention Tips</h4>", unsafe_allow_html=True)
            tips = remediation_info.get("cultural_management_tips", [])
            for tip in tips:
                st.markdown(f"<div class='management-tip'>🌱 {tip}</div>", unsafe_allow_html=True)

    else:
        st.info("👈 Upload an image or select a sample scan on the left to view edge telemetry and remediation guidance.")

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align: center; margin-top: 30px; padding: 16px; color: #64748B; font-size: 12px; border-top: 1px solid #1E293B;'>
    PhytoVision Edge Framework • Quantized MobileNetV2 INT8 Model • Production Academic Edition (D:\\phytovision)
</div>
""", unsafe_allow_html=True)
