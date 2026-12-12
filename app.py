import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import os
import io
import time

st.set_page_config(
    page_title="Visual Water Surface Pollution Mapping System",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080e19;
    --panel: #101b2b;
    --panel2: #142337;
    --line: #23364a;
    --text: #edf5fc;
    --muted: #91a7bc;
    --accent: #42e6c3;
    --blue: #57b8ff;
}

.stApp {
    background:
        radial-gradient(ellipse at 80% 0%, #123047 0%, transparent 38%),
        #080e19;
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3, h4, p, label {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    color: #edf5fc;
    letter-spacing: -0.5px;
}

[data-testid="stSidebar"] {
    background: #0b1422;
    border-right: 1px solid #203247;
}

[data-testid="stSidebar"] * {
    color: #dce8f4;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 7px 3px;
}

.hero {
    padding: 28px 30px;
    border: 1px solid #244558;
    border-radius: 22px;
    background: linear-gradient(115deg, #102b3a 0%, #112338 50%, #142039 100%);
    margin-bottom: 22px;
    position: relative;
    overflow: hidden;
}

.eyebrow {
    text-transform: uppercase;
    letter-spacing: 1.8px;
    color: #42e6c3;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 11px;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(24px, 3.2vw, 42px);
    font-weight: 800;
    line-height: 1.18;
    color: #f3f8ff;
    margin-bottom: 10px;
    word-break: break-word;
}

.hero-desc {
    color: #a8bfd1;
    font-size: 14px;
    line-height: 1.65;
    max-width: 730px;
}

.hero-tag {
    display: inline-block;
    border: 1px solid #286454;
    background: #123b39;
    color: #68f1cf;
    border-radius: 30px;
    padding: 6px 12px;
    font-size: 11px;
    font-weight: 700;
    margin-top: 14px;
}

.section-kicker {
    color: #42e6c3;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.section-heading {
    color: #eff6ff;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(19px, 2.2vw, 24px);
    font-weight: 800;
    margin-bottom: 4px;
}

.section-sub {
    color: #91a7bc;
    font-size: 13px;
    margin-bottom: 16px;
}

.metric-card {
    background: linear-gradient(145deg, #132337, #101a29);
    border: 1px solid #263b50;
    border-radius: 17px;
    padding: 18px;
    min-height: 124px;
    margin-bottom: 10px;
}

.metric-label {
    color: #91a7bc;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 10px;
    letter-spacing: 0.5px;
}

.metric-value {
    color: #f2f7ff;
    font-family: 'Manrope', sans-serif;
    font-size: 28px;
    font-weight: 800;
    line-height: 1.2;
}

.metric-foot {
    color: #42e6c3;
    font-size: 11px;
    margin-top: 8px;
}

.panel {
    background: #101b2b;
    border: 1px solid #263b50;
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 16px;
}

.info-box {
    background: #102b31;
    border: 1px solid #20564f;
    border-radius: 12px;
    padding: 14px 16px;
    color: #d6efe9;
    font-size: 13px;
    line-height: 1.65;
}

.warning-box {
    background: #30251a;
    border: 1px solid #60472a;
    border-radius: 12px;
    padding: 14px 16px;
    color: #f5d3a1;
    font-size: 13px;
    line-height: 1.65;
}

.priority-pill {
    display: inline-block;
    background: #153e3a;
    color: #63f0cc;
    border: 1px solid #28645a;
    border-radius: 8px;
    padding: 5px 9px;
    font-weight: 800;
    font-size: 11px;
    white-space: nowrap;
}

/* Simple, solid buttons with always-visible text (no light/dark flip) */
.stButton > button,
.stButton > button:hover,
.stButton > button:focus,
.stButton > button:active {
    background-color: #42e6c3 !important;
    background-image: none !important;
    color: #06131a !important;
    border: 1px solid #42e6c3 !important;
    border-radius: 10px !important;
    min-height: 46px !important;
    font-weight: 800 !important;
    opacity: 1 !important;
    box-shadow: none !important;
    transform: none !important;
}

.stButton > button *,
.stButton > button:hover *,
.stButton > button:focus *,
.stButton > button:active * {
    color: #06131a !important;
    background: transparent !important;
    border: none !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

.stButton > button:disabled,
.stButton > button[disabled],
.stButton > button:disabled:hover,
.stButton > button[disabled]:hover {
    background-color: #162638 !important;
    background-image: none !important;
    color: #c2d4e4 !important;
    border: 1px solid #30475e !important;
    opacity: 1 !important;
    cursor: not-allowed !important;
    box-shadow: none !important;
    transform: none !important;
}

.stButton > button:disabled *,
.stButton > button[disabled] *,
.stButton > button:disabled:hover *,
.stButton > button[disabled]:hover * {
    color: #c2d4e4 !important;
    background: transparent !important;
    border: none !important;
    opacity: 1 !important;
}

.stDownloadButton > button,
.stDownloadButton > button:hover,
.stDownloadButton > button:focus,
.stDownloadButton > button:active {
    background-color: #15283c !important;
    background-image: none !important;
    color: #edf5fc !important;
    border: 1px solid #35675a !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

.stDownloadButton > button *,
.stDownloadButton > button:hover * {
    color: #edf5fc !important;
    background: transparent !important;
    border: none !important;
    opacity: 1 !important;
}

/* Clean File Uploader */
[data-testid="stFileUploader"] {
    background-color: #101b2b !important;
    border: 1px dashed #3f7888 !important;
    border-radius: 15px !important;
    padding: 14px !important;
}

[data-testid="stFileUploader"] section {
    background-color: #132236 !important;
    border-color: #2f4861 !important;
}

[data-testid="stFileUploader"] button {
    background-color: #1b314a !important;
    color: #ffffff !important;
    border: 1px solid #3c5c7a !important;
    border-radius: 8px !important;
}

[data-testid="stFileUploader"] button * {
    color: #ffffff !important;
    background: transparent !important;
    border: none !important;
}

/* Camera Input & Take Photo button clearly visible on mobile and laptop */
[data-testid="stCameraInput"] {
    background-color: #101b2b !important;
    border: 1px solid #2d465f !important;
    border-radius: 14px !important;
    padding: 10px !important;
}

[data-testid="stCameraInput"] label,
[data-testid="stCameraInput"] label * {
    color: #edf5fc !important;
    opacity: 1 !important;
}

[data-testid="stCameraInput"] button,
[data-testid="stCameraInput"] button:hover,
[data-testid="stCameraInput"] button:focus,
[data-testid="stCameraInput"] button:active {
    background-color: #15293f !important;
    background-image: none !important;
    color: #ffffff !important;
    border-top: 1px solid #365573 !important;
    opacity: 1 !important;
}

[data-testid="stCameraInput"] button *,
[data-testid="stCameraInput"] button span,
[data-testid="stCameraInput"] button p,
[data-testid="stCameraInput"] button div {
    color: #ffffff !important;
    background: transparent !important;
    opacity: 1 !important;
}

[data-testid="stExpander"] {
    background: #101b2b;
    border: 1px solid #263b50;
    border-radius: 14px;
    margin-bottom: 12px;
}

/* Clear, visible tabs across both mobile and laptop */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 8px;
    flex-wrap: wrap;
    border-bottom: 1px solid #263b50;
    padding-bottom: 8px;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    display: none !important;
}

[data-testid="stTabs"] [data-baseweb="tab"],
[data-testid="stTabs"] button[role="tab"] {
    background-color: #132336 !important;
    background-image: none !important;
    color: #edf5fc !important;
    border: 1px solid #2e4863 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    padding: 8px 14px !important;
    opacity: 1 !important;
}

[data-testid="stTabs"] [data-baseweb="tab"] *,
[data-testid="stTabs"] button[role="tab"] *,
[data-testid="stTabs"] [data-baseweb="tab"] p,
[data-testid="stTabs"] [data-baseweb="tab"] span,
[data-testid="stTabs"] [data-baseweb="tab"] div {
    color: #edf5fc !important;
    background: transparent !important;
    border: none !important;
    opacity: 1 !important;
}

[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"],
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background-color: #42e6c3 !important;
    background-image: none !important;
    color: #06131a !important;
    border: 1px solid #42e6c3 !important;
}

[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] *,
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] *,
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] p,
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] span,
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] div {
    color: #06131a !important;
    font-weight: 800 !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263b50;
    border-radius: 12px;
}

hr {
    border-color: #23364a;
}

.footer {
    border-top: 1px solid #203247;
    padding-top: 18px;
    margin-top: 34px;
    color: #7f95aa;
    font-size: 11px;
    line-height: 1.75;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
        padding-bottom: 2.5rem;
    }
    .hero {
        padding: 18px 18px;
        border-radius: 16px;
        margin-bottom: 16px;
    }
    .hero-desc {
        font-size: 13px;
        line-height: 1.55;
    }
    .metric-card {
        min-height: 102px;
        padding: 14px;
        border-radius: 14px;
    }
    .metric-value {
        font-size: 24px;
    }
    [data-testid="stTabs"] [data-baseweb="tab"],
    [data-testid="stTabs"] button[role="tab"] {
        font-size: 13px !important;
        padding: 8px 12px !important;
    }
}
</style>
""", unsafe_allow_html=True)


MODEL_PATH = "best_floater_model.pt"
PAGES = ["Overview", "Image Analysis", "Project Methodology"]

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Overview"

if "camera_captures" not in st.session_state:
    st.session_state["camera_captures"] = []

if "cam_counter" not in st.session_state:
    st.session_state["cam_counter"] = 0

if "camera_active" not in st.session_state:
    st.session_state["camera_active"] = False

if st.session_state.get("pending_nav"):
    next_page = st.session_state.pop("pending_nav")
    if next_page in PAGES:
        st.session_state["nav_page"] = next_page


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


with st.sidebar:
    st.markdown("""
    <div style="padding:12px 0 24px 0">
        <div style="font-size:12px;letter-spacing:2px;color:#42e6c3;font-weight:800">
            POLLUTION MAPPING
        </div>
        <div style="font-family:Manrope;font-size:22px;font-weight:800;margin-top:5px">
            Pollution AI
        </div>
        <div style="font-size:11px;color:#91a7bc;margin-top:5px">
            VISUAL MONITORING PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        PAGES,
        key="nav_page",
        label_visibility="visible"
    )

    st.markdown("---")
    st.markdown("**MODEL SETTINGS**")
    confidence = st.slider(
        "Detection confidence",
        0.10, 0.90, 0.25, 0.05
    )

    st.markdown("""
    <div class="info-box">
        <b>Model:</b> YOLO<br>
        <b>Detection class:</b> Floater<br>
        <b>Input mode:</b> Upload, Phone Cam & Webcam
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Visual Water Surface Pollution Mapping System · Academic Project")


st.markdown("""
<div class="hero">
    <div class="eyebrow">ENVIRONMENTAL INTELLIGENCE · AI POWERED</div>
    <div class="hero-title">Visual Water Surface<br>Pollution Mapping System</div>
    <div class="hero-desc">
        Turn water images or camera captures into actionable pollution insights.
        Detect floating waste, identify visual hotspots, estimate surface
        coverage and rank locations for cleanup inspection.
    </div>
    <div class="hero-tag">● YOLO DETECTION   ·   VISUAL POLLUTION ANALYSIS</div>
</div>
""", unsafe_allow_html=True)


if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file '{MODEL_PATH}' was not found. "
        "Place it in the same folder as app.py."
    )
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()


def analyze_single_image(pil_image, filename, conf_threshold):
    img = np.array(pil_image.convert("RGB"))
    height, width = img.shape[:2]

    result = model.predict(
        img, conf=conf_threshold, verbose=False
    )[0]

    annotated = result.plot()
    annotated = cv2.cvtColor(
        annotated, cv2.COLOR_BGR2RGB
    )

    mask = np.zeros((height, width), dtype=np.uint8)
    heat = np.zeros((height, width), dtype=np.float32)
    confidences = []
    count = 0

    for box in result.boxes:
        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            continue

        count += 1
        score = float(box.conf[0])
        confidences.append(score)
        mask[y1:y2, x1:x2] = 1

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        cv2.circle(
            heat,
            (cx, cy),
            max(10, min(height, width) // 20),
            score,
            -1
        )

    coverage = float(mask.mean() * 100)
    mean_conf = (
        float(np.mean(confidences) * 100)
        if confidences else 0.0
    )

    count_score = min(count / 20, 1) * 30
    coverage_score = min(coverage / 20, 1) * 50
    confidence_score = (
        (mean_conf / 100) * 20 if count else 0
    )

    vspi = round(
        count_score + coverage_score + confidence_score, 2
    )

    if vspi >= 70:
        severity = "High"
    elif vspi >= 35:
        severity = "Moderate"
    else:
        severity = "Low"

    heat = cv2.GaussianBlur(
        heat, (0, 0), sigmaX=15
    )

    if heat.max() > 0:
        heat = heat / heat.max()

    heatmap = plt.get_cmap("jet")(heat)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)

    report_row = {
        "Image": filename,
        "Floaters": count,
        "Approx Coverage (%)": round(coverage, 2),
        "Mean Confidence (%)": round(mean_conf, 2),
        "VSPI (/100)": vspi,
        "Severity": severity
    }

    display_item = {
        "image": img,
        "annotated": annotated,
        "heatmap": heatmap,
        "filename": filename,
        "count": count,
        "coverage": coverage,
        "mean_conf": mean_conf,
        "vspi": vspi,
        "severity": severity
    }

    return report_row, display_item


if page == "Overview":
    st.markdown("""
    <div class="section-kicker">DASHBOARD</div>
    <div class="section-heading">Pollution intelligence at a glance</div>
    <div class="section-sub">
        Start an image or camera analysis to populate your monitoring dashboard.
    </div>
    """, unsafe_allow_html=True)

    st.session_state.setdefault("analysis_results", [])
    st.session_state.setdefault("analysis_report", None)

    old_results = st.session_state["analysis_results"]
    old_report = st.session_state["analysis_report"]

    if old_report is not None and len(old_report) > 0:
        total_images = len(old_report)
        total_floaters = int(old_report["Floaters"].sum())
        avg_vspi = float(old_report["VSPI (/100)"].mean())
        high_count = int((old_report["Severity"] == "High").sum())

        k1, k2, k3, k4 = st.columns(4)

        metrics = [
            (k1, "IMAGES ANALYZED", total_images, "Processed in this batch"),
            (k2, "FLOATERS DETECTED", total_floaters, "Across all images"),
            (k3, "AVERAGE VSPI", f"{avg_vspi:.1f}", "Proposed score / 100"),
            (k4, "HIGH SEVERITY", high_count, "Images rated High")
        ]

        for col, label, value, foot in metrics:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-foot">{foot}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        left, right = st.columns([1.35, 1])

        with left:
            st.markdown("""
            <div class="section-heading">VSPI comparison</div>
            <div class="section-sub">Images ranked from highest to lowest score</div>
            """, unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_facecolor("#101b2b")
            ax.set_facecolor("#101b2b")

            chart_df = old_report.head(12).sort_values(
                "VSPI (/100)", ascending=True
            )

            bars = ax.barh(
                chart_df["Image"],
                chart_df["VSPI (/100)"],
                color="#42e6c3",
                height=0.58
            )

            ax.set_xlim(0, 100)
            ax.tick_params(colors="#b3c4d4", labelsize=8)
            ax.xaxis.label.set_color("#b3c4d4")
            ax.spines["bottom"].set_color("#304459")
            ax.spines["left"].set_color("#304459")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", color="#263b50", alpha=0.7)
            ax.set_axisbelow(True)

            for bar in bars:
                ax.text(
                    min(bar.get_width() + 1, 96),
                    bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.1f}",
                    va="center",
                    color="#edf5fc",
                    fontsize=8
                )

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with right:
            st.markdown("""
            <div class="section-heading">Cleanup ranking</div>
            <div class="section-sub">Highest VSPI receives Priority 1</div>
            """, unsafe_allow_html=True)

            for _, row in old_report.head(5).iterrows():
                st.markdown(f"""
                <div class="panel" style="padding:13px 15px;margin-bottom:9px">
                    <div style="display:flex;justify-content:space-between;gap:10px">
                        <div style="font-size:12px;color:#edf5fc;word-break:break-word">
                            {row['Image']}
                        </div>
                        <div class="priority-pill">{row['Cleanup Priority']}</div>
                    </div>
                    <div style="margin-top:8px;font-size:12px;color:#91a7bc">
                        VSPI: <b style="color:#42e6c3">{row['VSPI (/100)']:.2f}</b>
                          ·   {row['Severity']} severity
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Start a New Analysis", use_container_width=True):
            st.session_state["analysis_results"] = []
            st.session_state["analysis_report"] = None
            st.session_state["camera_captures"] = []
            st.session_state["camera_active"] = False
            st.session_state["pending_nav"] = "Image Analysis"
            st.rerun()

    else:
        st.markdown("""
        <div class="panel" style="padding:24px">
            <div style="font-size:34px">🌊</div>
            <div style="font-family:Manrope;font-size:22px;font-weight:800;margin-top:10px">
                Your monitoring workspace is ready
            </div>
            <div style="color:#91a7bc;line-height:1.75;margin-top:8px">
                No analysis has been generated in this session yet.
                Upload water images or capture photos to start detecting floaters
                and generating visual pollution reports.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Go to Image Analysis →", use_container_width=True):
            st.session_state["pending_nav"] = "Image Analysis"
            st.rerun()

    st.markdown("""
    <div class="footer">
        VISUAL WATER SURFACE POLLUTION MAPPING SYSTEM<br>
        Results depend on model predictions and image quality.
        VSPI is a proposed project-specific score, not an officially validated index.
    </div>
    """, unsafe_allow_html=True)


elif page == "Image Analysis":
    st.markdown("""
    <div class="section-kicker">WORKSPACE</div>
    <div class="section-heading">Upload or capture water imagery</div>
    <div class="section-sub">
        On iPhone/mobile, use Upload / Phone Cam. On laptop/desktop, use Webcam Batch for multiple captures.
    </div>
    """, unsafe_allow_html=True)

    input_tab1, input_tab2 = st.tabs([
        "Upload / Phone Cam",
        "Webcam Batch"
    ])

    uploaded_files = []
    camera_photo = None

    with input_tab1:
        st.markdown("""
        <div class="info-box" style="margin-bottom:12px">
            <b>iPhone / Android:</b> Tap <b>Upload</b> below to open your phone camera (<b>Take Photo</b>) or <b>Photo Library</b> and select multiple images at once.
        </div>
        """, unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "Choose or snap water photos",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            help="Select multiple JPG, PNG, or WEBP photos from your device or camera."
        ) or []

        if uploaded_files:
            st.markdown(
                f'<div class="info-box">✓ {len(uploaded_files)} photo(s) ready for analysis.</div>',
                unsafe_allow_html=True
            )

            preview_cols = st.columns(min(4, len(uploaded_files)))

            for i, file in enumerate(uploaded_files[:4]):
                with preview_cols[i]:
                    st.image(
                        file,
                        caption=file.name,
                        use_container_width=True
                    )

            if len(uploaded_files) > 4:
                st.caption(f"+ {len(uploaded_files) - 4} additional photo(s)")

    with input_tab2:
        st.markdown("""
        <div class="info-box" style="margin-bottom:12px">
            <b>Laptop / Desktop Webcam Batch:</b><br>
            1. Tap <b>Turn On Webcam</b> when ready to capture.<br>
            2. Click <b>Add Photo to Batch</b> for each capture (3–4+ photos).<br>
            3. Tap <b>Run Pollution Analysis</b> — the webcam turns off automatically once analysis starts.
        </div>
        """, unsafe_allow_html=True)

        toggle_col1, toggle_col2 = st.columns(2)
        with toggle_col1:
            if not st.session_state["camera_active"]:
                if st.button("Turn On Webcam", use_container_width=True):
                    st.session_state["camera_active"] = True
                    st.rerun()
            else:
                if st.button("Turn Off Webcam", use_container_width=True):
                    st.session_state["camera_active"] = False
                    st.rerun()

        with toggle_col2:
            if st.button(
                "Clear Batch",
                use_container_width=True,
                disabled=len(st.session_state["camera_captures"]) == 0
            ):
                st.session_state["camera_captures"] = []
                st.rerun()

        if st.session_state["camera_active"]:
            cam_col1, cam_col2 = st.columns([1.3, 1])

            with cam_col1:
                camera_photo = st.camera_input(
                    "Capture water surface photo",
                    key=f"cam_widget_{st.session_state['cam_counter']}",
                    help="On iPhone, use 'Upload / Phone Cam' if live webcam capture does not snap."
                )

                if st.button(
                    "Add Photo to Batch",
                    use_container_width=True,
                    disabled=camera_photo is None
                ):
                    img_bytes = camera_photo.getvalue()
                    idx = len(st.session_state["camera_captures"]) + 1
                    st.session_state["camera_captures"].append({
                        "name": f"webcam_capture_{idx}_{int(time.time())}.jpg",
                        "bytes": img_bytes
                    })
                    st.session_state["cam_counter"] += 1
                    st.rerun()

            with cam_col2:
                captured_list = st.session_state["camera_captures"]
                st.markdown(f"**Queued Photos ({len(captured_list)})**")

                if not captured_list:
                    st.caption("No webcam photos queued yet.")
                else:
                    grid_cols = st.columns(2)
                    for idx, item in enumerate(captured_list):
                        with grid_cols[idx % 2]:
                            st.image(
                                item["bytes"],
                                caption=f"#{idx + 1}",
                                use_container_width=True
                            )
                            if st.button(
                                f"Remove #{idx + 1}",
                                key=f"del_cam_{idx}",
                                use_container_width=True
                            ):
                                st.session_state["camera_captures"].pop(idx)
                                st.rerun()
        else:
            st.caption("Webcam is off.")

        if not st.session_state["camera_active"] and st.session_state["camera_captures"]:
            st.markdown(f"**Queued Webcam Photos Ready ({len(st.session_state['camera_captures'])})**")
            q_cols = st.columns(min(4, len(st.session_state["camera_captures"])))
            for idx, item in enumerate(st.session_state["camera_captures"][:4]):
                with q_cols[idx]:
                    st.image(
                        item["bytes"],
                        caption=f"#{idx + 1}",
                        use_container_width=True
                    )

    sources_to_process = []
    for f in uploaded_files:
        sources_to_process.append((f, f.name))

    for item in st.session_state["camera_captures"]:
        sources_to_process.append((io.BytesIO(item["bytes"]), item["name"]))

    if camera_photo is not None:
        current_bytes = camera_photo.getvalue()
        already_added = any(
            item["bytes"] == current_bytes
            for item in st.session_state["camera_captures"]
        )
        if not already_added:
            cam_name = f"webcam_capture_{len(st.session_state['camera_captures']) + 1}_{int(time.time())}.jpg"
            sources_to_process.append((io.BytesIO(current_bytes), cam_name))

    if sources_to_process:
        st.caption(
            f"Total photos queued: {len(sources_to_process)} "
            f"({len(uploaded_files)} uploaded, {len(sources_to_process) - len(uploaded_files)} webcam)"
        )
    else:
        st.caption("Upload/select photos or turn on webcam to capture photos before running analysis.")

    analyse = st.button(
        "Run Pollution Analysis",
        type="primary",
        use_container_width=True,
        disabled=len(sources_to_process) == 0
    )

    if analyse and sources_to_process:
        st.session_state["camera_active"] = False
        st.session_state["cam_counter"] += 1

        reports = []
        results_display = []
        progress = st.progress(0, text="Preparing image analysis...")

        for index, (src, fname) in enumerate(sources_to_process):
            try:
                pil_img = Image.open(src).convert("RGB")
                report_row, display_item = analyze_single_image(
                    pil_img, fname, confidence
                )
                reports.append(report_row)
                results_display.append(display_item)

                progress.progress(
                    (index + 1) / len(sources_to_process),
                    text=f"Analysing image {index + 1} of {len(sources_to_process)}..."
                )

            except Exception as e:
                st.warning(f"Could not analyse {fname}: {e}")

        progress.empty()

        if reports:
            report_df = pd.DataFrame(reports)

            report_df = report_df.sort_values(
                "VSPI (/100)", ascending=False
            ).reset_index(drop=True)

            report_df["Cleanup Priority"] = [
                f"Priority {i + 1}" for i in range(len(report_df))
            ]

            priority_map = {
                row["Image"]: row["Cleanup Priority"]
                for _, row in report_df.iterrows()
            }

            for item in results_display:
                item["priority"] = priority_map[item["filename"]]

            st.session_state["analysis_results"] = results_display
            st.session_state["analysis_report"] = report_df

            st.success(
                f"Analysis complete: {len(reports)} image(s) processed. Webcam is now off."
            )

    results_display = st.session_state.get("analysis_results", [])
    report_df = st.session_state.get("analysis_report")

    if results_display and report_df is not None:
        st.markdown("---")

        st.markdown("""
        <div class="section-kicker">ANALYSIS OUTPUT</div>
        <div class="section-heading">Your pollution assessment</div>
        <div class="section-sub">
            Images are ranked by VSPI, from highest score to lowest.
        </div>
        """, unsafe_allow_html=True)

        total_images = len(report_df)
        total_floaters = int(report_df["Floaters"].sum())
        avg_vspi = float(report_df["VSPI (/100)"].mean())
        max_vspi = float(report_df["VSPI (/100)"].max())

        k1, k2, k3, k4 = st.columns(4)

        cards = [
            (k1, "IMAGES PROCESSED", total_images),
            (k2, "TOTAL FLOATERS", total_floaters),
            (k3, "AVERAGE VSPI", f"{avg_vspi:.1f}"),
            (k4, "HIGHEST VSPI", f"{max_vspi:.1f}")
        ]

        for col, label, value in cards:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-foot">Analysis summary</div>
                </div>
                """, unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs([
            "Detection Gallery",
            "Pollution Insights",
            "Ranked Report"
        ])

        with tab1:
            for item in results_display:
                priority = item["priority"]

                with st.expander(
                    f"{priority}  ·  {item['filename']}",
                    expanded=False
                ):
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.image(
                            item["image"],
                            caption="Original Image",
                            use_container_width=True
                        )

                    with col2:
                        st.image(
                            item["annotated"],
                            caption="AI Floater Detection",
                            use_container_width=True
                        )

                    with col3:
                        st.image(
                            item["heatmap"],
                            caption="Pollution Hotspot Heatmap",
                            use_container_width=True
                        )

                    a, b, c, d = st.columns(4)
                    a.metric("Floaters", item["count"])
                    b.metric("Coverage", f"{item['coverage']:.2f}%")
                    c.metric("Confidence", f"{item['mean_conf']:.2f}%")
                    d.metric("VSPI", f"{item['vspi']:.2f}/100")

                    st.write(
                        f"**Severity:** {item['severity']}  |  "
                        f"**Cleanup ranking:** {priority}"
                    )

        with tab2:
            left, right = st.columns([1.3, 1])

            with left:
                st.markdown("#### VSPI by image")

                fig, ax = plt.subplots(figsize=(9, 5))
                fig.patch.set_facecolor("#101b2b")
                ax.set_facecolor("#101b2b")

                chart_df = report_df.sort_values(
                    "VSPI (/100)", ascending=True
                )

                bars = ax.barh(
                    chart_df["Image"],
                    chart_df["VSPI (/100)"],
                    color="#42e6c3",
                    height=0.6
                )

                ax.set_xlim(0, 100)
                ax.tick_params(colors="#c0d0df", labelsize=8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["bottom"].set_color("#304459")
                ax.spines["left"].set_color("#304459")
                ax.grid(axis="x", color="#263b50", alpha=0.6)
                ax.set_axisbelow(True)

                for bar in bars:
                    ax.text(
                        min(bar.get_width() + 1, 96),
                        bar.get_y() + bar.get_height() / 2,
                        f"{bar.get_width():.1f}",
                        va="center",
                        color="#edf5fc",
                        fontsize=8
                    )

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with right:
                st.markdown("#### Severity distribution")

                severity_counts = (
                    report_df["Severity"]
                    .value_counts()
                    .reindex(["High", "Moderate", "Low"], fill_value=0)
                )

                fig, ax = plt.subplots(figsize=(5, 4))
                fig.patch.set_facecolor("#101b2b")
                ax.set_facecolor("#101b2b")

                nonzero = severity_counts[severity_counts > 0]

                if len(nonzero):
                    ax.pie(
                        nonzero.values,
                        labels=nonzero.index,
                        autopct="%1.0f%%",
                        startangle=90,
                        textprops={"color": "#edf5fc", "fontsize": 10}
                    )
                else:
                    ax.text(
                        0.5, 0.5, "No data",
                        ha="center", va="center", color="white"
                    )

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.markdown("""
            <div class="warning-box">
                <b>Interpretation note:</b> These scores and severity
                categories are based on the current proposed VSPI formula.
                They should not be interpreted as laboratory water quality
                measurements or as a validated environmental standard.
            </div>
            """, unsafe_allow_html=True)

        with tab3:
            st.markdown("#### Cleanup inspection order")
            st.caption(
                "Priority 1 is the image with the highest VSPI in this batch."
            )

            st.dataframe(
                report_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "↓  Download CSV Report",
                data=report_df.to_csv(index=False).encode("utf-8"),
                file_name="pollution_analysis_report.csv",
                mime="text/csv",
                use_container_width=True
            )

        st.markdown("""
        <div class="info-box">
            <b>How to read the report</b><br>
            VSPI ranks images using the project's current scoring formula.
            Cleanup priority is relative to the images in this batch.
            Bounding-box coverage is approximate and does not measure
            calibrated physical surface area.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        VISUAL WATER SURFACE POLLUTION MAPPING SYSTEM · IMAGE & CAMERA MONITORING<br>
        AI predictions can miss objects or produce false detections.
        Review the annotated image before making cleanup decisions.
    </div>
    """, unsafe_allow_html=True)


elif page == "Project Methodology":
    st.markdown("""
    <div class="section-kicker">ABOUT THE SYSTEM</div>
    <div class="section-heading">From image to pollution insight</div>
    <div class="section-sub">
        A visual assessment pipeline for identifying potential floating waste.
    </div>
    """, unsafe_allow_html=True)

    steps = [
        ("01", "Image acquisition", "Upload multiple water-surface images or capture a batch on demand."),
        ("02", "YOLO detection", "The trained model predicts objects belonging to the floater class."),
        ("03", "Coverage estimation", "Detected bounding boxes are combined to estimate image-pixel coverage."),
        ("04", "Hotspot visualization", "Detection locations and confidence values are used to create a visual heatmap."),
        ("05", "VSPI calculation", "The proposed formula combines floater count, coverage and mean detection confidence."),
        ("06", "Cleanup ranking", "Images are ranked from highest VSPI to lowest within the batch.")
    ]

    for number, title, description in steps:
        st.markdown(f"""
        <div class="panel" style="display:flex;gap:18px;align-items:flex-start">
            <div style="font-size:22px;font-weight:800;color:#42e6c3;min-width:38px">
                {number}
            </div>
            <div>
                <div style="font-size:16px;font-weight:800;color:#edf5fc">{title}</div>
                <div style="font-size:13px;line-height:1.7;color:#91a7bc;margin-top:5px">
                    {description}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Important limitations")

    st.markdown("""
    <div class="warning-box">
        <b>One-class detection:</b> The current model detects floaters; it does
        not independently classify plastic, algae, oil or foam.<br><br>
        <b>VSPI:</b> The score is a proposed project-specific index. Its
        formula and thresholds require validation against labelled reference
        data before scientific or operational use.<br><br>
        <b>Coverage:</b> Bounding boxes approximate image coverage and may
        overestimate occupied pixels. They cannot provide physical area
        without suitable calibration.<br><br>
        <b>Heatmap:</b> The heatmap highlights predicted detections; it is
        not a geospatial pollution map.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        VISUAL WATER SURFACE POLLUTION MAPPING SYSTEM · METHODOLOGY & LIMITATIONS
    </div>
    """, unsafe_allow_html=True)
