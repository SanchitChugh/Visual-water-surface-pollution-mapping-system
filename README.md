🌊 Visual Water Surface Pollution Mapping System

An end-to-end Computer Vision and Environmental Informatics web application that detects visible floating pollutants on water surfaces, localizes affected regions, estimates impacted surface area, ranks sites by Cleanup Inspection Priority, generates visual pollution insights, and computes a Visual Surface Pollution Index (VSPI) through an interactive Streamlit dashboard.

🔗 Live Application: waterpollutionmap.streamlit.app

📌 Problem Statement

Visible surface pollution poses a direct threat to rivers, lakes, and urban water bodies. Traditional manual inspection is slow, labor-intensive, and difficult to scale across large water networks. However, a standard camera image captures rich visual cues about what is floating on the surface and where pollution is concentrated—enabling automated, low-cost surface monitoring and prioritized cleanup action.

🎯 Project Objectives

1. Detect visible floating pollution on water surfaces using deep learning object detection (best_floater_model.pt).

2. Localize polluted regions with bounding-box coordinates and detection confidence scores.

3. Estimate the percentage of affected visible water surface area (Approx Coverage %).

4. Quantify overall surface severity using a standardized Visual Surface Pollution Index (VSPI / 100).

5. Prioritize cleanup operations by ranking inspected locations from highest to lowest VSPI (Cleanup Priority).

6. Visualize batch-level severity distributions and pollution trends via an interactive analytics dashboard.

📸 Sample Outputs & Dashboard Results

1. Pollution Assessment Summary & Detection Gallery

Batch inference overview displaying Images Processed (3), Total Floaters Detected (32), Average VSPI (53.3), and Highest VSPI (76.6), ranked automatically by cleanup priority.

<img width="641" height="376" alt="image" src="https://github.com/user-attachments/assets/e8aae363-9e4e-44da-a243-eee0a8651112" />


2. Automated Cleanup Inspection Order & CSV Export

Quantitative breakdown per image with floater count, approximate surface coverage, mean confidence, VSPI (/100), severity tier, and downloadable CSV Report.

<img width="641" height="376" alt="image" src="https://github.com/user-attachments/assets/b1070bdd-01e6-4f83-99e6-0ac905f6ad57" />


3. Visual Pollution Insights (VSPI Comparison & Severity Distribution)

Comparative horizontal bar chart of VSPI by image alongside overall batch Severity Distribution (33% High, 67% Moderate).

<img width="641" height="376" alt="image" src="https://github.com/user-attachments/assets/76f91acd-6078-4117-8905-30042b856f79" />


⚙️ End-to-End System Architecture & Pipeline

<img width="1344" height="756" alt="image" src="https://github.com/user-attachments/assets/c097d5b8-f936-4787-ad50-8894164fc996" />


1. Image Input: Upload single or batch water surface images (JPG/PNG) via Streamlit.

2. Preprocessing: Image resizing and format preparation using OpenCV & Pillow.

3. Object Detection: Inference powered by custom-trained YOLO weights (best_floater_model.pt).

4. Floater Analysis: Extracts object counts, bounding boxes, and mean confidence scores.

5. Area Coverage Estimation: Computes approximate visible surface coverage (%) affected by debris.

6. Insights & Analytics: Generates comparative VSPI bar plots and severity distribution charts.

7. VSPI & Priority Ranking: Computes a 0–100 Visual Surface Pollution Index, assigns severity (Low / Moderate / High), and ranks
   images into a Cleanup Inspection Order with 1-click CSV Report download.


📂 Repository Structure

Visual-water-surface-pollution-mapping-system/
├── app.py                   # Main Streamlit web application, VSPI engine & dashboard UI
├── best_floater_model.pt    # Custom-trained YOLO weights for floating debris detection
├── requirements.txt         # Python dependencies (Streamlit, Ultralytics-headless, etc.)
├── packages.txt             # Linux system libraries (libgl1, libglib2.0-0) for cloud deployment
├── assets/                  # Logo and sample dashboard output screenshots
└── README.md                # Project documentation



🛠️ Tech Stack

Deep Learning & Computer Vision: Ultralytics YOLO, PyTorch, OpenCV (opencv-python-headless), Pillow

Data Processing & Visualization: NumPy, Pandas, Matplotlib

Frontend & Cloud Deployment: Streamlit Community Cloud



🚀 Run Locally

Clone the repository:

git clone https://github.com/SanchitChugh/Visual-water-surface-pollution-mapping-system.git
cd Visual-water-surface-pollution-mapping-system


Install dependencies:

pip install -r requirements.txt


Launch the Streamlit app:

streamlit run app.py
