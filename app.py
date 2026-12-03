import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLO

st.set_page_config(page_title="Deteksi Parkir Kampus", page_icon="🚗", layout="centered")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

VEHICLE_CLASSES = {
    2: "Mobil",
    3: "Motor",
    5: "Bus",
    7: "Truk",
}

model = load_model()

def detect_vehicles(img_bgr, conf_threshold=0.35):
    results = model.predict(img_bgr, conf=conf_threshold, verbose=False)
    annotated = img_bgr.copy()
    counts = {"Mobil": 0, "Motor": 0, "Bus": 0, "Truk": 0}

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        if cls_id in VEHICLE_CLASSES:
            label_name = VEHICLE_CLASSES[cls_id]
            counts[label_name] += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            text = f"{label_name} {conf:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 100), 2)
            cv2.putText(
                annotated,
                text,
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 100),
                2,
            )
    return annotated, counts

def show_metrics_and_image(img_bgr, conf_threshold, kapasitas):
    with st.spinner("Mendeteksi kendaraan..."):
        annotated_bgr, counts = detect_vehicles(img_bgr, conf_threshold)

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    total_kendaraan = sum(counts.values())
    sisa_slot = max(0, kapasitas - total_kendaraan)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Kendaraan", total_kendaraan)
    col2.metric("Sisa Slot", sisa_slot)
    col3.metric("Mobil", counts["Mobil"])
    col4.metric("Motor", counts["Motor"])

    st.image(annotated_rgb, caption="Hasil Deteksi Kendaraan", use_container_width=True)

st.title("🚗 Deteksi Kendaraan Parkir Kampus")

with st.sidebar:
    st.header("Pengaturan Parkir")
    kapasitas = st.number_input("Total Kapasitas Slot Parkir", min_value=1, value=20, step=1)
    conf_threshold = st.slider("Tingkat Keyakinan Deteksi", 0.1, 0.9, 0.35, 0.05)

tab1, tab2, tab3 = st.tabs(["📸 Kamera HP/Laptop", "🎥 Live Video", "🖼️ Upload Foto"])

with tab1:
    st.write("Cocok untuk HP: arahkan kamera ke area parkir lalu tekan tombol foto.")
    cam_photo = st.camera_input("Ambil foto dari kamera")
    if cam_photo is not None:
        image = Image.open(cam_photo).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        show_metrics_and_image(img_bgr, conf_threshold, kapasitas)

with tab2:
    st.write("Klik **START** (disarankan pakai Wi-Fi dan buka lewat link HTTPS Streamlit Cloud).")

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        annotated_bgr, counts = detect_vehicles(img_bgr, conf_threshold)
        total = sum(counts.values())
        sisa = max(0, kapasitas - total)

        cv2.putText(
            annotated_bgr,
            f"Terdeteksi: {total} | Sisa Slot: {sisa}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 0),
            2,
        )
        return av.VideoFrame.from_ndarray(annotated_bgr, format="bgr24")

    webrtc_streamer(
        key="parkir-live",
        video_frame_callback=video_frame_callback,
        media_stream_constraints={
            "video": {"facingMode": "environment"},
            "audio": False,
        },
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )

with tab3:
    uploaded_file = st.file_uploader("Pilih foto area parkir (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        show_metrics_and_image(img_bgr, conf_threshold, kapasitas)