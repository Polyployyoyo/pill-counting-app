import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import tempfile

# --- ตั้งค่าหน้าเว็บ ---
st.set_page_config(page_title="Pill Counter AI", page_icon="💊", layout="centered")


# --- โหลดโมเดล (Cache ไว้เพื่อให้โหลดเร็วขึ้นในการรันครั้งต่อไป) ---
@st.cache_resource
def load_model():
    # สมมติว่าไฟล์โมเดลชื่อ count_pill_model.pt อยู่ในโฟลเดอร์เดียวกัน
    # หากไม่มีไฟล์จริง จะมีการแจ้งเตือน error
    try:
        model = YOLO("count_pill_model.pt")
        return model
    except Exception as e:
        st.error(f"ไม่พบไฟล์โมเดล หรือไฟล์เสียหาย: {e}")
        return None


model = load_model()


def preprocess_for_model(image_input):
    """
    จำลองขั้นตอน Preprocessing ให้เหมือนตอน Train:
    1. Grayscale
    2. Histogram Equalization
    """
    # แปลงเป็น numpy array (ถ้ามาจาก PIL)
    img_array = np.array(image_input)

    # ตรวจสอบว่าเป็นภาพสีหรือไม่ ถ้าใช่ให้แปลงเป็น Grayscale
    if len(img_array.shape) == 3:
        gray_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray_img = img_array

    # --- ทำตาม Setting ในภาพ ---

    # 1. Apply Histogram Equalization (Auto-Adjust Contrast)
    equ_img = cv2.equalizeHist(gray_img)

    # 2. แปลงกลับเป็น 3 Channels (RGB/BGR)
    # เหตุผล: ถึงจะเป็นขาวดำ แต่โมเดล YOLO มาตรฐานมักต้องการ Input เป็น 3 Channels
    # การทำแบบนี้คือการทำให้ R=G=B (ภาพยังดูเป็นขาวดำเหมือนเดิม แต่โครงสร้างข้อมูลถูกต้อง)
    final_img = cv2.cvtColor(equ_img, cv2.COLOR_GRAY2BGR)

    return final_img


# --- ฟังก์ชันวาดภาพสำหรับโหมดภาพนิ่ง (กรอบ + ตัวเลข) ---
def process_static_image(image_input, model):
    # 1. เตรียมภาพ
    original_img_array = np.array(image_input)
    model_input_img = preprocess_for_model(image_input)

    # 2. Run Model
    results = model(model_input_img, conf=0.5)

    # 3. เตรียมตัวแปรวาดผลลัพธ์
    annotated_img = original_img_array.copy()
    detected_objects = []

    # --- Step A: เก็บข้อมูลทั้งหมดก่อน ---
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1

            detected_objects.append(
                {
                    "coords": (x1, y1, x2, y2),
                    "center": (center_x, center_y),
                    "width": width,
                    "height": height,
                }
            )

    # --- Step B: เรียงลำดับ (บน->ล่าง, ซ้าย->ขวา) ---
    detected_objects.sort(key=lambda obj: (obj["center"][1], obj["center"][0]))

    # --- Step C: คำนวณขนาด Font กลาง (Global Font Size) ---
    if len(detected_objects) > 0:
        # หาความสูงของเม็ดที่ "เตี้ยที่สุด" ในภาพ
        min_height = min(obj["height"] for obj in detected_objects)

        # คำนวณ Scale จากเม็ดที่เล็กที่สุดนี้
        font_scale = min_height / 45.0  # ปรับเลข 45 ได้ถ้าต้องการตัวใหญ่/เล็กกว่านี้
        if font_scale < 0.6:
            font_scale = 0.6  # กันไม่ให้เล็กจนอ่านไม่ออก

        # คำนวณความหนาเส้น
        thickness = int(font_scale * 2)
        if thickness < 1:
            thickness = 1
    else:
        # กรณีไม่เจออะไรเลย ให้ใช้ค่า default กัน error
        font_scale = 1.0
        thickness = 2

    # --- Step D: วาดผลลัพธ์โดยใช้ขนาดเท่ากันหมด ---
    count = 0
    for item in detected_objects:
        count += 1
        x1, y1, x2, y2 = item["coords"]

        # วาดกรอบ
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # คำนวณตำแหน่งตัวเลข (ใช้ font_scale ตัวเดียวกันทุกเม็ด)
        text = str(count)
        center_x, center_y = int(item["center"][0]), int(item["center"][1])

        text_size = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )[0]
        text_x = center_x - text_size[0] // 2
        text_y = center_y + text_size[1] // 2

        # วาดตัวเลข
        cv2.putText(
            annotated_img,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 255),
            thickness,
        )

    return annotated_img, count


# --- Class สำหรับประมวลผลวิดีโอ Real-time ---
class VideoProcessor(VideoTransformerBase):
    def transform(self, frame):
        # ภาพที่เข้ามาจากกล้อง (เป็นภาพสี)
        img_color = frame.to_ndarray(format="bgr24")

        if model is not None:
            # 1. แปลงเป็นขาวดำเพื่อส่งให้ Model
            processed_frame = preprocess_for_model(img_color)

            # 2. ให้ Model ทำนายจากภาพขาวดำ
            results = model(processed_frame, conf=0.5)
            count = 0

            # 3. วาดผลลัพธ์ลงบน "img_color" (ภาพสีต้นฉบับ)
            # เราไม่ต้อง copy ก็ได้เพราะวาดทับเฟรมเดิมส่งกลับไปเลย
            annotated_frame = img_color

            for r in results:
                boxes = r.boxes
                for box in boxes:
                    count += 1
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)

                    # คำนวณขนาดจุด (Radius) ตามขนาดเม็ดยา
                    box_width = x2 - x1
                    radius = int(box_width / 8)  # จุดขนาด 1/8 ของความกว้างยา
                    if radius < 3:
                        radius = 3

                    # วาดจุดวงกลม (สีแดง BGR: 0, 0, 255)
                    cv2.circle(
                        annotated_frame, (center_x, center_y), radius, (0, 0, 255), -1
                    )

            # แสดงยอดรวมมุมจอ
            cv2.putText(
                annotated_frame,
                f"Total: {count}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (255, 0, 0),
                3,
            )

            return annotated_frame

        return img_color


# --- ส่วน User Interface (UI) ---

st.title("💊 Pill Counter AI")
st.markdown("ระบบนับเม็ดยาอัจฉริยะ รองรับทั้งภาพถ่ายและกล้องสด")

# Sidebar เมนูเลือกโหมด
mode = st.sidebar.radio(
    "เลือกโหมดการใช้งาน", ["📸 อัปโหลด / ถ่ายภาพ", "📹 Real-time Camera"]
)

if mode == "📸 อัปโหลด / ถ่ายภาพ":
    st.header("โหมดวิเคราะห์ภาพนิ่ง")
    st.write("เลือกอัปโหลดไฟล์ภาพ หรือใช้กล้องถ่ายภาพนิ่ง")

    # สร้าง Tab แยกย่อยให้ดูสะอาดตา
    tab1, tab2 = st.tabs(["Upload Image", "Take Photo"])

    image_file = None

    with tab1:
        uploaded_file = st.file_uploader("เลือกไฟล์รูปภาพ...", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            image_file = Image.open(uploaded_file)

    with tab2:
        camera_file = st.camera_input("ถ่ายภาพ")
        if camera_file:
            image_file = Image.open(camera_file)

    # ประมวลผลเมื่อมีภาพเข้ามา
    if image_file is not None and model is not None:
        st.divider()
        st.subheader("ผลการนับจำนวน")

        with st.spinner("กำลังนับเม็ดยา..."):
            # เรียกฟังก์ชันประมวลผล
            result_img, total_count = process_static_image(image_file, model)

            # แสดงภาพผลลัพธ์
            st.image(result_img, caption="ผลลัพธ์การตรวจจับ", use_container_width=True)

            # สรุปจำนวนข้างล่างภาพ
            st.success(f"✅ นับได้ทั้งหมด: **{total_count}** เม็ด")

elif mode == "📹 Real-time Camera":
    st.header("โหมดตรวจจับแบบ Real-time")
    st.warning("หมายเหตุ: ความเร็วขึ้นอยู่กับประสิทธิภาพของเครื่องคอมพิวเตอร์")

    if model is not None:
        # ใช้ streamlit-webrtc เพื่อเปิดกล้องบน Browser
        ctx = webrtc_streamer(
            key="pill-counter",
            video_processor_factory=VideoProcessor,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False},
        )

        # คำอธิบายเพิ่มเติม
        st.info("ระบบจะแสดงจุดสีแดงตรงกลางเม็ดยา และแสดงยอดรวมที่มุมซ้ายบนของวิดีโอ")
