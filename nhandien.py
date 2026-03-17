import cv2
import numpy as np
import os
import mediapipe as mp
import tensorflow as tf
from PIL import ImageFont, ImageDraw, Image
import time
from collections import Counter

# ==========================================
# 1. ĐỊNH NGHĨA LỚP CUSTOM (BẮT BUỘC)
# ==========================================
@tf.keras.utils.register_keras_serializable()
class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, sequence_length, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.pos_emb = tf.keras.layers.Embedding(input_dim=sequence_length, output_dim=embed_dim)
        self.sequence_length = sequence_length
        self.embed_dim = embed_dim

    def call(self, inputs):
        length = tf.shape(inputs)[1]
        positions = tf.range(start=0, limit=length, delta=1)
        return inputs + self.pos_emb(positions)

    def get_config(self):
        config = super().get_config()
        config.update({"sequence_length": self.sequence_length, "embed_dim": self.embed_dim})
        return config

# ==========================================
# 2. HÀM HỖ TRỢ (TIẾNG VIỆT & KEYPOINTS)
# ==========================================
def cv2_write_vietnamese(img, text, position, font_size=25, color=(255, 255, 255)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose[:24], lh, rh])

# ==========================================
# 3. KHỞI TẠO MÔ HÌNH & THIẾT BỊ
# ==========================================
print("⏳ Đang nạp mô hình AI...")
model = tf.keras.models.load_model('transformer_sign_lang.keras', custom_objects={'PositionalEmbedding': PositionalEmbedding})
actions = np.load('actions.npy')

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Biến quản lý trạng thái
sequence = []
predictions_history = []
current_action = ""
last_time_detected = 0
display_duration = 5 
threshold = 0.5 # Độ tin cậy tối thiểu

cap = cv2.VideoCapture(0)

# ==========================================
# 4. VÒNG LẶP NHẬN DIỆN CHÍNH
# ==========================================
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Vẽ các điểm mốc (Pose + Hands)
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # Xử lý Logic AI
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-60:] # Lấy 60 khung hình gần nhất

        if len(sequence) == 60:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            max_idx = np.argmax(res)
            confidence = res[max_idx]

            # Bộ lọc chống nhảy (Voting)
            if confidence > threshold:
                predictions_history.append(actions[max_idx])
            else:
                predictions_history.append("None")

            predictions_history = predictions_history[-15:] # Xét 15 kết quả gần nhất
            most_common = Counter(predictions_history).most_common(1)
            prediction_name, count = most_common[0]

            # Xác nhận hiển thị (Nếu cử chỉ xuất hiện > 10/15 lần đoán)
            if count > 10 and prediction_name != "None":
                current_action = prediction_name
                last_time_detected = time.time()

        # Hiển thị kết quả Tiếng Việt trong 5 giây
        if (time.time() - last_time_detected) < display_duration and current_action != "":
            cv2.rectangle(image, (0, 0), (640, 50), (245, 117, 16), -1)
            display_text = f"CỬ CHỈ: {current_action}"
            image = cv2_write_vietnamese(image, display_text, (15, 12))

        cv2.imshow('He thong nhan dien ngon ngu ky hieu', image)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()