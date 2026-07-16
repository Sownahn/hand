import cv2
import mediapipe as mp
import math

# Gọi trực tiếp module từ nhân hệ thống của MediaPipe
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_draw

# Khởi tạo bộ nhận diện 2 bàn tay với độ tin cậy cao hơn để tránh mất ngón
hands = mp_hands.Hands(
    max_num_hands=2, 
    min_detection_confidence=0.8, # Tăng lên 0.8 để bắt khung tay chắc chắn hơn
    min_tracking_confidence=0.8
)

cap = cv2.VideoCapture(0)
tip_ids = [4, 8, 12, 16, 20]

print("Đang chạy... Nhấn phím 'q' để THOÁT.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Lỗi kết nối Camera.")
        break

    # Lật ảnh để người dùng soi gương tự nhiên
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            
            # Vẽ các đường nối xương
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Lấy danh sách tọa độ thực tế (pixel)
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])

            if len(lm_list) != 0:
                fingers = []

                # Tính khoảng cách từ Đầu ngón cái (4) đến Gốc ngón út (17)
                d_tip_to_pinky_base = math.hypot(lm_list[4][1] - lm_list[17][1], lm_list[4][2] - lm_list[17][2])
                
                # Tính khoảng cách từ Khớp dưới ngón cái (2) đến Gốc ngón út (17) làm mốc chuẩn tỉ lệ
                d_joint_to_pinky_base = math.hypot(lm_list[2][1] - lm_list[17][1], lm_list[2][2] - lm_list[17][2])
                
                # Nếu khoảng cách từ đầu ngón cái xa hơn khớp gốc của nó so với ngón út -> Ngón cái đang mở
                if d_tip_to_pinky_base > d_joint_to_pinky_base:
                    fingers.append(1)
                else:
                    fingers.append(0)


                for id in range(1, 5):
                    # So đỉnh ngón (8, 12, 16, 20) với khớp ngay bên dưới nó (6, 10, 14, 18)
                    # Khi đưa lòng bàn tay thẳng vào cam, tọa độ Y của đỉnh luôn nhỏ hơn khớp dưới
                    if lm_list[tip_ids[id]][2] < lm_list[tip_ids[id] - 2][2]:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                total_fingers = fingers.count(1)

                if lm_list[17][1] > lm_list[5][1]:
                    real_hand = "Phai"
                else:
                    real_hand = "Trai"

                # Hiển thị thông tin bám theo cổ tay
                wrist_x, wrist_y = lm_list[0][1], lm_list[0][2]
                cv2.putText(frame, f'{real_hand}: {total_fingers}', (wrist_x - 40, wrist_y - 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Sua loi nguoc tay & Nhan dien du 5 ngon", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()