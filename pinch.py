import cv2
import mediapipe as mp
import math
import pyautogui
import numpy as np
import time

# === ⚙️ 설정값 ===
MIN_SMOOTH = 0.05    
MAX_SMOOTH = 0.5     
SPEED_THRESHOLD = 50 

CLICK_THRESHOLD = 15       
SNIPER_THRESHOLD = 60      
FREEZE_THRESHOLD = 20      
DRAG_START_THRESHOLD = 35  

RESET_THRESHOLD = 30       
RESET_LOCK_TIME = 0.8      
SNIPER_EXIT_SPEED = 10     

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False 

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0) 

prev_x, prev_y = screen_w // 2, screen_h // 2
pinch_active = False
drag_active = False
hand_start_x, hand_start_y = 0, 0 
offset_x, offset_y = 0, 0
reset_start_time = 0

print("⚓ v13 영점 조절 픽스 (리셋 중 커서 고정)")

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    # img = cv2.flip(img, 1)
    h, w, c = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lm = handLms.landmark
            
            x4, y4 = int(lm[4].x * w), int(lm[4].y * h)
            x8, y8 = int(lm[8].x * w), int(lm[8].y * h)
            x12, y12 = int(lm[12].x * w), int(lm[12].y * h)

            frame_r = 100
            raw_x = np.interp(x8, (frame_r, w - frame_r), (0, screen_w))
            raw_y = np.interp(y8, (frame_r, h - frame_r), (0, screen_h))

            # --- [1] 리셋 로직 (먼저 계산) ---
            dist_reset = math.hypot(x12 - x4, y12 - y4)
            is_resetting = False # 현재 리셋 동작 중인지 확인용 플래그

            if dist_reset < RESET_THRESHOLD:
                is_resetting = True # ★ 리셋 중임!
                
                if reset_start_time == 0: reset_start_time = time.time()
                elapsed = time.time() - reset_start_time
                
                if elapsed > RESET_LOCK_TIME:
                    # 시간이 차면 -> 현재 내 손 위치(raw_x)를 화면 중앙(screen_w/2)으로 맞춤
                    offset_x = (screen_w / 2) - raw_x
                    offset_y = (screen_h / 2) - raw_y
                    prev_x, prev_y = screen_w // 2, screen_h // 2
                    
                    cv2.putText(img, "RESET COMPLETE!", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    reset_start_time = 0
                else:
                    progress = int((elapsed / RESET_LOCK_TIME) * 100)
                    cv2.putText(img, f"HOLD TO ZERO.. {progress}%", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    # 리셋 중일 때 시각적 표시 (노란 원)
                    cv2.circle(img, (x12, y12), 20, (0, 255, 255), 2)
            else:
                reset_start_time = 0
                is_resetting = False

            # --- [2] 이동 로직 ---
            target_x = raw_x + offset_x
            target_y = raw_y + offset_y
            
            dist_pinch = math.hypot(x8 - x4, y8 - y4)
            dist_move = math.hypot(target_x - prev_x, target_y - prev_y)

            # Move Factor 계산
            move_factor = 1.0
            
            # ★★★ [핵심 수정] 리셋 중이면 커서를 절대 움직이지 않음 (0.0) ★★★
            if is_resetting:
                move_factor = 0.0
                cv2.putText(img, "CURSOR FROZEN", (x8, y8-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            elif drag_active or dist_move > SNIPER_EXIT_SPEED:
                move_factor = 1.0
            elif dist_pinch < FREEZE_THRESHOLD:
                move_factor = 0.0 
            elif dist_pinch < SNIPER_THRESHOLD:
                move_factor = (dist_pinch - FREEZE_THRESHOLD) / (SNIPER_THRESHOLD - FREEZE_THRESHOLD)

            # 최종 좌표 계산
            alpha = np.interp(dist_move, (0, SPEED_THRESHOLD), (MAX_SMOOTH, MIN_SMOOTH))
            
            final_x = prev_x + (target_x - prev_x) * alpha * move_factor
            final_y = prev_y + (target_y - prev_y) * alpha * move_factor

            try: pyautogui.moveTo(final_x, final_y)
            except: pass
            
            prev_x, prev_y = final_x, final_y

            # --- [3] 클릭 로직 ---
            if dist_pinch < CLICK_THRESHOLD:
                if not pinch_active:
                    pyautogui.mouseDown()
                    pinch_active = True
                    drag_active = False
                    hand_start_x, hand_start_y = target_x, target_y 
                
                if pinch_active and not drag_active:
                    hand_move_dist = math.hypot(target_x - hand_start_x, target_y - hand_start_y)
                    if hand_move_dist > DRAG_START_THRESHOLD:
                        drag_active = True

                status = "DRAG" if drag_active else "CLICK"
                color = (255, 0, 255) if drag_active else (0, 255, 0)
                cv2.circle(img, (x8, y8), 15, color, cv2.FILLED)
                cv2.putText(img, status, (x8, y8), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            else:
                if pinch_active:
                    pyautogui.mouseUp()
                    pinch_active = False
                    drag_active = False
                
                cv2.circle(img, (x8, y8), 10, (0, 0, 255), cv2.FILLED)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("v13 Zeroing Fix", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()