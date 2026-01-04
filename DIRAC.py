import cv2
import mediapipe as mp
import numpy as np
import math
from threading import Thread
import time
import os

# ==========================================
# [설정] 프로젝트 정보 & 카메라 설정
# ==========================================
PROJECT_NAME = "D.I.R.A.C. PHASE 1"
VERSION = "Final (Y-Flip Fixed)"
CAMERA_INDEX = 0  # 사용할 카메라 번호

# 3D 윈도우 초기 크기
WIN_W, WIN_H = 800, 600
WINDOW_NAME = f"{PROJECT_NAME} - {VERSION}"

# ==========================================
# [모듈 1] 고속 카메라 엔진 (단일 스레드)
# ==========================================
class SingleCamera:
    def __init__(self, src=0):
        self.src = src
        self.cap = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)
        
        # 해상도 설정 (HD급으로 시도)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        if not self.cap.isOpened():
            print(f"❌ 카메라 {src}번을 열 수 없습니다.")
            self.active = False
        else:
            print(f"✅ 카메라 {src}번 연결 성공!")
            self.active = True
            
        self.frame = None
        self.stopped = False
        self.t = Thread(target=self.update, args=())
        self.t.daemon = True
        self.t.start()

    def update(self):
        while True:
            if self.stopped: return
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()

# ==========================================
# [모듈 2] 커스텀 3D 렌더링 엔진 (Y축 반전 적용됨)
# ==========================================
class Engine3D:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.angle_y = 0  # 회전 각도
        self.mp_conn = mp.solutions.hands.HAND_CONNECTIONS

    def update_size(self, w, h):
        self.w = w
        self.h = h

    def rotate(self, x, y, z):
        # Y축 회전 행렬
        rad = math.radians(self.angle_y)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        new_x = x * cos_a - z * sin_a
        new_z = x * sin_a + z * cos_a
        return new_x, y, new_z

    def project(self, x, y, z):
        # 3D -> 2D 투영
        scale = min(self.w, self.h) * 0.8
        cam_dist = 4.0 
        
        factor = scale / (z + cam_dist)
        px = int(x * factor + self.w / 2)
        # 화면 좌표계(Y가 아래로 증가)와 수학 좌표계(Y가 위로 증가)를 맞추기 위해 -y 사용
        py = int(-y * factor + self.h / 2) 
        size = int(max(3, 40 / (z + cam_dist)))
        return px, py, size, z

    def render(self, hands_list):
        canvas = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        
        # 바닥 그리드
        cv2.line(canvas, (0, self.h//2 + 100), (self.w, self.h//2 + 100), (30, 30, 30), 1)
        
        all_points = []
        all_bones = []

        for h_idx, hand_lms in enumerate(hands_list):
            color_base = (50, 50, 255) if h_idx == 0 else (50, 255, 50)
            hand_points = {}

            for i, lm in enumerate(hand_lms.landmark):
                # 1. 정규 좌표 -> 3D 공간 좌표 변환
                
                raw_x = (lm.x - 0.5) * 4.0  # 좌우
                
                # [핵심 수정] Y축 방향 반전!
                # MediaPipe는 위가 0, 아래가 1이지만
                # 우리는 위가 +, 아래가 -인 좌표계를 원하므로 순서를 뒤집습니다.
                raw_y = (0.5 - lm.y) * 4.0  
                
                raw_z = lm.z * 5.0          # 깊이
                
                # 2. 회전 적용
                rx, ry, rz = self.rotate(raw_x, raw_y, raw_z)
                
                # 3. 화면 투영
                px, py, s, d = self.project(rx, ry, rz)
                
                all_points.append([px, py, s, d, color_base])
                hand_points[i] = (px, py, d)

            # 뼈대 생성
            for start, end in self.mp_conn:
                if start in hand_points and end in hand_points:
                    p1 = hand_points[start]
                    p2 = hand_points[end]
                    b_color = (color_base[0]//2, color_base[1]//2, 150)
                    all_bones.append(((p1[0], p1[1]), (p2[0], p2[1]), p1[2], b_color))

        # 그리기 (Painter's Algorithm)
        # 1. 뼈대
        for p1, p2, depth, color in all_bones:
            cv2.line(canvas, p1, p2, color, 2)

        # 2. 관절 (깊이 정렬)
        all_points.sort(key=lambda x: x[3], reverse=True)
        for px, py, s, d, c in all_points:
            shade = np.clip(1.0 - (d * 0.3), 0.3, 1.0)
            final_c = (int(c[0]*shade), int(c[1]*shade), int(c[2]*shade))
            
            cv2.circle(canvas, (px, py), s, final_c, -1)
            cv2.circle(canvas, (px-1, py-1), max(1, s//3), (255, 255, 255), -1)

        # UI 표시
        cv2.putText(canvas, PROJECT_NAME, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(canvas, f"Ver: {VERSION}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        controls = "[R]: Rotate  [S]: Screenshot  [Q]: Quit"
        cv2.putText(canvas, controls, (20, self.h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
        cv2.putText(canvas, f"Angle: {self.angle_y}", (self.w - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1)

        return canvas

# ==========================================
# [실행 부] 메인 루프
# ==========================================
def main():
    cam = SingleCamera(CAMERA_INDEX)
    if not cam.active:
        return

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WIN_W, WIN_H)
    
    engine = Engine3D(WIN_W, WIN_H)
    
    print(f"\n🚀 {PROJECT_NAME} 가동 시작 (Y축 반전 적용됨)")

    while True:
        frame = cam.read()
        if frame is None: continue

        # 이미지 좌우 반전 (거울 모드)
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        
        # 창 크기 업데이트
        try:
            rect = cv2.getWindowImageRect(WINDOW_NAME)
            if rect: engine.update_size(rect[2], rect[3])
        except: pass

        # 렌더링
        if results.multi_hand_landmarks:
            output_img = engine.render(results.multi_hand_landmarks)
        else:
            output_img = engine.render([])
            cx, cy = engine.w // 2, engine.h // 2
            cv2.putText(output_img, "WAITING FOR HAND...", (cx - 120, cy), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)

        cv2.imshow(WINDOW_NAME, output_img)
        
        # 키보드 입력
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            engine.angle_y = (engine.angle_y + 90) % 360
        elif key == ord('s'):
            ts = time.strftime("%Y%m%d_%H%M%S")
            fname = f"DIRAC_Phase1_Fixed_{ts}.png"
            cv2.imwrite(fname, output_img)
            print(f"📸 스크린샷 저장: {fname}")
            flash = np.full(output_img.shape, 255, dtype=np.uint8)
            cv2.imshow(WINDOW_NAME, flash)
            cv2.waitKey(50)

    cam.stop()
    cv2.destroyAllWindows()
    print(f"\n🛑 {PROJECT_NAME} 종료.")

if __name__ == "__main__":
    main()