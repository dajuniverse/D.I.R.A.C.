import cv2

print("🔍 새로운 카메라 구성을 탐색합니다...")

for index in range(5):
    # Iriun과 DroidCam 모두 DSHOW 옵션으로 잘 잡힙니다
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ 번호 {index}: 화면 나옴! (해상도: {frame.shape[1]}x{frame.shape[0]})")
            # 확인용 창 띄우기
            cv2.imshow(f"CAM {index}", frame)
            cv2.waitKey(1000) # 1초간 보여줌
            cv2.destroyWindow(f"CAM {index}")
        else:
            print(f"❌ 번호 {index}: 연결 실패")
    else:
        print(f"❌ 번호 {index}: 장치 없음")
    
    cap.release()

print("\n🚀 확인된 번호 3개를 CAM_SOURCES = [...] 에 넣으세요!")