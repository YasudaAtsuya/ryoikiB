
import cv2
from ultralytics import YOLO

model = YOLO("best260408.pt")
print(model.names)

video_path = "ex5-26.mp4"
cap = cv2.VideoCapture(video_path)

frame_count = 0

while cap.isOpened():

    success, frame = cap.read()

    if success:
        frame_count += 1
        count = 0

        results = model.track(
            frame,
            persist=True,
            conf=0.05,
            imgsz=1280
        )

        boxes = results[0].boxes

        for box in boxes:
            cls = int(box.cls[0])

            if cls == 0:
                count += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    thickness=3
                )

        if frame_count % 30 == 0:
            print(f"{frame_count}フレーム: {count}個")

        # 結果を表示
        cv2.imshow("Helmet Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    else:
        break

cap.release()
cv2.destroyAllWindows()
