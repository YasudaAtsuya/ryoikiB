import cv2
import math
from ultralytics import YOLO

model = YOLO("best260408.pt")

video_path = "ex9-26.mp4"
cap = cv2.VideoCapture(video_path)

prev_centers = {}
frame_count = 0
stationary_count = 0
snap_frames = []

while cap.isOpened():
    success, frame = cap.read()

    if success:
        frame_count += 1

        results = model.track(
            frame,
            persist=True,
            conf=0.1,
            imgsz=960,
            tracker="bytetrack.yaml"
        )

        boxes = results[0].boxes
        current_centers = {}
        moving_count = 0

        if boxes is not None and boxes.id is not None:
            for box in boxes:
                cls = int(box.cls[0])

                if cls != 0:
                    continue

                track_id = int(box.id[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                current_centers[track_id] = (cx, cy)

                if track_id in prev_centers:
                    px, py = prev_centers[track_id]

                    distance = math.sqrt(
                        (cx - px) ** 2 + (cy - py) ** 2
                    )

                    if distance >= 2:
                        color = (0, 0, 255)
                        moving_count += 1
                    else:
                        color = (0, 255, 0)
                else:
                    color = (0, 255, 0)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    thickness=3
                )

        prev_centers = current_centers

        if moving_count >= 3:
            message = "TEAM MOVING"

            if stationary_count >= 30:
                snap_frames.append(frame_count)
                print("SNAP FRAME:", frame_count)
                message = "TEAM MOVING - SNAP"

            stationary_count = 0

        else:
            message = "TEAM STATIONARY"
            stationary_count += 1

        h, w = frame.shape[:2]

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2

        (text_w, text_h), baseline = cv2.getTextSize(
            message, font, font_scale, thickness
        )

        cv2.putText(
            frame,
            message,
            (w - text_w - 20, 40),
            font,
            font_scale,
            (0, 0, 255),
            thickness
        )

        cv2.imshow("Helmet Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()

print("Snap frames:", snap_frames)