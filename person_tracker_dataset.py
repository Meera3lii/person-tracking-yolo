from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

# Set the path to your image folder here
img_folder = "path/to/your/dataset/images"

image_files = sorted([
    f for f in os.listdir(img_folder)
    if f.lower().endswith(".jpg")
])
for image_name in image_files:
    image_path = os.path.join(img_folder, image_name)
    frame = cv2.imread(image_path)
    frame = cv2.resize(frame, (640, 384))

    if frame is None:
        print(f"Failed to read {image_name}")
        continue

    results = model.track(
        source=frame,
        classes=[0],
        tracker="bytetrack.yaml",
        persist=True,
        imgsz=416,
        conf = 0.35
    )
    annotated_frame = results[0].plot()
    cv2.imshow("Person Tracking", annotated_frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()