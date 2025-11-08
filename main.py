from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')

results = model("2.jpg")

# Get image with detections
result_image = results[0].plot()

cv2.namedWindow('Detections', cv2.WINDOW_NORMAL)
cv2.imshow('Detections', result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()