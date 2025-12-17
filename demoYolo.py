import cv2
import numpy as np
from time import time
import torch.backends.cudnn as cudnn
import torch
import numpy as np
from ultralytics import YOLO
import cv2
from detection import detect_faces
from PIL import Image
import time

def get_model(weights):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = 'mps' if torch.backends.mps.is_available() else device
    
    if device == 'cuda': cudnn.benchmark = True
    
    model = YOLO(weights)                
    model.to(device)
    return model

    
# Initialize YOLO on GPU device.
# detector = get_model('yolov8m_200e.pt')
# total = []
# first_time =  time()
# cap = cv2.VideoCapture(0)
# while cap.isOpened():
#     success, image = cap.read()
#     if not success:
#         break
    
#     start_time = time()

#     # Detect faces
#     crops, boxes, scores, cls = detect_faces(detector, [Image.fromarray(image)], box_format='xywh', th=0.4)

#     # Count faces
#     num_faces = len(boxes[0]) if boxes and len(boxes) > 0 else 0

#     fps = 1 / (time() - start_time)
#     total.append(fps)

#     # Draw detections
#     for (left, top, right, bottom), score in zip(boxes[0], scores[0]):
#         cv2.rectangle(image, (int(left), int(top)), (int(left + right), int(top + bottom)), (255, 0, 0), 2)
#         cv2.putText(image, f"Face {score:.2f}", (int(left), int(top) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

#     # Display FPS and face count
#     cv2.putText(image, f"FPS: {fps:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
#     cv2.putText(image, f'Avg. FPS: {np.mean(total):.2f}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
#     cv2.putText(image, f'Max. FPS: {max(total):.2f}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
#     cv2.putText(image, f'Min. FPS: {min(total):.2f}', (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
#     cv2.putText(image, f'{time() - first_time:.2f}s', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
#     cv2.putText(image, f'Faces: {num_faces}', (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

#     cv2.imshow('YOLO DEMO', image)

#     if cv2.waitKey(5) & 0xFF == 27:
#         break


# Initialize model and webcam
detector = get_model('best.pt')
cap = cv2.VideoCapture(0)

# Variables to store last detection results
last_boxes = []
last_scores = []
num_faces = 0
last_detection_time = time.time()

DETECTION_INTERVAL = 5 # seconds

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    current_time = time.time()

    # Run detection every 10 seconds
    if current_time - last_detection_time >= DETECTION_INTERVAL:
        last_detection_time = current_time

        # Detect faces
        crops, boxes, scores, cls = detect_faces(detector, [Image.fromarray(image)], box_format='xywh', th=0.4)
        num_faces = len(boxes[0]) if boxes and len(boxes) > 0 else 0

        # Update last detection results
        last_boxes = boxes[0] if len(boxes) > 0 else []
        last_scores = scores[0] if len(scores) > 0 else []

    # Draw last detected faces (if any)
    for (left, top, width, height), score in zip(last_boxes, last_scores):
        cv2.rectangle(image, (int(left), int(top)), (int(left + width), int(top + height)), (255, 0, 0), 2)
        cv2.putText(image, f"Face {score:.2f}", (int(left), int(top) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Display face count
    cv2.putText(image, f'Faces: {num_faces}', (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Show time until next detection
    time_remaining = max(0, int(DETECTION_INTERVAL - (current_time - last_detection_time)))
    cv2.putText(image, f'Next detection in: {time_remaining}s', (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    # Show live feed
    cv2.imshow('YOLO Face Detection', image)

    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
