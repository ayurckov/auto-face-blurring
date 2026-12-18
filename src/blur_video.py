import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# Auto download weights from Hugging Face (save to local hash)
face_weights = hf_hub_download(
    repo_id="arnabdhar/YOLOv8-Face-Detection", 
    filename="model.pt"
)

plate_weights = hf_hub_download(
    repo_id="Koushim/yolov8-license-plate-detection", 
    filename="best.pt" 
)

# Download models
face_model = YOLO(face_weights)
plate_model = YOLO(plate_weights)

# Open raw video and setting result
cap = cv2.VideoCapture("./data/pedestrian.mp4")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))

def apply_blur(frame, boxes, blur_strength=51):
    """Cut out area based on the box coordinates, blurring and back in"""
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # Protection against coordinates going outside frame
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            # blur_strength must be odd number
            blurred_roi = cv2.GaussianBlur(roi, (blur_strength, blur_strength), 0)
            frame[y1:y2, x1:x2] = blurred_roi
    
    return frame

# Frame-by-frame processing
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Running predictions
    face_results = face_model.predict(frame, conf=0.4, verbose=False)[0]
    plate_results = plate_model.predict(frame, conf=0.4, verbose=False)[0]
    
    # Apply a blur to the detected faces and license plates
    frame = apply_blur(frame, face_results.boxes)
    frame = apply_blur(frame, plate_results.boxes)
    
    out.write(frame)
    
cap.release()
out.release()


    