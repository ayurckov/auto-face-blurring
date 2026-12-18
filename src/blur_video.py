import os
import subprocess
from pathlib import Path
import cv2 
import imageio_ffmpeg
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from tracker  import TrackSmoother
from anonymizer import blur_boxes

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = BASE_DIR / "data" / "pedestrian.mp4"
TEMP_OUTPUT = BASE_DIR / "temp_output.mp4"
FINAL_OUTPUT = BASE_DIR / "output.mp4"

def main():
    face_weights = hf_hub_download(repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt")
    plate_weights = hf_hub_download(repo_id="Koushim/yolov8-license-plate-detection", filename="best.pt")
    
    face_model = YOLO(face_weights)
    plate_model = YOLO(plate_weights)
    
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    assert cap.isOpened(), f"Unable to open video: {VIDEO_PATH}"
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(str(TEMP_OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    
    face_smoother = TrackSmoother(max_missed_frames=8, padding=0.15)
    plate_smoother = TrackSmoother(max_missed_frames=8, padding=0.10) 
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Tracking instead of standart prediciton
        face_res = face_model.track(frame, conf=0.25, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        plate_res = plate_model.track(frame, conf=0.25, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        
        face_boxes = face_smoother.update(face_res.boxes)
        plate_boxes = plate_smoother.update(plate_res.boxes)
        
        # Face blurring with oval, plates with rectangle
        frame = blur_boxes(frame, face_boxes, shape="oval")
        frame = blur_boxes(frame, plate_boxes, shape="rect")
        
        out.write(frame)
        
    cap.release()
    out.release()
    
    # Transcode to H.264 for proper playback everywhere
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([
        ffmpeg_exe, "-y", "-i", str(TEMP_OUTPUT),
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(FINAL_OUTPUT)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    if TEMP_OUTPUT.exists():
        os.remove(TEMP_OUTPUT)
        
    print("Complete! Video saved in ", FINAL_OUTPUT)
    
if __name__ == "__main__":
    main()