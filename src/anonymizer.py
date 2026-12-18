import cv2
import numpy as np

def _get_dynamic_kernel(width: int) -> int:
    """Calculates an odd numbered blur kernel size based on the objects width"""
    k = max(15, int(width * 0.45))
    return k if k % 2 == 1 else k + 1

def blur_boxes(frame: np.ndarray, boxes: list[list[int]], shape: str = "oval") -> np.ndarray:
    """Applyies a dynamic blur (oval with soft edges, or rectangular)"""
    h_img, w_img = frame.shape[:2]
    
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        
        roi =  frame[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        
        roi_h, roi_w = roi.shape[:2]
        ksize = _get_dynamic_kernel(roi_w)
        blurred_roi = cv2.GaussianBlur(roi, (ksize, ksize), 0)
        
        if shape == "oval":
            # Create alpha-mask with white ellipse inside 
            mask = np.zeros((roi_h, roi_w), dtype=np.float32)
            center = (roi_w // 2, roi_h // 2)
            axes = (max(1, int(roi_w * 0.45)), max(1, int(roi_h * 0.45)))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
            
            # Blend the edges of the mask for a smooth transition
            feather = max(5, int(min(roi_w, roi_h) * 0.25))
            feather = feather if feather % 2 == 1 else feather + 1
            mask = cv2.GaussianBlur(mask, (feather, feather), 0)
            
            # Blend the blurred area with the original using the alpha channel
            mask_3ch = mask[:, :, np.newaxis] 
            blended = (blurred_roi * mask_3ch + roi * (1.0 - mask_3ch)).astype(np.uint8)
            frame[y1:y2, x1:x2] = blended
        else:
            # For rectanbular
            frame[y1:y2, x1:x2] = blurred_roi
            
    return frame
