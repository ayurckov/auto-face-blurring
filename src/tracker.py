class TrackSmoother:
    """Save objects coordinates by ID and holds blur upon loss detection"""
    def __init__(self, max_missed_frames: int = 8, padding: float = 0.15):
        self.tracks = {} # {track_id: {"box": [x1, y1, x2, y2], "missed": 0}}
        self.max_missed = max_missed_frames
        self.padding = padding
        
    def update(self, boxes) -> list[list[int]]:
        active_ids = set()
        
        if boxes is not None and boxes.id is not None:
            for box, track_id in zip(boxes.xyxy, boxes.id):
                tid = int(track_id)
                x1, y1, x2, y2 = map(int, box)
                
                # Padding expanding box by 1%
                w, h  = x2 - x1, y2 - y1 
                pad_w, pad_h = int(w * self.padding), int(h * self.padding)
                padded_box = [x1 - pad_w, y1 - pad_h, x2 + pad_w, y2 + pad_h]
                
                self.tracks[tid] = {"box": padded_box, "missed": 0}
                active_ids.add(tid)
                
        boxes_to_blur = []
        for tid in list(self.tracks.keys()):
            if tid not in active_ids:
                self.tracks[tid]["missed"] +=1
                
            if self.tracks[tid]["missed"] <= self.max_missed:
                boxes_to_blur.append(self.tracks[tid]["box"])
            else: 
                del self.tracks[tid]
                
        return boxes_to_blur