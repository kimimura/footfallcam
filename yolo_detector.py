"""
YOLO + DeepSORT Staff Detector
Enhanced staff detection using deep learning for person detection and tracking
"""

import cv2
import numpy as np
import torch
import os
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

class YOLOStaffDetector:
    def __init__(self, model_size='s'):
        """
        Initialize YOLO + DeepSORT detector
        
        Args:
            model_size: 'n' (nano), 's' (small), 'm' (medium)
                       - 'n': Fastest, good for CPU
                       - 's': Best balance for RTX 3050
                       - 'm': Most accurate, slower
        """
        print("=== Initializing YOLO Staff Detector ===")
        
        # Auto-detect hardware
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Device: {self.device}")
        
        if self.device == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("Running on CPU (slower)")
        
        # Load YOLO model
        model_name = f'yolov8{model_size}.pt'
        print(f"Loading {model_name}...")
        self.yolo = YOLO(model_name)
        self.yolo.to(self.device)
        
        # Initialize DeepSORT tracker
        print("Initializing DeepSORT tracker...")
        self.tracker = DeepSort(
            max_age=30,              # Keep track for 30 frames without detection
            n_init=3,                # Confirm track after 3 consecutive detections
            max_iou_distance=0.7,    # IoU threshold for matching
            max_cosine_distance=0.3, # Appearance similarity threshold
            nn_budget=100            # Feature budget
        )
        
        # Tag detection parameters
        self.kernel = np.ones((5, 5), np.uint8)
        
        # Load Template if available
        self.template_path = 'tag_template.jpg'
        self.template = None
        if os.path.exists(self.template_path):
            print(f"Loading template: {self.template_path}")
            self.template = cv2.imread(self.template_path, cv2.IMREAD_GRAYSCALE)
            # Resize template to a normative size immediately? 
            # No, keep it and resize during matching. Or better, standardise it now.
            # Let's standardize to Height = 30px (typical observation size in video)
            h, w = self.template.shape[:2]
            aspect = w / h
            new_h = 30
            new_w = int(aspect * new_h)
            self.template = cv2.resize(self.template, (new_w, new_h))
            print(f"Template standardized to {new_w}x{new_h}")
        else:
            print("⚠️ Template not found. Skipping template matching logic.")
        
        print("✅ Initialization complete!\n")
    
    def detect_tag_in_person(self, person_roi):
        """
        Detect name tag within a person's bounding box
        Uses multi-method approach: HSV, LAB, and contrast checking
        
        Args:
            person_roi: Cropped image of person
            
        Returns:
            bool: True if tag detected, False otherwise
            list: Bounding boxes of detected tags [(x, y, w, h), ...]
        """
        h, w = person_roi.shape[:2]
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(person_roi, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(person_roi, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(person_roi, cv2.COLOR_BGR2GRAY)
        
        # Method 1: HSV white detection
        lower_white = np.array([0, 0, 160])
        upper_white = np.array([180, 60, 255])
        mask_hsv = cv2.inRange(hsv, lower_white, upper_white)
        mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_OPEN, self.kernel)
        
        # Method 2: LAB brightness
        l_channel = lab[:, :, 0]
        _, mask_lab = cv2.threshold(l_channel, 180, 255, cv2.THRESH_BINARY)
        
        # Combine masks
        combined_mask = cv2.bitwise_or(mask_hsv, mask_lab)
        
        # Find contours
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_tags = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            # Size filter (relative to person size)
            if area < 40 or area > 1200:
                continue
            
            x, y, tw, th = cv2.boundingRect(cnt)
            
            # Aspect ratio check (horizontal rectangle)
            aspect_ratio = float(tw) / th if th > 0 else 0
            if not (1.2 < aspect_ratio < 5.5):
                continue
            
            # Position check - STRICT: Tags are on CHEST, not below waist
            # Upper 60% of person body (chest area only)
            y_center = y + th / 2
            if y_center > h * 0.6:
                continue
            
            # Also reject if tag is in bottom half (catches desk objects)
            if y > h * 0.5:
                continue
            
            # Contrast check
            tag_region = gray[y:y+th, x:x+tw]
            tag_mean = np.mean(tag_region)
            
            # Surrounding region
            pad = 15
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(w, x + tw + pad), min(h, y + th + pad)
            surround_region = gray[y1:y2, x1:x2]
            surround_mean = np.mean(surround_region)
            
            # Tag must be brighter than surroundings
            contrast = tag_mean - surround_mean
            if contrast > 25:
                # --- TEMPLATE MATCHING (The "Piano Keys" Check) ---
                if self.template is not None:
                    # Extract candidate roi
                    candidate_img = gray[y:y+th, x:x+tw]
                    
                    # --- NEW SIZE RATIO CHECK ---
                    # A tag is typically small ~10-15% of person width
                    # A shirt wrinkle or paper can be 50-80% of person width
                    ratio_w = float(tw) / w
                    if ratio_w > 0.30: # If tag is wider than 30% of person -> FALSE POSITIVE
                        continue
                        
                    if ratio_w < 0.04: # If tag is tiny < 4% of person -> NOISE
                        continue
                    
                    # Resize candidate to match template size exactly
                    tpl_h, tpl_w = self.template.shape[:2]
                    candidate_resized = cv2.resize(candidate_img, (tpl_w, tpl_h))
                    
                    # Match
                    res = cv2.matchTemplate(candidate_resized, self.template, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(res)
                    
                    # Threshold for pattern match - TUNED to reject false positives
                    if max_val > 0.50:  # Raised from 0.40 to reject weak matches
                        valid_tags.append((x, y, tw, th, max_val)) # Add Score
                        
                else:
                    # Fallback to Ink Ratio (Old logic when no template exists)
                    # Fallback to Ink Ratio (Old logic)
                    roi_tag_gray = gray[y:y+th, x:x+tw]
                    _, mask_black_content = cv2.threshold(roi_tag_gray, 120, 255, cv2.THRESH_BINARY_INV)
                    black_pixels = cv2.countNonZero(mask_black_content)
                    ink_ratio = black_pixels / (tw * th)
                    
                    if 0.05 < ink_ratio < 0.60:
                         valid_tags.append((x, y, tw, th))
                     
        return len(valid_tags) > 0, valid_tags
    
    def detect_staff(self, video_path, output_path='output/output_yolo.mp4', 
                     confidence=0.5):
        """
        Detect staff in video using YOLO + DeepSORT + Tag Detection
        
        Args:
            video_path: Path to input video
            output_path: Path to save annotated video
            confidence: YOLO confidence threshold (0.5 = 50%)
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error: Could not open video {video_path}")
            return []
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        detected_frames = []
        staff_tracks = {}  # Track ID -> is_staff (Boolean) - DEPRECATED
        staff_scores = {}  # Track ID -> Score (Float 0-100)
        
        # Parameters for temporal consistency
        SCORE_INCREMENT = 10.0   # How much score to add when tag detected
        SCORE_DECAY = 1.0        # How much score to drop when NO tag detected
        STAFF_THRESHOLD = 30.0   # Score needed to be classified as staff
        MAX_SCORE = 100.0
        
        frame_idx = 0  # Re-initialize frame counter
        
        print("\n🎬 Processing video...")
        print("=" * 60)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # YOLO person detection (save=False prevents creating runs/ folder)
            results = self.yolo(frame, conf=confidence, classes=[0], verbose=False, save=False)
            
            # Extract detections for DeepSORT
            detections = []
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                
                for box, conf in zip(boxes, confidences):
                    x1, y1, x2, y2 = box
                    w, h = x2 - x1, y2 - y1
                    detections.append(([x1, y1, w, h], conf, 'person'))
            
            # Update tracks
            tracks = self.tracker.update_tracks(detections, frame=frame)
            
            frame_has_staff = False
            staff_positions = []
            active_staff_count = 0
            
            for track in tracks:
                if not track.is_confirmed():
                    continue
                
                track_id = track.track_id
                ltrb = track.to_ltrb()
                x1, y1, x2, y2 = map(int, ltrb)
                
                # Ensure coordinates are within frame
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                
                person_roi = frame[y1:y2, x1:x2]
                if person_roi.size == 0:
                    continue
                
                # --- TEMPORAL LOGIC START ---
                
                # 1. Initialize score for new tracks
                if track_id not in staff_scores:
                    staff_scores[track_id] = 0.0
                
                # 2. Check for tag in this frame
                has_tag, tag_boxes = self.detect_tag_in_person(person_roi)
                
                # 3. Update score
                match_val = 0.0
                if has_tag:
                    # Use the highest score from detected tags in this frame
                    # tag_boxes now contains (x,y,w,h,score)
                    match_val = max([t[4] for t in tag_boxes]) # Get max score from all detected tags
                    staff_scores[track_id] += SCORE_INCREMENT * match_val # Scale increment by match quality
                    # Keep track of the highest recent match score for display
                else:
                    staff_scores[track_id] -= SCORE_DECAY
                
                # 4. Clamp score
                staff_scores[track_id] = max(0.0, min(MAX_SCORE, staff_scores[track_id]))
                
                current_score = staff_scores[track_id]
                is_confirmed_staff = current_score > STAFF_THRESHOLD
                
                # --- TEMPORAL LOGIC END ---
                
                if is_confirmed_staff:
                    # STAFF: Green Box
                    color = (0, 255, 0)
                    thickness = 3
                    label = f'STAFF'
                    
                    frame_has_staff = True
                    active_staff_count += 1
                    centroid = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    staff_positions.append(centroid)
                    
                    # Draw person bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                    
                    # Draw label
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    y_label = y1 - 10 if y1 - 10 > 10 else y1 + 20
                    cv2.rectangle(frame, (x1, y_label - label_size[1] - 5), 
                                (x1 + label_size[0], y_label + 5), color, -1)
                    cv2.putText(frame, label, (x1, y_label), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Draw red outline around detected tags with confidence score
                    for (tx, ty, tw, th, tag_conf) in tag_boxes:
                        cv2.rectangle(frame, (x1 + tx, y1 + ty), 
                                    (x1 + tx + tw, y1 + ty + th), (0, 0, 255), 2)
                        # Add confidence score
                        conf_label = f'{tag_conf:.2f}'
                        cv2.putText(frame, conf_label, (x1 + tx, y1 + ty - 5),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                else:
                    # Not staff - don't draw anything
                    continue
            
            # Record staff detections
            if frame_has_staff:
                for pos in staff_positions:
                    detected_frames.append({
                        "frame": frame_idx,
                        "xy": pos
                    })
            
            # Info overlay
            info_text = f"Frame: {frame_idx}/{total_frames} | Staff: {active_staff_count}"
            cv2.putText(frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            out.write(frame)
            
            if frame_idx % 100 == 0:
                progress = (frame_idx / total_frames) * 100
                print(f"Progress: {progress:.1f}% | Frame {frame_idx} | Active Staff: {active_staff_count}")
            
            frame_idx += 1
        
        cap.release()
        out.release()
        
        print("=" * 60)
        print(f"✅ Processing complete!")
        print(f"📊 Total frames processed: {frame_idx}")
        # Count unique IDs that EVER crossed the threshold
        confirmed_ids = [k for k, v in staff_scores.items() if v > STAFF_THRESHOLD]
        print(f"👥 Unique confirmed staff IDs: {len(confirmed_ids)} ({confirmed_ids})")
        print(f"📍 Staff detection instances: {len(detected_frames)}")
        print(f"💾 Output saved to: {output_path}")
        
        return detected_frames

def main():
    """Main execution function"""
    import sys
    
    # Configuration
    VIDEO_PATH = 'test/sample.mp4'
    OUTPUT_PATH = 'output/output_yolo.mp4'
    RESULTS_PATH = 'output/staff_results_yolo.txt'
    
    # Auto-select model based on hardware
    if torch.cuda.is_available():
        MODEL_SIZE = 's'  # YOLOv8s for GPU (best balance)
        print("🚀 GPU detected: Using YOLOv8s")
    else:
        MODEL_SIZE = 'n'  # YOLOv8n for CPU (fastest)
        print("⚠️  CPU mode: Using YOLOv8n (slower)")
    
    # Check if video exists
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ Error: Video not found at {VIDEO_PATH}")
        print(f"Please ensure your video is at: {os.path.abspath(VIDEO_PATH)}")
        sys.exit(1)
    
    # Initialize detector
    detector = YOLOStaffDetector(model_size=MODEL_SIZE)
    
    # Process video
    results = detector.detect_staff(
        video_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,
        confidence=0.5
    )
    
    # Save results to text file
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, 'w') as f:
        for item in results:
            f.write(f"{item['frame']}, {item['xy'][0]}, {item['xy'][1]}\n")
    
    print(f"📄 Results saved to: {RESULTS_PATH}")
    print("\n✨ Done! Check the output video for results.")

if __name__ == "__main__":
    main()