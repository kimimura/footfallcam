"""
Use your trained YOLO model to detect name tags in the video
This replaces the old template matching approach
"""

from ultralytics import YOLO
import cv2
import os

def detect_with_trained_model(video_path='test/sample.mp4',
                              model_path='runs/detect/runs/train/name_tag_detector/weights/best.pt',
                              output_video='output/output_trained_yolo.mp4',
                              output_txt='output/staff_results_trained.txt',
                              confidence=0.5):
    """
    Detect name tags using your trained YOLO model
    
    Args:
        video_path: Input video
        model_path: Your trained model
        output_video: Output video with detections
        output_txt: Text file with frame numbers
        confidence: Detection confidence threshold (0.5 = 50%)
    """
    
    print("=" * 60)
    print("Name Tag Detection with Trained YOLO Model")
    print("=" * 60)
    
    # Load your trained model
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        return
    
    # Video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
    print(f"Confidence threshold: {confidence}")
    print("=" * 60)
    
    # Create output video writer
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # Store detections
    detections = []
    frame_idx = 0
    
    print("Processing video...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection (save=False prevents creating empty predict folders)
        results = model(frame, conf=confidence, verbose=False, save=False)
        
        # Draw results on frame
        annotated_frame = results[0].plot()  # YOLO's built-in visualization
        
        # Extract detection info
        boxes = results[0].boxes
        if len(boxes) > 0:
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                
                # Calculate center point
                x_center = int((x1 + x2) / 2)
                y_center = int((y1 + y2) / 2)
                
                # Store detection
                detections.append({
                    'frame': frame_idx,
                    'x': x_center,
                    'y': y_center,
                    'confidence': float(conf)
                })
        
        # Write frame
        out.write(annotated_frame)
        
        # Progress
        if frame_idx % 100 == 0:
            progress = (frame_idx / total_frames) * 100
            print(f"Progress: {progress:.1f}% | Frame {frame_idx}/{total_frames}")
        
        frame_idx += 1
    
    cap.release()
    out.release()
    
    print("=" * 60)
    print(f"Processing complete!")
    print(f"Total frames processed: {frame_idx}")
    print(f"Total detections: {len(detections)}")
    
    # Count unique frames with detections
    unique_frames = set([d['frame'] for d in detections])
    print(f"Frames with name tags: {len(unique_frames)}")
    
    # Save results to text file
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    with open(output_txt, 'w') as f:
        for det in detections:
            f.write(f"{det['frame']}, {det['x']}, {det['y']}\n")
    
    print(f"\nOutput video: {output_video}")
    print(f"Results file: {output_txt}")
    print("=" * 60)
    
    # Show some sample detections
    if len(detections) > 0:
        print("\nSample detections:")
        for det in detections[:10]:
            print(f"  Frame {det['frame']}: ({det['x']}, {det['y']}) - confidence: {det['confidence']:.2f}")
        if len(detections) > 10:
            print(f"  ... and {len(detections) - 10} more")

if __name__ == "__main__":
    detect_with_trained_model()
