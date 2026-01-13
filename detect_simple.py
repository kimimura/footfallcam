"""
Simple detection using YOLO's built-in save feature
This is the easiest way to run detection - YOLO handles everything
"""

from ultralytics import YOLO

def detect_simple(video_path='test/sample.mp4',
                 model_path='runs/detect/runs/train/name_tag_detector/weights/best.pt',
                 confidence=0.5):
    """
    Detect name tags using YOLO's built-in features
    Results will be saved to runs/detect/predict/
    """
    
    print("Loading model...")
    model = YOLO(model_path)
    
    print("Running detection with YOLO's built-in save...")
    print("Results will be saved to: runs/detect/predict/")
    
    # YOLO does everything: detect, draw boxes, save video
    results = model(
        video_path,
        conf=confidence,
        save=True,           # Save annotated video
        project='runs/detect',
        name='predict',
        exist_ok=True
    )
    
    print("\nDone! Check runs/detect/predict/ for:")
    print("  - Annotated video with bounding boxes")
    print("  - Detection results")

if __name__ == "__main__":
    detect_simple()
