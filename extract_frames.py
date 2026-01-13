"""
Step 1: Extract every 5th frame from video for manual labeling
This will create ~268 images from your 1341 frame video
"""

import cv2
import os

def extract_frames_for_labeling(video_path='test/sample.mp4', 
                                output_dir='dataset/images',
                                frame_interval=5):
    """
    Extract every Nth frame from video for manual annotation
    
    Args:
        video_path: Path to input video
        output_dir: Where to save extracted frames
        frame_interval: Extract every Nth frame (5 = every 5th frame)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Video: {total_frames} frames @ {fps:.1f} FPS")
    print(f"Extracting every {frame_interval}th frame...")
    print(f"Expected output: ~{total_frames // frame_interval} images")
    print("=" * 60)
    
    frame_idx = 0
    extracted_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Extract every Nth frame
        if frame_idx % frame_interval == 0:
            output_path = os.path.join(output_dir, f'frame_{frame_idx:05d}.jpg')
            cv2.imwrite(output_path, frame)
            extracted_count += 1
            
            if extracted_count % 50 == 0:
                print(f"Extracted {extracted_count} frames...")
        
        frame_idx += 1
    
    cap.release()
    
    print("=" * 60)
    print(f"Done! Extracted {extracted_count} frames to {output_dir}/")
    print(f"\nNext steps:")
    print(f"1. Use labelImg to annotate the images:")
    print(f"   - Install: pip install labelImg")
    print(f"   - Run: labelImg {output_dir}")
    print(f"   - Draw boxes around name tags")
    print(f"   - Class name: 'name_tag'")
    print(f"   - Save format: YOLO")
    print(f"2. Run prepare_dataset.py to split train/val")
    print(f"3. Run train_yolo.py to fine-tune the model")

if __name__ == "__main__":
    extract_frames_for_labeling()
