"""
Step 3: Fine-tune YOLOv8 to detect name tags
Run this AFTER preparing the dataset
"""

from ultralytics import YOLO
import torch

def train_name_tag_detector():
    """
    Fine-tune YOLOv8 to detect name tags with aggressive augmentation
    """
    
    print("=" * 60)
    print("YOLO Name Tag Detector Training")
    print("=" * 60)
    
    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # Load pretrained YOLOv8 model
    model = YOLO('yolov8s.pt')  # Start from pretrained weights
    
    # Train with aggressive augmentation for small dataset
    print("Starting training...")
    print("This will take 1-2 hours depending on your GPU")
    print("=" * 60)
    
    results = model.train(
        data='dataset.yaml',
        epochs=100,          # More epochs for small dataset
        imgsz=640,           # Image size
        batch=4,             # Reduced from 8 for 4GB GPU (RTX 3050)
        device=device,
        
        # Aggressive augmentation (your settings)
        augment=True,
        hsv_h=0.015,         # Hue augmentation
        hsv_s=0.7,           # Saturation augmentation
        hsv_v=0.4,           # Value augmentation
        degrees=10,          # Rotation ±10 degrees
        translate=0.1,       # Translation
        scale=0.5,           # Scale variation
        flipud=0.0,          # No vertical flip (tags don't flip upside down)
        fliplr=0.0,          # No horizontal flip (text would be backwards)
        mosaic=1.0,          # Mosaic augmentation
        
        # Training settings
        patience=20,         # Early stopping patience
        save=True,           # Save checkpoints
        save_period=10,      # Save every 10 epochs
        project='runs/train',
        name='name_tag_detector',
        exist_ok=True,
        
        # Optimizer
        optimizer='AdamW',
        lr0=0.001,          # Initial learning rate
        lrf=0.01,           # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        
        # Loss weights
        box=7.5,            # Box loss weight
        cls=0.5,            # Classification loss weight
        dfl=1.5,            # DFL loss weight
    )
    
    print("=" * 60)
    print("Training complete!")
    print(f"Best model saved to: runs/train/name_tag_detector/weights/best.pt")
    print(f"\nNext steps:")
    print(f"1. Check training results in runs/train/name_tag_detector/")
    print(f"2. Use the trained model to detect name tags in new videos")
    print(f"3. Run: python detect_with_trained_model.py")

if __name__ == "__main__":
    train_name_tag_detector()
