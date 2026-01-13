import sys

print("System Check")
print(f"Python: {sys.version}")

try:
    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("CUDA not detected")
        
except ImportError:
    print("PyTorch not installed")
    print("Install: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")

try:
    from ultralytics import YOLO
    print("YOLOv8 installed")
except ImportError:
    print("YOLOv8 not installed")
    print("Install: pip install ultralytics")

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    print("DeepSORT installed")
except ImportError:
    print("DeepSORT not installed")
    print("Install: pip install deep-sort-realtime")