Frames were extracted from 'sample.mp4' using 'extract_frames.py', resulting in 268 image frames. All frames were manually annotated using Roboflow, and the annotated dataset was exported in YOLOv8 format.

The model was trained using 'train_yolo.py' with 'yolov8s.pt' as the base model, producing a trained weight file (best.pt). The trained model was then used with 'detect_with_trained_model.py' to perform inference, generating 'output_trained_yolo.mp4'.

For comparison purposes, 'detect_with_trained_model.py' uses the custom-trained YOLOv8 model, while 'yolo_detector.py' uses the default YOLOv8 model without custom training.