# Staff Name Tag Detection

## Problem
Detect which frames in a video contain staff members wearing name tags.

## Approach

### Initial Attempt: Template Matching (Classical CV)
- Used YOLOv8 for person detection
- Applied template matching + color filtering for name tag detection
- **Result**: 70-75% accuracy, many false positives (laptops, papers)
- **Issue**: Hard to tune thresholds, confidence scores too low (0.42)

### Final Solution: Fine-tuned YOLO
- Extracted every 5th frame (268 frames total)
- Manually annotated 44 frames with name tags using Roboflow
- Fine-tuned YOLOv8s with aggressive augmentation
- **Result**: 90.7% mAP@0.5, 86.4% precision, 87.5% recall

## Results

| Approach | Accuracy | False Positives | Notes |
|----------|----------|----------------|-------|
| Template Matching | ~70% | High (desks, laptops) | Hard to tune |
| Fine-tuned YOLO | 90.7% mAP | Low | Robust to variations |

## Files

- `detect_with_trained_model.py` - Main detection script
- `runs/train/name_tag_detector/weights/best.pt` - Trained model
- `output/output_trained_yolo.mp4` - Detection results

## Usage

```bash
python detect_with_trained_model.py
```

## Key Learnings

1. Classical CV (template matching) struggles with:
   - Overhead camera angles
   - Small object sizes
   - Similar-looking objects (white rectangles)

2. Fine-tuning with limited data (44 images) works well when:
   - Using transfer learning (pretrained YOLOv8)
   - Applying aggressive augmentation
   - Single class detection (simpler than multi-class)

3. 90.7% mAP achieved with only 44 annotated images demonstrates effective use of transfer learning.
