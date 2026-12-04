---
license: agpl-3.0
tags:
- object-detection
- yolo11
- ultralytics
- fruit-detection
- vegetable-detection
datasets:
- bohni-tech/fruits-and-vegi
---

# Fruit & Vegetable Detector (YOLO11m)

Fine-tuned Ultralytics YOLO11m for detecting and counting fruits & vegetables.

## Model Details
- Base model: yolo11m.pt (Ultralytics)
- Task: Object detection (bounding box + class + count)
- Classes (35): Apple, Banana, Beetroot, Bitter_Gourd, Bottle_Gourd, Cabbage, Capsicum, Carrot, Cauliflower, Cherry, Chilli, Coconut, Cucumber, EggPlant, Ginger, Grape, Green_Orange, Kiwi, Maize, Mango, Melon, Okra, Onion, Orange, Peach, Pear, Peas, Pineapple, Pomegranate, Potato, Radish, Strawberry, Tomato, Turnip, Watermelon
- Input size: 640x640
- Dataset: Roboflow bohni-tech/fruits-and-vegi (v13)

## Metrics
- mAP50: 0.925
- mAP50-95: 0.691

## Usage
```python
from ultralytics import YOLO
model = YOLO("best.pt")
results = model.predict("image.jpg", conf=0.25)
for box in results[0].boxes:
    print(model.names[int(box.cls[0])], float(box.conf[0]))
```
