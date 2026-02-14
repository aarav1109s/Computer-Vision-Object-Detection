# Real-Time Object Detection

A real-time object detection prototype using a webcam feed. Detects 20 object classes from the Pascal VOC dataset (person, bottle, chair, car, etc.) and displays bounding boxes with confidence scores.

## Technical Stack

- **Python** – Core language and runtime
- **OpenCV** (`opencv-python`) – Video capture, image preprocessing, and DNN inference via `cv2.dnn`
- **NumPy** – Array operations for frame data
- **MobileNet-SSD** – Lightweight Caffe model for single-shot detection, trained on Pascal VOC (mAP 0.727)

The pipeline uses OpenCV's DNN module to load and run the MobileNet-SSD Caffe model without external deep-learning frameworks. Model files (prototxt and caffemodel) are downloaded automatically on first run.

## Resolution vs. Detection Speed

The code balances **frame resolution** and **latency**:

| Optimization | Purpose |
|-------------|---------|
| **Camera resolution (640×480)** | Lower capture resolution reduces I/O and processing per frame compared to 1080p. |
| **Preprocess resize (480×360)** | Frames are downscaled before being sent to the model. `blobFromImage` then resizes to 300×300 internally—working from a smaller input is faster than resizing full-resolution frames. |
| **Detection coordinates** | Bounding boxes are produced in the small-frame space and scaled back to display resolution so the output remains correct. |

**Tradeoff:** Smaller inputs give higher FPS and lower latency but may miss small or distant objects. Tune `PREPROCESS_SIZE` in `main.py` (e.g. 640×480 for better accuracy, 320×240 for higher speed) to fit your use case.

A grayscale preprocessing option (toggle with `s`) lets you compare how color vs. grayscale affects accuracy and speed.

## Requirements

- Python 3.8+
- Webcam

## How to Run

1. **Create and activate a virtual environment (recommended):**

   ```bash
   python -m venv venv
   venv\Scripts\activate     # Windows
   # source venv/bin/activate  # macOS/Linux
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the prototype:**

   ```bash
   python main.py
   ```

4. **Controls:**

   - **`q`** – Quit
   - **`s`** – Toggle grayscale preprocessing

The first run downloads the MobileNet-SSD model files (~22 MB) into the project folder. Later runs reuse the cached files.
