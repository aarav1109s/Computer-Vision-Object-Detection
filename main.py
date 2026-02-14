"""
Real-time object detection using webcam feed and MobileNet-SSD.
Displays video with bounding boxes and FPS.
Controls: q or g = quit, s = grayscale, f = fullscreen toggle.
"""

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# Model configuration
SCRIPT_DIR = Path(__file__).resolve().parent
PROTOTXT_PATH = SCRIPT_DIR / "deploy.prototxt"
CAFFEMODEL_PATH = SCRIPT_DIR / "mobilenet_iter_73000.caffemodel"
PROTOTXT_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
CAFFEMODEL_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel"
CONFIDENCE_THRESHOLD = 0.5
INPUT_SIZE = (300, 300)
SCALE_FACTOR = 1 / 127.5
MEAN = (127.5, 127.5, 127.5)

# Pipeline optimization: smaller frame = less latency
PREPROCESS_SIZE = (480, 360)  # Resize before model input
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Pascal VOC class names (MobileNet-SSD trained on VOC)
CLASS_NAMES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def download_file(url: str, dest: Path) -> None:
    """Download a file from URL to destination if it doesn't exist."""
    if dest.exists():
        return
    print(f"Downloading {dest.name}...")
    try:
        urllib.request.urlretrieve(url, str(dest))
        print(f"Downloaded {dest.name} successfully.")
    except Exception as e:
        raise RuntimeError(f"Failed to download {dest.name}: {e}") from e


def ensure_model_files() -> tuple[Path, Path]:
    """Ensure prototxt and caffemodel exist; download if missing."""
    download_file(PROTOTXT_URL, PROTOTXT_PATH)
    download_file(CAFFEMODEL_URL, CAFFEMODEL_PATH)
    return PROTOTXT_PATH, CAFFEMODEL_PATH


def load_net(prototxt_path: Path, caffemodel_path: Path) -> cv2.dnn_Net:
    """Load the MobileNet-SSD Caffe model."""
    net = cv2.dnn.readNetFromCaffe(str(prototxt_path), str(caffemodel_path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def run_detection(
    detection_frame: np.ndarray,
    display_frame: np.ndarray,
    net: cv2.dnn_Net,
) -> np.ndarray:
    """
    Preprocess frame, run inference, filter by confidence, and draw detections.
    Uses smaller detection_frame for latency; draws on display_frame with scaled coords.
    """
    det_h, det_w = detection_frame.shape[:2]
    disp_h, disp_w = display_frame.shape[:2]
    scale_x = disp_w / det_w
    scale_y = disp_h / det_h

    # Preprocess: create blob from resized frame
    blob = cv2.dnn.blobFromImage(
        detection_frame,
        scalefactor=SCALE_FACTOR,
        size=INPUT_SIZE,
        mean=MEAN,
        swapRB=False,
        crop=False,
    )

    # Run inference
    net.setInput(blob)
    detections = net.forward()

    # detections shape: [1, 1, N, 7]
    # Each row: [batchId, classId, confidence, left, top, right, bottom]
    # Coordinates are normalized (0-1) relative to detection frame
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < CONFIDENCE_THRESHOLD:
            continue

        class_id = int(detections[0, 0, i, 1])
        left = int(detections[0, 0, i, 3] * det_w * scale_x)
        top = int(detections[0, 0, i, 4] * det_h * scale_y)
        right = int(detections[0, 0, i, 5] * det_w * scale_x)
        bottom = int(detections[0, 0, i, 6] * det_h * scale_y)

        # Clamp to display bounds
        left = max(0, min(left, disp_w - 1))
        top = max(0, min(top, disp_h - 1))
        right = max(0, min(right, disp_w))
        bottom = max(0, min(bottom, disp_h))

        label = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class_{class_id}"
        label_with_conf = f"{label}: {confidence:.2f}"

        # Draw bounding box on display frame
        cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Draw label background
        (label_w, label_h), _ = cv2.getTextSize(
            label_with_conf, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
        )
        cv2.rectangle(
            display_frame,
            (left, top - label_h - 10),
            (left + label_w, top),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            display_frame,
            label_with_conf,
            (left, top - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )

    return display_frame


def main() -> None:
    ensure_model_files()
    net = load_net(PROTOTXT_PATH, CAFFEMODEL_PATH)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    window_name = "Object Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    fullscreen = False

    # FPS tracking
    fps_alpha = 0.2  # Smoothing factor for moving average
    fps_display = 0.0
    prev_time = time.perf_counter()

    grayscale_mode = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to grab frame.")
                break

            display_frame = frame.copy()

            # Prepare detection frame: optional grayscale, then resize
            if grayscale_mode:
                detection_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detection_frame = cv2.cvtColor(detection_frame, cv2.COLOR_GRAY2BGR)
            else:
                detection_frame = frame

            detection_frame = cv2.resize(
                detection_frame, PREPROCESS_SIZE, interpolation=cv2.INTER_LINEAR
            )

            processed_frame = run_detection(detection_frame, display_frame, net)

            # FPS calculation
            curr_time = time.perf_counter()
            frame_time = curr_time - prev_time
            prev_time = curr_time
            instant_fps = 1.0 / frame_time if frame_time > 0 else 0.0
            fps_display = fps_alpha * instant_fps + (1 - fps_alpha) * fps_display

            # Draw FPS and grayscale status
            cv2.putText(
                processed_frame,
                f"FPS: {fps_display:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                processed_frame,
                f"Grayscale: {'ON' if grayscale_mode else 'OFF'} (s) | Fullscreen: {'ON' if fullscreen else 'OFF'} (f) | Quit: q or g",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )

            cv2.imshow(window_name, processed_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("g"), ord("G")):
                break
            elif key == ord("s"):
                grayscale_mode = not grayscale_mode
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released. Goodbye.")


if __name__ == "__main__":
    main()
