#!/usr/bin/env python3
"""Run a live, non-recording expression test on the RTSP camera stream."""

import os
import time

import cv2
from ultralytics import YOLO


LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]


def largest_face(detector, frame):
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    result = detector.detect(frame)
    faces = result[1] if isinstance(result, tuple) else result
    if faces is None or len(faces) == 0:
        return None
    face = max(faces, key=lambda row: float(row[2] * row[3]))
    x, y, fw, fh = [int(round(v)) for v in face[:4]]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + fw), min(h, y + fh)
    if x1 <= x0 or y1 <= y0:
        return None
    mx, my = int((x1 - x0) * 0.12), int((y1 - y0) * 0.12)
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    x1, y1 = min(w, x1 + mx), min(h, y1 + my)
    return (x0, y0, x1, y1), frame[y0:y1, x0:x1].copy()


def main():
    model = YOLO("training/runs/expr_cls_v2/weights/best.pt")
    detector = cv2.FaceDetectorYN.create(
        "models/face_expression/source/face_detection_yunet_2023mar.onnx",
        "", (320, 320), 0.45, 0.3, 5000,
    )
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|buffer_size;102400",
    )
    cap = cv2.VideoCapture("rtsp://192.168.1.168:554/live0", cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture("rtsp://192.168.1.168:554/live0")
    if not cap.isOpened():
        raise SystemExit("无法打开 RTSP 摄像头流")

    print("实时测试已启动：请正对摄像头，按 q 或 ESC 退出。不会保存图片。", flush=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            found = largest_face(detector, frame)
            preview = frame.copy()
            if found is None:
                text = "NO FACE"
                color = (0, 0, 255)
            else:
                (x0, y0, x1, y1), crop = found
                result = model.predict(crop, imgsz=224, device="cpu", verbose=False)[0]
                index = int(result.probs.top1)
                confidence = float(result.probs.top1conf)
                text = f"{LABELS[index]}  {confidence:.1%}"
                color = (0, 255, 0)
                cv2.rectangle(preview, (x0, y0), (x1, y1), color, 3)
            cv2.putText(preview, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        1.4, color, 3, cv2.LINE_AA)
            cv2.putText(preview, "LIVE TEST - q/ESC: quit", (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2,
                        cv2.LINE_AA)
            if preview.shape[1] > 1280:
                scale = 1280.0 / preview.shape[1]
                preview = cv2.resize(preview, None, fx=scale, fy=scale,
                                     interpolation=cv2.INTER_AREA)
            cv2.imshow("live expression test (no recording)", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("实时测试已结束；没有保存图片。", flush=True)


if __name__ == "__main__":
    main()
