#!/usr/bin/env python3
"""Capture one person's manually selected expression from the board RTSP stream.

Keys:
  c: save one sample immediately
  a: toggle capture (default 10 samples/second)
  q or ESC: quit

The person must deliberately hold the expression selected with --label.
The script saves both the original frame and the largest detected face crop.
It never runs an expression classifier and never changes the selected label.
"""

import argparse
import csv
import os
import threading
import time
from pathlib import Path

import cv2


LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]


class LatestFrame:
    """Read RTSP in the background and keep only the newest frame."""

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.running = True
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame = frame

    def get(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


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
    # Add a small context margin, but keep the crop inside the image.
    mx, my = int((x1 - x0) * 0.12), int((y1 - y0) * 0.12)
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    x1, y1 = min(w, x1 + mx), min(h, y1 + my)
    return (x0, y0, x1, y1), frame[y0:y1, x0:x1].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtsp", default="rtsp://192.168.1.168:554/live0")
    parser.add_argument("--label", choices=LABELS, required=True,
                        help="本次采集的人工标签；程序不会自动改标签")
    parser.add_argument("--person", default="person01")
    parser.add_argument("--target", type=int, default=150,
                        help="stop automatically after this many valid face crops")
    parser.add_argument("--sample-interval", type=float, default=0.1,
                        help="seconds between samples while capture is enabled; default 0.1")
    parser.add_argument("--out", default="training/datasets/camera_expr")
    parser.add_argument("--yunet", default="models/face_expression/source/face_detection_yunet_2023mar.onnx")
    args = parser.parse_args()

    if args.sample_interval <= 0:
        parser.error("--sample-interval 必须大于 0")

    base_dir = Path(args.out) / args.person
    base_dir.joinpath(args.label, "raw").mkdir(parents=True, exist_ok=True)
    base_dir.joinpath(args.label, "face").mkdir(parents=True, exist_ok=True)
    manifest = Path(args.out) / "manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    write_header = not manifest.exists() or manifest.stat().st_size == 0

    detector = cv2.FaceDetectorYN.create(args.yunet, "", (320, 320), 0.45, 0.3, 5000)
    # Reduce FFmpeg's RTSP queue. The background reader below also drops stale frames.
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|buffer_size;102400",
    )
    cap = cv2.VideoCapture(args.rtsp, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.rtsp)
    if not cap.isOpened():
        raise SystemExit(f"无法打开 RTSP: {args.rtsp}")

    reader = LatestFrame(cap)
    saved = 0
    auto = False
    next_save = 0.0
    print(f"label={args.label} person={args.person} output={base_dir / args.label}")
    print(f"请保持 {args.label} 表情；a=开始/暂停每 {args.sample_interval:.1f} 秒采集，c=单张采集，q=退出")

    with manifest.open("a", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        if write_header:
            writer.writerow(["raw", "face", "person", "label", "timestamp",
                             "confidence", "source"])
        while saved < args.target:
            frame = reader.get()
            if frame is None:
                time.sleep(0.05)
                continue
            found = largest_face(detector, frame)
            preview = frame.copy()
            if found is None:
                cv2.putText(preview, "NO FACE", (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1.4, (0, 0, 255), 3)
            else:
                (x0, y0, x1, y1), _ = found
                cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 255, 0), 3)
            status = f"{args.label} {saved}/{args.target} {'CAPTURE' if auto else 'PAUSED'}"
            cv2.putText(preview, status, (30, 110), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 0), 2)
            # Display a smaller preview; saved crops remain full resolution.
            if preview.shape[1] > 1280:
                scale = 1280.0 / preview.shape[1]
                preview = cv2.resize(preview, None, fx=scale, fy=scale,
                                     interpolation=cv2.INTER_AREA)
            cv2.imshow("one-person expression capture", preview)

            now = time.monotonic()
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto = not auto
                next_save = now
            force = key == ord("c")
            if (force or (auto and now >= next_save)) and found is not None:
                (x0, y0, x1, y1), crop = found
                save_label = args.label
                out_dir = base_dir / save_label
                raw_dir = out_dir / "raw"
                face_dir = out_dir / "face"
                raw_dir.mkdir(parents=True, exist_ok=True)
                face_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000:06d}"
                raw_path = raw_dir / f"{stamp}.jpg"
                face_path = face_dir / f"{stamp}.jpg"
                cv2.imwrite(str(raw_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(face_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                writer.writerow([str(raw_path), str(face_path), args.person, save_label,
                                 time.time(), "manual", "manual"])
                mf.flush()
                saved += 1
                print(f"saved {saved}/{args.target}: {face_path}", flush=True)
                next_save = now + args.sample_interval

    reader.close()
    cv2.destroyAllWindows()
    print(f"完成：{saved} 张有效人脸，全部保存到手动选择的标签 {args.label}")


if __name__ == "__main__":
    main()
