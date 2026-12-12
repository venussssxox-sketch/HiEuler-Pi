"""Computer-side baseline for YuNet keypoints + MobileFaceNet expression labels."""

import argparse
import cv2
import numpy as np
import onnxruntime as ort


LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
REFERENCE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--face-model", default="source/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--expression-model", default="source/facial_expression_mobilefacenet-clean.onnx")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"cannot read image: {args.image}")
    detector = cv2.FaceDetectorYN_create(args.face_model, "", (640, 640), 0.35, 0.3, 5000)
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    if faces is None or len(faces) == 0:
        print("faces=0")
        return

    face = faces[np.argmax(faces[:, 2] * faces[:, 3])]
    landmarks = face[4:14].reshape(5, 2).astype(np.float32)
    transform, _ = cv2.estimateAffine2D(landmarks, REFERENCE)
    aligned = cv2.warpAffine(image, transform, (112, 112)).astype(np.float32) / 255.0
    aligned = ((aligned - 0.5) / 0.5).transpose(2, 0, 1)[None]
    session = ort.InferenceSession(args.expression_model, providers=["CPUExecutionProvider"])
    logits = session.run(None, {session.get_inputs()[0].name: aligned})[0][0]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    label = int(probabilities.argmax())
    print(
        "faces=1 x=%.1f y=%.1f w=%.1f h=%.1f detector_conf=%.4f expression=%s expression_conf=%.4f"
        % (*face[:4], face[14], LABELS[label], probabilities[label])
    )


if __name__ == "__main__":
    main()
