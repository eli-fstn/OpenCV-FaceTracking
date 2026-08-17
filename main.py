import cv2 as cv

MODEL_PATH = 'face_detection_yunet.onnx'
CONFIDENCE_THRESHOLD = 0.6

detector = cv.FaceDetectorYN.create(MODEL_PATH, '', (320, 320), CONFIDENCE_THRESHOLD)

cap = cv.VideoCapture(0)

print("Camera starting... Press 'q' to quit.")

while True:
    success, img = cap.read()
    if not success:
        break

    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)

    if faces is not None:
        for face in faces:
            x, y, fw, fh = face[:4].astype(int)
            confidence = face[-1]

            cv.rectangle(img, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
            cv.putText(img, f"{confidence*100:.1f}%", (x, y - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv.imshow('Face Tracking', img)

    key = cv.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv.destroyAllWindows()