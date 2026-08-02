import time
import threading
import cv2
import pygame
from ultralytics import YOLO

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------

# Replace with your phone's IP Webcam URL
IP_WEBCAM_URL = "http://10.40.187.250:8080/video"

CONFIDENCE_THRESHOLD = 0.5
MODEL_NAME = "yolov8n.pt"
PERSON_CLASS_ID = 0

# Alert sound file
ALERT_SOUND = r"D:\PROJECT\hUMAN DETECTER\chor.mp3"

# -------------------------------------------------------

print("Initializing sound...")
pygame.mixer.init()
alert_sound = pygame.mixer.Sound(ALERT_SOUND)

# Tracks whether a person is already present
person_present = False


def play_alert():
    """Play alert sound once."""
    if not pygame.mixer.get_busy():
        alert_sound.play()


def connect_to_stream(url, retries=5, delay=2):
    """Connect to IP Webcam stream."""

    for attempt in range(1, retries + 1):
        print(f"Connecting ({attempt}/{retries})...")

        cap = cv2.VideoCapture(url)

        if cap.isOpened():
            print("Connected!")
            return cap

        cap.release()
        time.sleep(delay)

    raise ConnectionError(
        "Unable to connect to IP Webcam.\n"
        "Check:\n"
        "- Phone and PC are on same WiFi\n"
        "- IP Webcam server is running\n"
        "- URL is correct"
    )


def main():

    global person_present

    print("Loading YOLO model...")
    model = YOLO(MODEL_NAME)

    cap = connect_to_stream(IP_WEBCAM_URL)

    prev_time = time.time()

    window_name = "Human Detection (Press Q to Quit)"

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Stream disconnected. Reconnecting...")
            cap.release()
            cap = connect_to_stream(IP_WEBCAM_URL)
            continue

        # --------------------------
        # Run YOLO Detection
        # --------------------------

        results = model(frame, verbose=False)

        person_count = 0

        for result in results:

            for box in result.boxes:

                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if cls == PERSON_CLASS_ID and conf >= CONFIDENCE_THRESHOLD:

                    person_count += 1

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Person {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

        # --------------------------
        # Play alert only once
        # --------------------------

        if person_count > 0:

            if not person_present:
                threading.Thread(
                    target=play_alert,
                    daemon=True
                ).start()

                person_present = True

        else:

            person_present = False

        # --------------------------
        # FPS
        # --------------------------

        current_time = time.time()

        fps = 1 / (current_time - prev_time)

        prev_time = current_time

        # --------------------------
        # Display Information
        # --------------------------

        cv2.putText(
            frame,
            f"People: {person_count}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
        )

        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()


if __name__ == "__main__":
    main()