import cv2
import time
from fer.fer import FER


emotion_detector = FER()


cap = cv2.VideoCapture(0)

prev_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        continue

    
    results = emotion_detector.detect_emotions(frame)

    for face in results:

        
        x, y, w, h = face["box"]

        
        emotions = face["emotions"]

        
        dominant_emotion = max(
            emotions,
            key=emotions.get
        )

        confidence = emotions[dominant_emotion]

        
        moods = {
            "angry": "Frustrated",
            "disgust": "Displeased",
            "fear": "Anxious",
            "happy": "Joyful",
            "sad": "Sad",
            "surprise": "Shocked",
            "neutral": "Calm"
        }

        mood = moods.get(
            dominant_emotion,
            "Unknown"
        )

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Display dominant emotion
        cv2.putText(
            frame,
            f"{dominant_emotion}: {confidence:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display mood
        cv2.putText(
            frame,
            f"Mood: {mood}",
            (x, y + h + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # Display all emotion scores
        y_offset = y + h + 50

        for emotion, score in emotions.items():

            cv2.putText(
                frame,
                f"{emotion}: {score:.2f}",
                (x, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                1
            )

            y_offset += 20

    # Calculate actual FPS
    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    # Show frame
    cv2.imshow(
        "Face Expression Analyzer",
        frame
    )

    # Quit with q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()