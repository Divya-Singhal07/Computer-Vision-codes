
import cv2
import time
import math
import statistics
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions( 
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

cap = cv2.VideoCapture(0)

pinch = []
unpinch = []

with HandLandmarker.create_from_options(options) as landmarker:
    start_time = time.monotonic()
    state = None

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.monotonic() - start_time) * 1000)

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        if result.hand_landmarks:

            for hand in result.hand_landmarks:
                
                wrist = hand[0]
                middle = hand[12]
                
                thumb = hand[4]
                index = hand[8]

                h, w, _ = frame.shape

                cxt = int(thumb.x * w)
                cyt = int(thumb.y * h)
                
                cxi = int(index.x * w)
                cyi = int(index.y * h)
                
                distance = math.hypot(
                    thumb.x - index.x,
                    thumb.y - index.y
                )
                size = math.hypot(
                    wrist.x - middle.x,
                    wrist.y - middle.y
                )
                
                normal = distance / size
                
                if normal < 0.25:
                    
                    cv2.putText(frame,
                                "PINCH DETECTED",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 255, 0),
                                2
                            )
                    
                cv2.circle(
                    frame,
                    (cxt, cyt),
                    5,
                    (0, 255, 0),
                    -1
                )
                cv2.circle(
                    frame,
                    (cxi, cyi),
                    5,
                    (0, 255, 0),
                    -1
                )
                
                cv2.putText(
                    frame,
                    f"State: {state} | Pinch: {len(pinch)} | Unpinch: {len(unpinch)}",
                    (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )
                
                
        cv2.imshow("Hand Tracking", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            if len(pinch) == 10:
                continue
            state = 'pinch'
            pinch.append(normal)
            
        if key == ord('u'):
            if len(unpinch) == 10:
                continue
            state = 'unpinch'
            unpinch.append(normal)

        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

if pinch and unpinch:
    avg_pinch = statistics.mean(pinch)
    avg_unpinch = statistics.mean(unpinch)
    avg = (avg_pinch + avg_unpinch) / 2
    print('threshold:', avg)
else:
    print("Insufficient data collected")