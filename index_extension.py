
import cv2
import time
import math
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


with HandLandmarker.create_from_options(options) as landmarker:
    start_time = time.monotonic()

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
                
                index_tip = hand[8]
                index_mcp = hand[5]

                h, w, _ = frame.shape

                cxt = int(index_tip.x * w)
                cyt = int(index_tip.y * h)
                
                cxm = int(index_mcp.x * w)
                cym = int(index_mcp.y * h)
                distance = math.hypot(
                    index_tip.x - index_mcp.x,
                    index_tip.y - index_mcp.y
                )

                if distance < 0.10:
                    
                    cv2.putText(frame,
                                "CURLED",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 255, 0),
                                2
                            )
                else:
                    
                    cv2.putText(frame,
                                "NOT CURLED",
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
                    (cxm, cym),
                    5,
                    (0, 255, 0),
                    -1
                )
                
        cv2.imshow("Hand Tracking", frame)
        
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

