import cv2
import time
import math
import numpy as np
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

image_to_use = cv2.imread("assets/spidey_gng.jpg")

cap = cv2.VideoCapture(0)


with HandLandmarker.create_from_options(options) as landmarker:
    start_time = time.monotonic()
    
    success, frame = cap.read()
    shape = frame.shape
    h, w = frame.shape[:2]
    image = cv2.resize(image_to_use, (w, h))
    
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
        
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        
        if result.hand_landmarks and len(result.hand_landmarks) == 2:
            
            hand_points = []

            for hand in result.hand_landmarks:
                
                h, w, _ = frame.shape
                
                thumb = (int(hand[4].x * w), int(hand[4].y * h))  #---thumb tip 
                index = (int(hand[8].x * w), int(hand[8].y * h))  #---index tip 
                
                hand_points.append([thumb, index])
                
            hand_points.sort(key=lambda hand: (hand[0][0] + hand[1][0]) / 2) # left then right hand
            left_hand = hand_points[0]
            right_hand = hand_points[1]
            
            left_hand.sort(key=lambda p: p[1]) #---top - bottom
            right_hand.sort(key=lambda p: p[1]) #---top - bottom
            
            points = [
                    left_hand[0],   # Top-left
                    right_hand[0],  # Top-right
                    right_hand[1],  # Bottom-right
                    left_hand[1]    # Bottom-left
                ]

            coords = np.array([points], dtype = np.int32)
            cv2.fillPoly(mask, coords, 255)
            output = np.where(mask[:, :, None] == 255, image, frame)
                
        else:
            output = frame
                
                
        cv2.imshow("Hand Tracking", output)
        
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

