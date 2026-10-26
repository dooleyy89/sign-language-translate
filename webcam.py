import cv2, time, hand_lm # computer vision and time library, and hand_lm file
import mediapipe as mp
import numpy as np

camera = cv2.VideoCapture(0) # opens first available video source

if not camera.isOpened(): # check if camera opened
    print("\033[31m Failed to open camera \033[0m")
    raise SystemExit # stops the program

# creates a new hand landmarker
with hand_lm.HandLandmarker.create_from_options(hand_lm.options) as landmarker:
    while True: # repeatedly capture frames

        # capture a frame
        captured, frame = camera.read()

        # if failed to capture a frame 
        if not captured:
            print("\033[31m Failed to capture frame \033[0m")
            break # if the frame failed to read then end the loop

        # flips image horizontally
        frame = cv2.flip(frame, 1) 

        # opencv uses bgr, mediapipe wants rgb
        # convert the image from BGR to RBG
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # convert image into mediapipe image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data = np.ascontiguousarray(rgb_frame))

        # generate timestamp in milliseconds
        timestamp_ms = time.monotonic_ns() // 1_000_000

        # detect hands and landmarks from the video
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        # if hands are detected
        if results.hand_landmarks:

            # for each landmark in the hand
            for hand_landmarks in results.hand_landmarks:
                # draw all 21 landmarks for each hand
                for landmark in hand_landmarks:
                    height, width, _ = frame.shape

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(frame, (x,y), 5, (255,0,100), -1)

                # draw connecting lines
                connections = (mp.tasks.vision.
                               HandLandmarksConnections.HAND_CONNECTIONS)

                for connection in connections:
                    start = hand_landmarks[connection.start]
                    end = hand_landmarks[connection.end]

                    height, width, _ = frame.shape

                    start_point = (int(start.x * width), int(start.y * height))

                    end_point = (int(end.x * width), int(end.y * height))

                    cv2.line(frame, start_point, end_point, (255,0,0), 2)

        cv2.imshow("LiveWebcam", frame) # display the current frame

        if cv2.waitKey(1) & 0xFF == ord("x"):
            break # if user presses X then end loop

    # releases video capture, closes all opened windows
    camera.release()
    cv2.destroyAllWindows()