import cv2, time, hand_lm, csv, data # computer vision and time library, and hand_lm file
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn

# define MLP class
class MLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.fc1 = nn.Linear(input_size, 128)
        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()

        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)

        x = self.fc2(x)
        x = self.relu2(x)

        x = self.fc3(x)

        return x

# load the trained model from .pth file
checkpoint = torch.load(
    "asl_model.pth",
    map_location = "cpu",
    weights_only = True
)

# load class names
classes = checkpoint["classes"]

# create new mlp using trained model
model = MLP(
    input_size=checkpoint["input_size"],
    num_classes=len(classes)
)

# load parameters, w & b
model.load_state_dict(checkpoint["model_state_dict"])
model.eval() # set to eval mode


try:
    # prepare data file to receive more data
    with open(data.data_dir, "a", newline="") as file:
        writer = csv.writer(file)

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

                predicted_letter = ""
                confidence = None

                # if hands are detected
                if results.hand_landmarks:
                    hand = results.hand_landmarks[0]

                    # get coordinates from wrist
                    wrist_x = hand[0].x
                    wrist_y = hand[0].y
                    wrist_z = hand[0].z

                    # flatten the landmarks
                    flat_landmarks = []

                    for lm in hand:
                        flat_landmarks.extend([
                            lm.x - wrist_x,
                            lm.y - wrist_y,
                            lm.z - wrist_z
                        ])

                    input_tensor = torch.tensor(
                        flat_landmarks,
                        dtype=torch.float32
                    ).unsqueeze(0)

                    with torch.no_grad():
                        outputs = model(input_tensor)

                        probabilities = torch.softmax(outputs, dim=1)
                        predicted_index = probabilities.argmax(dim=1).item()
                        predicted_letter = classes[predicted_index]

                        confidence = probabilities[0, predicted_index].item()
                    
                    # for each landmark in the hand
                    for hand_landmarks in results.hand_landmarks:
                        # draw all 21 landmarks for each hand
                        for landmark in hand_landmarks:
                            height, width, _ = frame.shape

                            x = int(landmark.x * width)
                            y = int(landmark.y * height)

                            # create circle on the frame at the coordinates, color it
                            cv2.circle(frame, (x,y), 5, (255,0,255), -1)

                        # draw connecting lines
                        connections = (mp.tasks.vision.
                                    HandLandmarksConnections.HAND_CONNECTIONS)

                        for connection in connections:
                            start = hand_landmarks[connection.start]
                            end = hand_landmarks[connection.end]

                            start_point = (int(start.x * width), int(start.y * height))

                            end_point = (int(end.x * width), int(end.y * height))

                            cv2.line(frame, start_point, end_point, (255,0,0), 2)

                if confidence is not None:
                    text = (
                        f'Letter: {predicted_letter} '
                        f'{confidence * 100:.1f}%'
                    )
                else:
                    text = ""

                cv2.putText(
                    frame,
                    text,
                    (300,90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2
                )

                cv2.imshow("LiveWebcam", frame) # display the current frame

                key = cv2.waitKey(1)
                label = None

                if key == ord("x"):
                    break # if user presses X then end loop
                elif key == ord("q"): 
                    # if there's no hand on the screen then there's
                    # no data to process
                    if not results.hand_landmarks:
                        continue
                    
                    # use the first detected hand
                    hand_landmarks = results.hand_landmarks[0]

                    # get coordinates from wrist
                    wrist_x = hand_landmarks[0].x
                    wrist_y = hand_landmarks[0].y
                    wrist_z = hand_landmarks[0].z

                    # flatten the landmarks
                    flat_landmarks = []

                    for lm in hand_landmarks:
                        flat_landmarks.extend([
                            lm.x - wrist_x,
                            lm.y - wrist_y,
                            lm.z - wrist_z
                        ])

                    row = flat_landmarks + ["G"]

                    # save row to csv
                    writer.writerow(row)
                    file.flush()
                    
                    data.counter += 1
                    print(data.counter)

            

finally:
    # releases video capture, closes all opened windows
    camera.release()
    cv2.destroyAllWindows()