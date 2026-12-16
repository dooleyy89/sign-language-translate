import cv2, time, holistic_lm, body_feats # computer vision and time library, and holistic file
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import deque

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        output, (hidden, cell) = self.lstm(x)
        last_output = output[:,-1,:]
        output = self.fc(last_output)
        return output

checkpoint = torch.load(
    "asl_lstm.pth",
    map_location="cpu",
    weights_only=True
)

classes = checkpoint["classes"]

model = LSTM(
    input_size=checkpoint["input_size"],
    hidden_size=checkpoint["hidden_size"],
    num_classes=len(classes)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Number of recordings saved to a file when recording data
total_recordings = 60 
recordings_complete = 0

predicting = False
state = "IDLE"

sentence = []
sequence = []

sentence_text = ""
predicted_word = ""
confidence = 0.0

# movement detection
prev_hand_pos = None
movement_threshold = 0.002

# frame timing
idle_frames = 0
cooldown_frames = 0

min_seq_len = 10
max_seq_len = 100

idle_threshold = 12
cooldown_time = 25

recording = False

sequence_length = 40

camera = cv2.VideoCapture(0)

try:
    if not camera.isOpened(): # check if camera opened
        print("\033[31m Failed to open camera \033[0m")
        raise SystemExit # stops the program

    with holistic_lm.HolisticLandmarker.create_from_options(holistic_lm.options) as landmarker:
        while True:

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
            
            # detect hands and landmarks from the vide  o
            results = landmarker.detect_for_video(mp_image, timestamp_ms)
            frame_feats = body_feats.get_feats(results)

            # get hand coords
            current_hand_pos = frame_feats[:126]

            # check if hands are present
            hands_visible = frame_feats[225] == 1 or frame_feats[226] == 1

            movement = 0.0

            # check how hands have changed from previous pos
            if prev_hand_pos is not None and hands_visible:
                movement = np.mean(np.abs(current_hand_pos - prev_hand_pos))

            prev_hand_pos = current_hand_pos.copy()

            moving = movement > movement_threshold

            if predicting:
                if state == "IDLE":
                    if moving and hands_visible:
                        state = "RECORDING"
                        sequence = [] 

                        sequence.append(frame_feats)
                        idle_frames = 0

                        print("sign started")
                elif state == "RECORDING":
                    sequence.append(frame_feats)

                    if moving:
                        idle_frames = 0
                    else:
                        idle_frames += 1

                    if idle_frames >= idle_threshold:
                        if min_seq_len <= len(sequence) <= max_seq_len:
                            state = "PREDICTING"
                            print("sign finished")
                        else:
                            state = "IDLE"
                            sequence = []

                    elif len(sequence) >= max_seq_len:
                        state = "PREDICTING"

                elif state == "PREDICTING":
                    
                    sequence_arr = np.array(sequence, dtype=np.float32)

                    indices = np.linspace(0, len(sequence_arr) - 1, 40).astype(int)
                    sequence_resized = sequence_arr[indices]

                    input_tensor = torch.tensor(sequence_resized).unsqueeze(0)

                    with torch.no_grad():
                        outputs = model(input_tensor)
                        probabilities = torch.softmax(outputs, dim=1)

                        top_probs, top_indices = torch.topk(probabilities, 3, dim=1)

                        for i in range(3):
                            word = classes[top_indices[0][i].item()]
                            prob = top_probs[0][i].item()

                            print(f"{word}: {prob:.1%}")

                        confidence_tensor, predicted_idx = torch.max(probabilities, dim=1)
                        predicted_word = classes[predicted_idx.item()]
                        confidence = confidence_tensor.item()
                        sentence.append(predicted_word)
                        sentence_text = " ".join(sentence)

                    print(f"{predicted_word}: {confidence:.1%}")

                    state = "COOLDOWN"
                    cooldown_frames = 0

                elif state == "COOLDOWN":
                    cooldown_frames += 1
                    if cooldown_frames >= cooldown_time:
                        state = "IDLE"
                        sequence = []
                        idle_frames = 0

            # Display recording status
            if recording:
                display_text = f"Recording: {len(sequence)}/{sequence_length}"
                color = (0, 0, 255)
            elif predicting:
                if state == "IDLE":
                    display_text = "no sign"
                elif state == "RECORDING":
                    display_text = f"Recording sign: {len(sequence)}"
                elif state == "PREDICTING":
                    display_text = "Predicting sign.."
                elif state == "COOLDOWN":
                    display_text = f"{predicted_word}: {confidence:.1%}"
                color = (255,255,0)
            else:
                display_text = "Press R to record | P to predict | X to exit"
                color = (0, 255, 0)

            cv2.putText(
                frame,
                display_text,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                sentence_text,
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.imshow("Live Webcam", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("x"):
                break
            
            elif key == ord("r") and not recording and not predicting and recordings_complete == 0:
                sequence = []
                recording = True
                print("recording started")
                label = input("Enter the word signed: ").strip().upper()

            elif key == ord("p") and not recording:
                predicting = not predicting

                sentence = []
                sequence = []
                state = "IDLE"

                sentence_text = ""
                predicted_word = ""
                confidence = 0.0

                idle_frames = 0
                cooldown_frames = 0
                prev_hand_pos = None

                if predicting:
                    print("P mode ON")
                else:
                    print("P mode OFF")

            elif key == ord("c") and predicting:
                sentence.clear()
                sentence_text = ""
            elif key == 8 and predicting: # backspace
                if sentence:
                    sentence.pop()
                    sentence_text = " ".join(sentence)
            elif key == 13 and predicting: # enter
                print("final sentence:", sentence_text)
            
            if recording:

                frame_feats = body_feats.get_feats(results)
                sequence.append(frame_feats)
            
                if len(sequence) >= sequence_length:
                    recording = False
                    print("recording stop")
            
                    if label:
                        save_dir = Path("data/words") / label
                        save_dir.mkdir(parents=True, exist_ok=True)

                        recording_id = 1

                        while True:
                            save_path = save_dir / f"recording_{recording_id:03d}.npy"

                            if not save_path.exists():
                                break

                            recording_id += 1

                        np.save(save_path, np.array(sequence, dtype=np.float32))

                        recordings_complete += 1
            
                        print(f"Saved {save_path}")

                    sequence = []

                    if recordings_complete >= total_recordings:
                        break
                    else:
                        recording = True
    
finally:
    # releases video capture, closes all opened windows
    camera.release()
    cv2.destroyAllWindows()