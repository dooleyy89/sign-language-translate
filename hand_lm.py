import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = './models/hand_landmarker.task'

# mediapipe configurations
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options = BaseOptions(model_asset_path = model_path),
    running_mode = RunningMode.VIDEO, # process video frames
    num_hands = 2, # detects up to two hands
    min_hand_detection_confidence = 0.5, 
    min_hand_presence_confidence = 0.5,
    min_tracking_confidence = 0.5
)