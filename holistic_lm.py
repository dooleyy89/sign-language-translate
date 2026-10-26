import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = './models/holistic_landmarker.task'

# mediapipe configurations
BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HolisticLandmarkerOptions(
    base_options = BaseOptions(model_asset_path = model_path),
    running_mode = RunningMode.VIDEO,
    min_face_detection_confidence = 0.5,
    min_pose_detection_confidence = 0.5,
    min_hand_landmarks_confidence = 0.5
)