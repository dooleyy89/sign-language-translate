import numpy as np

# file used to normalize landmarks and get landmarked features from webcam

def normalize_hand(landmarks):
    features = []

    # get wrist coordinate (first landmark)
    wrist = landmarks[0]

    for lm in landmarks:
        x = lm.x - wrist.x
        y = lm.y - wrist.y
        z = lm.z - wrist.z

        features.extend([x, y, z])

    return features

# gets coordinates of each landmark
def get_feats(results):
    features = []

    # left hand has 21 landmarks, 3 coords each landmark
    if results.left_hand_landmarks:
        features.extend(normalize_hand(results.left_hand_landmarks))
        left_present = 1
    else: # if there is no left hand present, create 63 blank coordinates
        features.extend([0.0] * 63)
        left_present = 0

    # right hand 
    if results.right_hand_landmarks:
        features.extend(normalize_hand(results.right_hand_landmarks))
        right_present = 1
    else:
        features.extend([0.0] * 63)
        right_present = 0

    # 
    if results.pose_landmarks:
        for lm in results.pose_landmarks:
            features.extend([lm.x, lm.y, lm.z])
    else:
        features.extend([0.0] * 99)

    # indicates whether left or right hand is included
    features.extend([left_present, right_present]) 

    return np.array(features, dtype=np.float32)