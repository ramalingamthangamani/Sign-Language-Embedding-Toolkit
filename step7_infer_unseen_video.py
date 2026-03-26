import os
import cv2
import numpy as np
import mediapipe as mp
from operator import itemgetter

# ======================================================
# PATHS
# ======================================================
VIDEO_PATH = r"C:\Users\ramal\Documents\controlled learning\input_video\unseen.mp4"
EMB_PATH   = r"C:\Users\ramal\Documents\controlled learning\models\sign_embeddings.npy"

# ======================================================
# LOAD EMBEDDINGS
# ======================================================
print("\n==============================================")
print("🧠 LEARN-BY-WATCHING : UNSEEN VIDEO INFERENCE")
print("==============================================")

print("📦 Loading learned sign embeddings...")
sign_embeddings = np.load(EMB_PATH, allow_pickle=True).item()
print(f"✅ Loaded {len(sign_embeddings)} learned signs\n")

# ======================================================
# MEDIAPIPE INIT
# ======================================================
mp_hands = mp.solutions.hands.Hands(max_num_hands=2)
mp_pose  = mp.solutions.pose.Pose()

# ======================================================
# FUNCTIONS
# ======================================================
def extract_pose(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_data = []

        # -------- HANDS --------
        hands_res = mp_hands.process(rgb)
        hands = []

        if hands_res.multi_hand_landmarks:
            for h in hands_res.multi_hand_landmarks[:2]:
                vec = []
                for lm in h.landmark:
                    vec.extend([lm.x, lm.y, lm.z])
                hands.append(vec)

        while len(hands) < 2:
            hands.append([0.0] * 21 * 3)

        for h in hands:
            frame_data.extend(h)

        # -------- BODY --------
        pose_res = mp_pose.process(rgb)
        if pose_res.pose_landmarks:
            for lm in pose_res.pose_landmarks.landmark:
                frame_data.extend([lm.x, lm.y, lm.z])
        else:
            frame_data.extend([0.0] * 33 * 3)

        frames.append(frame_data)

    cap.release()
    return np.array(frames, dtype=np.float32)


def normalize_motion(pose):
    pose = pose.reshape(pose.shape[0], -1, 3)
    center = pose.mean(axis=1, keepdims=True)
    pose = pose - center

    scale = np.linalg.norm(pose, axis=2).mean(axis=1, keepdims=True)
    scale[scale == 0] = 1.0
    pose = pose / scale[:, None, :]

    return pose.reshape(pose.shape[0], -1)


def infer_sign(video_path, top_k=3):
    print("🎥 Extracting pose from unseen video...")
    pose = extract_pose(video_path)

    print(f"📐 Total frames processed : {pose.shape[0]}")
    pose = normalize_motion(pose)

    emb = pose.mean(axis=0)

    distances = []
    for sign, ref_emb in sign_embeddings.items():
        dist = np.linalg.norm(emb - ref_emb)
        distances.append((sign, dist))

    distances.sort(key=itemgetter(1))
    return distances[:top_k]


# ======================================================
# RUN INFERENCE
# ======================================================
top_results = infer_sign(VIDEO_PATH, top_k=3)

print("\n==============================================")
print("🔍 INFERENCE RESULTS (TOP-3)")
print("==============================================")

for i, (sign, dist) in enumerate(top_results, start=1):
    print(f"{i}. {sign:<10} | similarity score : {round(dist, 4)}")

best_sign, best_score = top_results[0]

# ======================================================
# CONFIDENCE REASONING
# ======================================================
print("\n==============================================")
print("🧠 MODEL REASONING")
print("==============================================")

if best_score < 0.70:
    confidence = "HIGH"
elif best_score < 0.85:
    confidence = "MEDIUM"
else:
    confidence = "LOW"

print(f"Prediction : {best_sign}")
print(f"Score : {round(best_score, 4)}")

print("UNSEEN VIDEO INFERENCE COMPLETED")

