import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

# ========= ABSOLUTE PATHS =========
DATASET_DIR = r"C:\Users\ramal\Documents\controlled learning\organized_dataset_full"
OUTPUT_DIR  = r"C:\Users\ramal\Documents\controlled learning\extracted_pose_full"

print("SCRIPT STARTED")
print("Dataset dir exists:", os.path.exists(DATASET_DIR))

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========= MediaPipe Init =========
mp_hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_pose = mp.solutions.pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ========= POSE EXTRACTION =========
def extract_pose_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames_pose = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_data = []

        # -------- HANDS (2 HANDS FIXED) --------
        hand_res = mp_hands.process(rgb)
        hands = []

        if hand_res.multi_hand_landmarks:
            for hand in hand_res.multi_hand_landmarks[:2]:
                hand_vec = []
                for lm in hand.landmark:
                    hand_vec.extend([lm.x, lm.y, lm.z])
                hands.append(hand_vec)

        while len(hands) < 2:
            hands.append([0.0] * 21 * 3)

        for h in hands:
            frame_data.extend(h)

        # -------- BODY POSE (33 POINTS) --------
        pose_res = mp_pose.process(rgb)
        if pose_res.pose_landmarks:
            for lm in pose_res.pose_landmarks.landmark:
                frame_data.extend([lm.x, lm.y, lm.z])
        else:
            frame_data.extend([0.0] * 33 * 3)

        frames_pose.append(frame_data)

    cap.release()
    return np.array(frames_pose, dtype=np.float32)

# ========= MAIN LOOP (RESUMABLE) =========
for sign in os.listdir(DATASET_DIR):
    sign_path = os.path.join(DATASET_DIR, sign)
    if not os.path.isdir(sign_path):
        continue

    print(f"\n➡️ Processing sign: {sign}")
    out_sign_dir = os.path.join(OUTPUT_DIR, sign)
    os.makedirs(out_sign_dir, exist_ok=True)

    for subset in ["train", "val", "test"]:
        subset_path = os.path.join(sign_path, subset)
        if not os.path.exists(subset_path):
            continue

        print(f"   Subset: {subset}")
        out_subset_dir = os.path.join(out_sign_dir, subset)
        os.makedirs(out_subset_dir, exist_ok=True)

        videos = os.listdir(subset_path)

        for vid in tqdm(videos, desc=f"{sign}/{subset}"):
            video_path = os.path.join(subset_path, vid)
            out_file = os.path.join(out_subset_dir, vid.replace(".mp4", ".npy"))

            # ✅ SKIP IF ALREADY PROCESSED
            if os.path.exists(out_file):
                continue

            try:
                pose = extract_pose_from_video(video_path)
                np.save(out_file, pose)
            except KeyboardInterrupt:
                print("\n⛔ Stopped by user. Safe to resume later.")
                raise
            except Exception as e:
                print(f"⚠️ Error processing {vid}: {e}")

print("\n✅ POSE EXTRACTION COMPLETE")
