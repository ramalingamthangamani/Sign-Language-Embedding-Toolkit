import os
import numpy as np
from tqdm import tqdm

# ===== PATHS =====
INPUT_DIR = r"C:\Users\ramal\Documents\controlled learning\extracted_pose"
OUTPUT_DIR = r"C:\Users\ramal\Documents\controlled learning\normalized_pose"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(" MOTION NORMALIZATION STARTED")

# ===== NORMALIZATION FUNCTIONS =====

def normalize_motion(pose):
    """
    pose shape: (frames, features)
    features = 225 (2 hands + body)
    """

    # reshape to (frames, joints, 3)
    pose = pose.reshape(pose.shape[0], -1, 3)

    # ----- 1. Center body -----
    center = pose.mean(axis=1, keepdims=True)
    pose = pose - center

    # ----- 2. Scale normalization -----
    scale = np.linalg.norm(pose, axis=2).mean(axis=1, keepdims=True)
    scale[scale == 0] = 1.0
    pose = pose / scale[:, None, :]

    # flatten back
    pose = pose.reshape(pose.shape[0], -1)

    return pose.astype(np.float32)

# ===== MAIN LOOP =====
for sign in os.listdir(INPUT_DIR):
    sign_path = os.path.join(INPUT_DIR, sign)
    if not os.path.isdir(sign_path):
        continue

    print(f"\n➡️ Normalizing sign: {sign}")
    out_sign_dir = os.path.join(OUTPUT_DIR, sign)
    os.makedirs(out_sign_dir, exist_ok=True)

    for subset in ["train", "val", "test"]:
        subset_path = os.path.join(sign_path, subset)
        if not os.path.exists(subset_path):
            continue

        out_subset_dir = os.path.join(out_sign_dir, subset)
        os.makedirs(out_subset_dir, exist_ok=True)

        files = os.listdir(subset_path)
        for f in tqdm(files, desc=f"{sign}/{subset}"):
            in_file = os.path.join(subset_path, f)
            out_file = os.path.join(out_subset_dir, f)

            pose = np.load(in_file)
            norm_pose = normalize_motion(pose)
            np.save(out_file, norm_pose)

print("\nCOMPLETE – MOTION NORMALIZED")
