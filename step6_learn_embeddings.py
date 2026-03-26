import os
import numpy as np
from tqdm import tqdm

# ===== PATHS =====
INPUT_DIR = r"C:\Users\ramal\Documents\controlled learning\normalized_pose"
OUTPUT_DIR = r"C:\Users\ramal\Documents\controlled learning\models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("🔥 STEP 6 – LEARN-BY-WATCHING STARTED")

sign_embeddings = {}

# ===== LOOP THROUGH SIGNS =====
for sign in os.listdir(INPUT_DIR):
    sign_path = os.path.join(INPUT_DIR, sign)
    if not os.path.isdir(sign_path):
        continue

    all_sequences = []

    print(f"\n➡️ Learning sign: {sign}")

    for subset in ["train"]:   # learn ONLY from train set
        subset_path = os.path.join(sign_path, subset)
        if not os.path.exists(subset_path):
            continue

        for f in tqdm(os.listdir(subset_path), desc=f"{sign}/train"):
            seq = np.load(os.path.join(subset_path, f))  # (frames, 225)

            # temporal pooling (mean over time)
            seq_embedding = seq.mean(axis=0)  # (225,)
            all_sequences.append(seq_embedding)

    if len(all_sequences) == 0:
        continue

    # final sign embedding = average of all people
    sign_embeddings[sign] = np.mean(all_sequences, axis=0)

# ===== SAVE =====
out_file = os.path.join(OUTPUT_DIR, "sign_embeddings.npy")
np.save(out_file, sign_embeddings)

print("\n SIGN EMBEDDINGS LEARNED")
print("Saved to:", out_file)
