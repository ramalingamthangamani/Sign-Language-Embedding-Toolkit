import os
import json
import shutil

VIDEO_DIR = "./dataset/videos"
OUT_DIR = "./organized_dataset_full"
JSON_FILE = "./dataset/WLASL_v0.3.json"

os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------
# Load WLASL v0.3 (list of gloss entries)
# --------------------------------------------------
with open(JSON_FILE, "r", encoding="utf-8") as f:
    meta = json.load(f)

copied = 0
missing = 0

# --------------------------------------------------
# Iterate correctly (2-level structure)
# --------------------------------------------------
for entry in meta:
    sign_name = entry["gloss"]
    instances = entry["instances"]

    for inst in instances:
        video_id = inst["video_id"]
        subset = inst["split"]   # train / val / test

        src = os.path.join(VIDEO_DIR, f"{video_id}.mp4")
        if not os.path.exists(src):
            missing += 1
            continue

        dst_dir = os.path.join(OUT_DIR, sign_name, subset)
        os.makedirs(dst_dir, exist_ok=True)

        dst = os.path.join(dst_dir, f"{video_id}.mp4")
        shutil.copy2(src, dst)
        copied += 1

# --------------------------------------------------
print("\n✅ ORGANIZATION COMPLETE (FULL WLASL)")
print("Videos copied :", copied)
print("Videos missing:", missing)
print("Output folder :", OUT_DIR)
