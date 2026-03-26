import json

# STEP 1 mapping reuse
def load_class_map(path):
    class_map = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx, word = line.split(maxsplit=1)
            class_map[int(idx)] = word
    return class_map


# load mappings
class_map = load_class_map("./dataset/wlasl_class_list.txt")

# load json metadata
with open("./dataset/nslt_100.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

print("✅ JSON loaded. Total videos:", len(meta))
print("-" * 50)

# print first 10 entries only
count = 0
for video_id, info in meta.items():
    class_id = info["action"][0]
    subset = info["subset"]
    sign_name = class_map.get(class_id, "UNKNOWN")

    print(f"Video: {video_id}.mp4 | Sign: {sign_name} | Subset: {subset}")

    count += 1
    if count == 10:
        break
