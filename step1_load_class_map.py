print("✅ Python file is running")

FILE_PATH = "./dataset/wlasl_class_list.txt"
print("Trying to load:", FILE_PATH)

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


class_map = load_class_map(FILE_PATH)

print("File loaded successfully")
print("Total classes:", len(class_map))
print("Class 0  ->", class_map.get(0))
print("Class 1  ->", class_map.get(1))
print("Class 53 ->", class_map.get(53))
