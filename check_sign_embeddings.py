import numpy as np

EMB_PATH = r"C:\Users\ramal\Documents\controlled learning\models\sign_embeddings.npy"

print("🔍 Loading sign embeddings...")
emb = np.load(EMB_PATH, allow_pickle=True).item()

print("\n✅ Total signs learned:", len(emb))
print("📌 Sample sign names:", list(emb.keys())[:5])

# sanity check for one known sign
sample_sign = "drink"

if sample_sign in emb:
    vec = emb[sample_sign]
    print(f"\n✅ '{sample_sign}' embedding found")
    print("Vector shape:", vec.shape)
    print("Vector stats → mean:", vec.mean(), " std:", vec.std())
else:
    print(f"\n❌ '{sample_sign}' not found in embeddings")
