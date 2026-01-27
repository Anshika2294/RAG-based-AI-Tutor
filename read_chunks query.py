import os
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 1. Load embedding model
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

def create_embedding(text_list):
    """
    text_list: List[str]
    returns: np.ndarray (num_texts, 384)
    """
    embeddings = model.encode(
        text_list,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    return embeddings


# -----------------------------
# 2. Read JSON files & create embeddings
# -----------------------------
jsons = os.listdir("jsons")
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}", encoding="utf-8") as f:
        content = json.load(f)

    print(f"Creating embeddings for {json_file}")

    texts = [c["text"] for c in content["chunks"]]
    embeddings = create_embedding(texts)

    for i, chunk in enumerate(content["chunks"]):
        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embeddings[i]   # keep as numpy for similarity
        chunk_id += 1
        my_dicts.append(chunk)



# -----------------------------
# 3. Create DataFrame
# -----------------------------
df = pd.DataFrame.from_records(my_dicts)
print("Total chunks:", df.shape[0])
df.to_json("embeddings.json", orient="records")

embeddings_matrix = np.vstack(df["embedding"].values)
pd.DataFrame(embeddings_matrix).to_csv("embeddings_only.csv", index=False)

print("Embeddings saved to embeddings_only.csv")


# -----------------------------
# 4. Ask user query
# -----------------------------
incoming_query = input("\nAsk a question: ")

query_embedding = create_embedding([incoming_query])[0]


# -----------------------------
# 5. Cosine similarity search
# -----------------------------
chunk_embeddings = np.vstack(df["embedding"].values)

similarities = cosine_similarity(
    chunk_embeddings,
    [query_embedding]
).flatten()

# -----------------------------
# 6. Top-k results
# -----------------------------
top_k = 3
top_indices = similarities.argsort()[::-1][:top_k]

results_df = df.loc[top_indices]

print("\nTop relevant chunks:\n")
for i, row in results_df.iterrows():
    print("Score:", similarities[i])
    print("Title:", row.get("title", "N/A"))
    print("Text:", row["text"])
    print("-" * 50)
