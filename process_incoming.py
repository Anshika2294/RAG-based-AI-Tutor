import pandas as pd
import numpy as np
import joblib
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. SentenceTransformer for RETRIEVAL
# =====================================================
model = SentenceTransformer("all-MiniLM-L6-v2")

def create_embedding(text_list):
    return model.encode(text_list, convert_to_numpy=True)


# =====================================================
# 2. Ollama LLM for ANSWER GENERATION
# =====================================================
def inference(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        }
    )

    if r.status_code != 200:
        raise RuntimeError("Ollama LLM failed")

    return r.json()["response"]


# =====================================================
# 3. Load indexed data
# embeddings.joblib  -> numpy array (N, 384)
# chunks_df.joblib   -> DataFrame (title, number, start, end, text)
# =====================================================
chunk_embeddings = joblib.load("embeddings.joblib")
df = joblib.load("chunks_df.joblib")

print("Embeddings shape:", chunk_embeddings.shape)
print("Metadata shape:", df.shape)


# =====================================================
# 4. User question
# =====================================================
incoming_query = input("\nAsk a Question: ")
question_embedding = create_embedding([incoming_query])[0]


# =====================================================
# 5. Similarity search (SentenceTransformer)
# =====================================================
similarities = cosine_similarity(
    chunk_embeddings,
    [question_embedding]
).flatten()

top_results = 5
top_indices = similarities.argsort()[::-1][:top_results]
new_df = df.iloc[top_indices]


# =====================================================
# 6. Prompt (COURSE + VIDEO GUIDANCE STYLE)
# =====================================================
prompt = f"""
You are teaching Python using Shraddha Khapra's Apna College Python One Shot tutorial.

Below are subtitle chunks from the video. Each chunk contains:
- start time (in seconds)
- end time (in seconds)
- text spoken at that time

Video Chunks:
{new_df[["start", "end", "text"]].to_json(orient="records")}

---------------------------------
User Question:
"{incoming_query}"

Instructions:
- Answer in a friendly, human teaching style.
- Explain which concept is taught and where.
- Clearly mention the timestamp range (start → end).
- Guide the user to jump to that exact part of the video.
- If the question is unrelated to Python, say:
  "I can only answer questions related to the Python course."
- Do NOT mention JSON or chunks in your response.
"""


# 7. Save prompt (optional, for debugging)

with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)


# =====================================================
# 8. Generate answer using Ollama
# =====================================================
response = inference(prompt)
print("\n================ ANSWER ================\n")
print(response)


# =====================================================
# 9. Save response (optional)
# =====================================================
with open("response.txt", "w", encoding="utf-8") as f:
    f.write(response)
