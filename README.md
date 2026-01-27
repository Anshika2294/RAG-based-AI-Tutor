# RAG-based-AI-Tutor
┌───────────────────────────────┐
│         YouTube Video         │
│    │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│        Video Transcript       │
│ (Subtitles with timestamps)  │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│     Transcript Chunking       │
│  - text                       │
│  - start time (seconds)       │
│  - end time (seconds)         │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│   SentenceTransformer Model   │
│   (all-MiniLM-L6-v2)          │
│   → Text Embeddings (384d)    │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│     Vector Index (joblib)     │
│  - embeddings.joblib          │
│  - chunks_df.joblib           │
└───────────────┬───────────────┘
                │
        (QUERY TIME / )
                │
                ▼
┌───────────────────────────────┐
│        User Question          │
│  “What is tuple in Python?”  │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│   Question Embedding          │
│   (SentenceTransformer)       │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│  Cosine Similarity Search     │
│  (Top-K Relevant Chunks)      │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│        Prompt Builder         │
│  - Question                   │
│  - Retrieved transcript       │
│  - Instructions               │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│      Ollama LLM (llama3.x)    │
│  → Natural language answer    │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│   Final Output to User        │
│  - Answer                     │
│  - Video time range (mm:ss)   │
└───────────────────────────────┘
