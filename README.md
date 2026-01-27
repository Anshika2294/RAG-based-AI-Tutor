```mermaid
flowchart TD
    A[YouTube Video<br/>Python One Shot] --> B[Transcript]
    B --> C[Chunking<br/>with start/end time]
    C --> D[SentenceTransformer<br/>Embeddings]
    D --> E[Vector Store<br/>joblib]
    
    F[User Question] --> G[Question Embedding]
    G --> H[Cosine Similarity]
    E --> H
    
    H --> I[Top-K Relevant Chunks]
    I --> J[Prompt Builder]
    J --> K[Ollama LLM]
    K --> L[Answer + Time Range]
