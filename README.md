# Video-Based Question Answering System (RAG)

## Overview

This project implements a video-grounded Question Answering system using Retrieval-Augmented Generation (RAG).
It allows users to ask natural language questions about a long educational video and receive:

✅ A clear, human-like answer

⏱️ The exact video time range where the concept is explained

❌ No hallucinated or out-of-context information

 
## Key Idea

Large Language Models (LLMs) are powerful but do not know where their answers come from.
This project solves that problem by:

1.Retrieving only relevant video transcript segments

2.Passing them to an LLM with a strict prompt

3.Showing exact timestamps for attribution

This makes the system trustworthy, explainable, and educational.

## System Architecture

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



## Technologies Used

| Component | Technology |
|----------|-----------|
| Retrieval Model | SentenceTransformer (all-MiniLM-L6-v2) |
| Similarity Metric | Cosine Similarity |
| LLM | Ollama (llama3.x) |
| Language | Python |

