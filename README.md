# video-rag-qa

Retrieval-augmented Q&A over video transcripts.

- `videogpt/` – Django Channels websocket backend: BGE embeddings + FAISS search over transcripts, answers via a local LLM; includes the embedding notebook and sample index.
- `video-splitter/` – faster-whisper transcription and LLM-based chapter splitting of long videos/podcasts.
- `video-ai-model/` – Whisper/YouTube transcription and QA model fine-tuning notebook.
- `datasets/` – QA training data (`QA.json`, `QA2.json`) and the physics topic outline (`topics.txt`).
