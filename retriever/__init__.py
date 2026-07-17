"""
Retriever package.

Turns a natural language query into ranked results:
  query -> phrase parsing -> Stage 1 ANN recall -> Stage 2 sum-of-max rerank
  -> optional Stage 3 VLM verification -> top-k

Mirrors the indexer package's one-module-one-job structure. Nothing here
writes to the vector store — the retriever is read-only, which is what
lets indexing and querying run as fully independent processes.
"""
