"""
Indexer package.

Turns raw images into a searchable multi-vector representation:
  raw image -> preprocess -> scene tag -> garment detection -> region crops
  -> region embeddings + global embedding -> vector store

Every module here does exactly one job and takes/returns plain Python
objects (PIL Images, dicts, lists) rather than framework-specific types,
so any single stage can be swapped without touching the others.
"""
