from pathlib import Path
import json
import sys
import os

# Ensure project root is on sys.path so imports like `embeddings` resolve
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.embedder import get_default_embedder

CHUNKS_DIR = Path(__file__).resolve().parent.parent / 'data' / 'processed' / 'chunks' / 'acts'

# Find a chunks file
files = sorted(CHUNKS_DIR.glob('*_chunks.json'))
if not files:
    print('NO_CHUNKS')
    sys.exit(2)

with open(files[0], 'r', encoding='utf-8') as f:
    chunks = json.load(f)

if not chunks:
    print('EMPTY_CHUNKS')
    sys.exit(3)

text = chunks[0].get('text', '')[:1000]
embedder = get_default_embedder()
vecs = embedder.embed_texts([text])
print('MODEL:', embedder.model_name)
print('DIMENSION:', embedder.dimension)
print('SHAPE:', vecs.shape)
print('SAMPLE_FIRST5:', vecs[0][:5].tolist())
print('OK')
