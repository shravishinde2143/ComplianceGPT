from pathlib import Path
import sys
import json

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from vectorstore.load import CHUNKS_DIR, COLLECTION_NAME, chunk_point_id, get_client

categories = [p.name for p in CHUNKS_DIR.iterdir() if p.is_dir()]
print('CATEGORIES:', categories)

client = get_client()
collections = [c.name for c in client.get_collections().collections]
if COLLECTION_NAME not in collections:
    print('NO_COLLECTION')
    sys.exit(2)

results = {}
for category in categories:
    chunk_dir = CHUNKS_DIR / category
    chunk_files = sorted(chunk_dir.glob('*_chunks.json'))
    total_chunks = 0
    for cf in chunk_files:
        data = json.loads(cf.read_text(encoding='utf-8'))
        total_chunks += len(data)

    # Check existence of first chunk in each doc as a quick probe
    missing_docs = 0
    for cf in chunk_files:
        data = json.loads(cf.read_text(encoding='utf-8'))
        if not data:
            continue
        first_id = chunk_point_id(data[0]['chunk_id'])
        existing = client.retrieve(collection_name=COLLECTION_NAME, ids=[first_id])
        if not existing:
            missing_docs += 1

    results[category] = {'chunk_files': len(chunk_files), 'total_chunks': total_chunks, 'missing_doc_files': missing_docs}

for k, v in results.items():
    print(k, v)

print('Done')
