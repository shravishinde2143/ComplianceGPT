from pathlib import Path
import sys
import json

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from vectorstore.load import CHUNKS_DIR, COLLECTION_NAME, chunk_point_id, get_client

category = "acts"
chunk_dir = CHUNKS_DIR / category
if not chunk_dir.exists():
    print("NO_CHUNKS_DIR")
    sys.exit(2)

# Gather all chunk ids
chunk_files = sorted(chunk_dir.glob("*_chunks.json"))
chunk_ids = []
for cf in chunk_files:
    data = json.loads(cf.read_text(encoding='utf-8'))
    for c in data:
        chunk_ids.append(c['chunk_id'])

print('CHUNK_FILES:', len(chunk_files))
print('TOTAL_CHUNKS_IN_FILES:', len(chunk_ids))

# Connect to local Qdrant (embedded storage path default)
client = get_client()

# Check if collection exists
collections = [c.name for c in client.get_collections().collections]
if COLLECTION_NAME not in collections:
    print('NO_COLLECTION')
    sys.exit(3)

# Convert to point ids
point_ids = [chunk_point_id(cid) for cid in chunk_ids]

# Retrieve in batches and record which exist
batch = 256
existing = set()
for i in range(0, len(point_ids), batch):
    ids_batch = point_ids[i:i+batch]
    try:
        retrieved = client.retrieve(collection_name=COLLECTION_NAME, ids=ids_batch)
    except Exception as e:
        print('RETRIEVE_ERROR', e)
        sys.exit(4)
    for item in retrieved:
        # Qdrant returns dicts with 'id' key or PointStruct; handle both
        if not item:
            continue
        if hasattr(item, 'id'):
            existing.add(item.id)
        elif isinstance(item, dict) and 'id' in item:
            existing.add(item['id'])
        else:
            # sometimes retrieve returns payloads only
            try:
                existing.add(item[0])
            except Exception:
                pass

print('POINTS_IN_COLLECTION_RETRIEVED:', len(existing))

missing = []
for cid, pid in zip(chunk_ids, point_ids):
    if pid not in existing:
        missing.append(cid)

print('MISSING_CHUNKS:', len(missing))
if missing:
    print('SAMPLE_MISSING_5:', missing[:5])
else:
    print('All chunk IDs are present in the vectorstore.')
