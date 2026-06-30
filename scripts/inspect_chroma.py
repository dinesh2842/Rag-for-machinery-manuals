import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(override=True)

import chromadb
from app.core.config import get_settings

def main():
    settings = get_settings()
    print(f"DB Dir: {settings.chroma_db_dir}")
    print(f"Collection: {settings.collection_name}")

    client = chromadb.PersistentClient(
        path=settings.chroma_db_dir,
        settings=chromadb.config.Settings(anonymized_telemetry=False)
    )
    collections = client.list_collections()
    print(f"Collections: {[c.name for c in collections]}")

    for c in collections:
        col = client.get_collection(c.name)
        count = col.count()
        print(f"\nCollection '{c.name}' has {count} documents.")
        if count > 0:
            results = col.get(limit=5, include=["documents", "metadatas"])
            print("Keys returned by get():", list(results.keys()))
            docs = results.get("documents", [])
            metas = results.get("metadatas", [])
            print(f"Number of documents returned by get(limit=5): {len(docs)}")
            
            # Print average character count
            all_data = col.get(include=["metadatas"])
            all_metas = all_data.get("metadatas", [])
            char_counts = [m.get("char_count", 0) for m in all_metas if m]
            if char_counts:
                avg_len = sum(char_counts) / len(char_counts)
                print(f"Average document character count: {avg_len:.2f}")
                print(f"Min character count: {min(char_counts)}")
                print(f"Max character count: {max(char_counts)}")
            
            print("\nFirst 5 documents in collection:")
            for i, (doc, meta) in enumerate(zip(docs, metas)):
                print(f"\n--- Doc {i+1} (Page {meta.get('page_number')}):")
                print(repr(doc[:200]))

if __name__ == "__main__":
    main()
