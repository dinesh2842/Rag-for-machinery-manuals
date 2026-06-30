import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from app.core.config import get_settings
from app.services.gemini_client import get_genai_client, generate_text, GeminiEmbeddings

settings = get_settings()
print(f"LLM_MODEL: {settings.llm_model}")
print(f"EMBEDDING_MODEL: {settings.embedding_model}")

try:
    print("Testing generate_text...")
    res = generate_text(
        "Hi, tell me a 1-word greeting.",
        model=settings.llm_model,
        temperature=0.1
    )
    print(f"Result: {res}")
except Exception as e:
    import traceback
    print("Generate text failed:")
    traceback.print_exc()

try:
    print("Testing embedding...")
    emb = GeminiEmbeddings(model=settings.embedding_model)
    res = emb.embed_query("Hello world")
    print(f"Embed result length: {len(res)}")
except Exception as e:
    import traceback
    print("Embedding failed:")
    traceback.print_exc()
