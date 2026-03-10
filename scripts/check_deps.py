"""Check all required dependencies are installed."""
import importlib.metadata

packages = {
    "numpy": "numpy",
    "psutil": "psutil",
    "huggingface_hub": "huggingface_hub",
    "openai": "openai",
    "anthropic": "anthropic",
    "sentence_transformers": "sentence-transformers",
    "torch": "torch",
    "lancedb": "lancedb",
    "flashrank": "FlashRank",
    "langchain_text_splitters": "langchain-text-splitters",
    "tiktoken": "tiktoken",
    "docling": "docling",
    "pdfplumber": "pdfplumber",
    "docx": "python-docx",
    "gradio": "gradio",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "websockets": "websockets",
    "sqlite_vec": "sqlite-vec",
    "rapidocr": "rapidocr",
}

missing = []
for mod, pkg in packages.items():
    try:
        __import__(mod)
        try:
            ver = importlib.metadata.version(pkg)
        except Exception:
            ver = "?"
        print(f"  OK    {pkg:30s} {ver}")
    except ImportError:
        print(f"  MISS  {pkg}")
        missing.append(pkg)

# Optional extras
print("\n-- Optional --")
for mod, pkg in {"flash_attn": "flash-attn", "marker": "marker-pdf"}.items():
    try:
        __import__(mod)
        try:
            ver = importlib.metadata.version(pkg)
        except Exception:
            ver = "?"
        print(f"  OK    {pkg:30s} {ver}")
    except ImportError:
        print(f"  MISS  {pkg:30s} (optional)")

print()
if missing:
    print(f"MISSING {len(missing)}: {', '.join(missing)}")
    print(f"Install: pip install {' '.join(missing)}")
else:
    print("All required dependencies installed!")
