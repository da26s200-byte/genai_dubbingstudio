source venv/bin/activate
export HF_TOKEN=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
uvicorn backend.main:app --host 0.0.0.0 --port 8000
