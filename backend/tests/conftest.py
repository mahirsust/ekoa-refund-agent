import os

# Set before any app module reads Settings: tests never call real Ollama.
os.environ["JWT_SECRET"] = "test-secret"
os.environ["LLM_PROVIDER"] = "fake"
