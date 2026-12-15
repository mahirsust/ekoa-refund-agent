from app.core.config import Settings
from app.llm.base import ChatModel, Embedder
from app.llm.fake import FakeChat, FakeEmbedder
from app.llm.ollama import OllamaChat, OllamaEmbedder


def get_embedder(settings: Settings) -> Embedder:
    if settings.llm_provider == "fake":
        return FakeEmbedder(settings.embed_dim)
    return OllamaEmbedder(settings.ollama_host, settings.embed_model, settings.embed_dim)


def get_chat(settings: Settings) -> ChatModel:
    if settings.llm_provider == "fake":
        return FakeChat([])
    return OllamaChat(settings.ollama_host, settings.chat_model)
