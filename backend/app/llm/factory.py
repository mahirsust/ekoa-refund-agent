from app.core.config import Settings
from app.llm.base import ChatModel, Embedder
from app.llm.fake import FakeChat, FakeEmbedder, FakeReranker
from app.llm.ollama import OllamaChat, OllamaEmbedder
from app.rag.reranker import FastembedReranker, Reranker


def get_embedder(settings: Settings) -> Embedder:
    if settings.llm_provider == "fake":
        return FakeEmbedder(settings.embed_dim)
    return OllamaEmbedder(settings.ollama_host, settings.embed_model, settings.embed_dim)


def get_chat(settings: Settings) -> ChatModel:
    if settings.llm_provider == "fake":
        return FakeChat([])
    return OllamaChat(settings.ollama_host, settings.chat_model)


def get_judge(settings: Settings) -> ChatModel:
    """The eval judge: configured apart from the chat model, so no model grades itself."""
    if settings.llm_provider == "fake":
        return FakeChat([])
    return OllamaChat(settings.ollama_host, settings.judge_model)


def get_reranker(settings: Settings) -> Reranker:
    if settings.llm_provider == "fake":
        return FakeReranker()
    return FastembedReranker(settings.reranker_model)
