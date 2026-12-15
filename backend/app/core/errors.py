from typing import Literal

Service = Literal["ollama", "qdrant"]


class UpstreamUnavailable(Exception):
    """A backing service (Ollama or Qdrant) could not be reached."""

    def __init__(self, service: Service) -> None:
        super().__init__(f"{service} is unavailable")
        self.service: Service = service
