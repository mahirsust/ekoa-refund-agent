from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import auth, chat, documents
from app.api import eval as eval_routes
from app.api.deps import init_app_state
from app.core.config import get_settings
from app.core.errors import UpstreamUnavailable


async def _upstream_unavailable(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, UpstreamUnavailable)
    return JSONResponse(status_code=503, content={"detail": f"{exc.service} is unavailable"})


def create_app() -> FastAPI:
    app = FastAPI(title="EKOA")
    init_app_state(app, get_settings())
    app.add_exception_handler(UpstreamUnavailable, _upstream_unavailable)

    api = APIRouter(prefix="/api")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    api.include_router(auth.router)
    api.include_router(chat.router)
    api.include_router(documents.router)
    api.include_router(eval_routes.router)
    app.include_router(api)
    return app
