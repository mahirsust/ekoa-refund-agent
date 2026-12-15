from fastapi import APIRouter, FastAPI

from app.api import auth


def create_app() -> FastAPI:
    app = FastAPI(title="EKOA")
    api = APIRouter(prefix="/api")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    api.include_router(auth.router)
    app.include_router(api)
    return app
