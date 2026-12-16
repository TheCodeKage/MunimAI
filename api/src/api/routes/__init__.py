"""FastAPI route registration for MunimAI."""

from api.routes.assistant import router as assistant_router
from api.routes.health import router as health_router
from api.routes.transactions import router as transactions_router
from api.routes.users import router as users_router

__all__ = [
    "assistant_router",
    "health_router",
    "transactions_router",
    "users_router",
]
