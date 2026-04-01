"""Unit tests for public response shape of summary endpoints."""
from __future__ import annotations

from fastapi.routing import APIRoute

from app.api.routers.summary import router


def _route(path: str) -> APIRoute:
    for r in router.routes:
        if isinstance(r, APIRoute) and r.path == path:
            return r
    raise AssertionError(f"Route not found: {path}")


def test_single_summary_route_excludes_internal_narrative_cited() -> None:
    """Public `/summary` response should expose one narrative field only."""
    route = _route("/summary")
    assert route.response_model_exclude == {"summary": {"narrative_cited"}}


def test_batch_summary_route_excludes_internal_narrative_cited() -> None:
    """Public `/summary/batch` items should hide internal cited narrative field."""
    route = _route("/summary/batch")
    assert route.response_model_exclude == {"__all__": {"summary": {"narrative_cited"}}}
