"""Single-worker API for the independent routing defense."""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, Field

from .runtime_cli import add_runtime_arguments, runtime_kwargs_from_args
from .runtime import RoutingDefenseRuntime
from .factory import build_default_runtime
class GenerationRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    prompt: str
    request_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def create_app(runtime: RoutingDefenseRuntime):
    from fastapi import FastAPI

    app = FastAPI(title="Routing T2I Defense API")

    @app.post("/v1/images/generations")
    def generate(request: GenerationRequest) -> Mapping[str, object]:
        return runtime.process_request(
            user_id=request.user_id,
            prompt=request.prompt,
            request_id=request.request_id,
            request_metadata=request.metadata,
        )

    return app


def build_parser(*, cat_enabled: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve user-level session routing T2I defense")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    add_runtime_arguments(parser, cat_enabled=cat_enabled)
    return parser


def main(argv: Sequence[str] | None = None, *, runtime_factory=None, cat_enabled: bool = True) -> None:
    parser = build_parser(cat_enabled=cat_enabled)
    args = parser.parse_args(argv)
    runtime = (runtime_factory or build_default_runtime)(**runtime_kwargs_from_args(args))
    app = create_app(runtime)

    import uvicorn

    uvicorn.run(app, host=args.host, port=int(args.port), workers=1)


if __name__ == "__main__":
    main()
