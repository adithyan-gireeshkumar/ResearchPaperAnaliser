"""Application entrypoint for local Uvicorn and serverless ASGI hosts (e.g., Vercel)."""

import uvicorn

from app.main import app

__all__ = ["app", "main"]


def main() -> None:
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
