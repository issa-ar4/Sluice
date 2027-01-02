"""The OpenAI-compatible HTTP API in front of a streaming engine."""

from sluice.server.app import create_app

__all__ = ["create_app"]
