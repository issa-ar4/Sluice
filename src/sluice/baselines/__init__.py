"""Simple serving strategies that the real engine is measured against."""

from sluice.baselines.naive import NaiveServer, Request, RequestStats

__all__ = ["NaiveServer", "Request", "RequestStats"]
