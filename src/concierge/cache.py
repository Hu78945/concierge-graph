"""Tool-result cache. Keys always carry the user id and the catalogue version, so one user's cached result can
never be served to another, and a price/allowance change (catalogue version bump) misses every old entry."""

import json
import time


class ToolCache:
    def __init__(self, ttl_s: float = 300, clock=time.monotonic):
        self.ttl_s, self.clock, self._d = ttl_s, clock, {}
        self.hits = self.misses = 0

    @staticmethod
    def key(user_id: str, tool: str, args: dict, catalogue_version: str) -> tuple:
        return (user_id, tool, json.dumps(args, sort_keys=True), catalogue_version)

    def get(self, key: tuple):
        hit = self._d.get(key)
        if hit and hit[1] > self.clock():
            self.hits += 1
            return hit[0]
        self.misses += 1
        return None

    def put(self, key: tuple, value) -> None:
        self._d[key] = (value, self.clock() + self.ttl_s)

    def invalidate(self, user_id: str, tools: set[str]) -> None:
        for k in [k for k in self._d if k[0] == user_id and k[1] in tools]:
            del self._d[k]
