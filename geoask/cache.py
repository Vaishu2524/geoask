"""
Answer cache in Redis (Project 2 ka mini-redis, ya real Redis: same protocol).

key   = "geoask:" + sha256(config + normalised question)
value = JSON answer
TTL   = 1 din (corpus / data badle to purane jawab apne aap expire)

Redis band ho to cache chupchaap off: app crash nahi hona chahiye (graceful degradation).
"""

from __future__ import annotations

import hashlib
import json
import os
import re

import redis


class AnswerCache:
    def __init__(self, url: str | None = None, ttl_s: int = 86400) -> None:
        self.url = url or os.getenv("REDIS_URL", "redis://localhost:6380/0")
        self.ttl_s = ttl_s
        try:
            self.r = redis.Redis.from_url(self.url, socket_timeout=0.5, socket_connect_timeout=0.5, protocol=2)
            self.r.ping()
            self.enabled = True
        except redis.RedisError:
            self.r, self.enabled = None, False

    @staticmethod
    def key(question: str, config: str) -> str:
        norm = re.sub(r"[^a-z0-9 ]", "", question.lower()).split()
        return "geoask:" + hashlib.sha256((config + "|" + " ".join(norm)).encode()).hexdigest()[:32]

    def get(self, key: str) -> dict | None:
        if not self.enabled:
            return None
        try:
            v = self.r.get(key)
            return json.loads(v) if v else None
        except redis.RedisError:
            return None

    def set(self, key: str, value: dict) -> None:
        if self.enabled:
            try:
                self.r.set(key, json.dumps(value), ex=self.ttl_s)
            except redis.RedisError:
                pass
