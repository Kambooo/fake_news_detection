"""Disk cache for retrieval results.

One JSON file per request, named by a hash of the service and its parameters
(never the API key). Repeated checks are faster and send fewer requests, and a
demo can run offline from the cache: when a service cannot be reached, an
entry older than max_age is still used, and the result says so.
"""

import hashlib
import json
import os
import threading
import time
from pathlib import Path


class DiskCache:
    def __init__(self, directory, max_age_days):
        self.directory = Path(directory)
        self.max_age_s = max_age_days * 86_400

    def _path(self, key):
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.directory / digest[:2] / f"{digest}.json"

    def get(self, key, allow_stale=False):
        """The cached value, or None if missing, unreadable or (unless
        allow_stale) older than max_age."""
        try:
            entry = json.loads(self._path(key).read_text(encoding="utf-8"))
            saved, value = entry["saved"], entry["value"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not allow_stale and self.max_age_s > 0 and time.time() - saved > self.max_age_s:
            return None
        return value

    def set(self, key, value):
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # A private temporary name, so parallel requests never share one.
            temporary = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
            temporary.write_text(
                json.dumps({"key": key, "saved": time.time(), "value": value}),
                encoding="utf-8",
            )
            temporary.replace(path)
        except OSError:
            pass  # a cache that cannot be written only makes the next check slower


class NoCache:
    """Stands in for DiskCache where nothing should be stored."""

    def get(self, key, allow_stale=False):
        return None

    def set(self, key, value):
        pass
