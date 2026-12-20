import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen


class Provider(Protocol):
    def generate(self, prompt: str) -> str: ...


class OllamaProvider:
    def __init__(
        self, model: str, base_url: str = "http://localhost:11434", timeout: int = 120
    ) -> None:
        if timeout < 1:
            raise ValueError("timeout must be at least 1 second")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Ollama request failed at {self.base_url}: {exc}"
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("response"), str):
            raise RuntimeError("Ollama returned a response without a text field")
        return payload["response"]


class CachedProvider:
    def __init__(
        self, provider: Provider, database: Path, namespace: str = ""
    ) -> None:
        self.provider = provider
        self.namespace = namespace
        database.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            database, timeout=30, check_same_thread=False
        )
        self.lock = threading.Lock()
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS generations "
            "(cache_key TEXT PRIMARY KEY, output TEXT NOT NULL, created_at REAL NOT NULL)"
        )
        self.connection.commit()

    def generate(self, prompt: str) -> str:
        digest = hashlib.sha256(
            (self.namespace + "\0" + prompt).encode("utf-8")
        ).hexdigest()
        with self.lock:
            row = self.connection.execute(
                "SELECT output FROM generations WHERE cache_key = ?", (digest,)
            ).fetchone()
        if row is not None:
            return str(row[0])
        output = self.provider.generate(prompt)
        with self.lock:
            self.connection.execute(
                "INSERT OR REPLACE INTO generations VALUES (?, ?, ?)",
                (digest, output, time.time()),
            )
            self.connection.commit()
        return output

    def close(self) -> None:
        with self.lock:
            self.connection.close()

