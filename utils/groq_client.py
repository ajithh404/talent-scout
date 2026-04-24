import json
import logging
import os
import random
import re
import time
from typing import Any

from dotenv import load_dotenv
from groq import Groq, GroqError, RateLimitError

load_dotenv()

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TERMINAL_STATUS_CODES = {401, 403, 404}


def get_api_key() -> str | None:
    """Return the configured Groq API key, if present."""
    return os.getenv("GROQ_API_KEY")


def has_api_key() -> bool:
    return bool(get_api_key())


class GroqClient:
    """Small Groq chat-completions wrapper with bounded exponential backoff."""

    def __init__(self, model: str = DEFAULT_MODEL, max_attempts: int = 3) -> None:
        self.model = model
        self.max_attempts = max_attempts
        self._client: Groq | None = None
        self.available = True
        self.last_error = ""

    @property
    def client(self) -> Groq | None:
        if not self.available:
            return None
        if self._client is not None:
            return self._client
        api_key = get_api_key()
        if not api_key:
            self.available = False
            self.last_error = "GROQ_API_KEY is not configured."
            LOGGER.error(self.last_error)
            return None
        try:
            self._client = Groq(api_key=api_key)
            return self._client
        except Exception as exc:
            self.available = False
            self.last_error = f"Failed to initialize Groq client: {exc}"
            LOGGER.exception(self.last_error)
            return None

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 900,
        response_format: dict[str, str] | None = None,
    ) -> str:
        """Call Groq chat completions and return content, or an empty safe value."""
        client = self.client
        if client is None:
            return ""

        use_response_format = response_format is not None
        attempt = 1
        while attempt <= self.max_attempts:
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if use_response_format and response_format:
                    kwargs["response_format"] = response_format
                response = client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content
                self.last_error = ""
                return content.strip() if content else ""
            except RateLimitError as exc:
                self.last_error = f"Groq rate limit: {exc}"
                LOGGER.warning("Groq rate limit on attempt %s/%s: %s", attempt, self.max_attempts, exc)
                self._sleep_before_retry(attempt)
                attempt += 1
            except GroqError as exc:
                status_code = getattr(exc, "status_code", None)
                message = str(exc)
                self.last_error = message
                if use_response_format and self._looks_like_response_format_error(message):
                    LOGGER.warning("Groq rejected response_format. Retrying the same call without JSON mode.")
                    use_response_format = False
                    attempt += 1
                    continue
                if status_code in TERMINAL_STATUS_CODES or status_code == 400:
                    self.available = False
                    LOGGER.error("Terminal Groq API error. Disabling LLM calls for this run: %s", exc)
                    return ""
                LOGGER.exception("Groq API error on attempt %s/%s: %s", attempt, self.max_attempts, exc)
                self._sleep_before_retry(attempt)
                attempt += 1
            except Exception as exc:
                self.last_error = f"Unexpected Groq client error: {exc}"
                LOGGER.exception("Unexpected Groq client error on attempt %s/%s: %s", attempt, self.max_attempts, exc)
                self._sleep_before_retry(attempt)
                attempt += 1
        return ""

    @staticmethod
    def _looks_like_response_format_error(message: str) -> bool:
        lowered = message.lower()
        return "response_format" in lowered or "json mode" in lowered or "json_object" in lowered

    @staticmethod
    def _sleep_before_retry(attempt: int) -> None:
        delay = min(2 ** attempt, 8) + random.uniform(0, 0.4)
        time.sleep(delay)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from an LLM response, including fenced JSON content."""
    if not text:
        LOGGER.error("Cannot parse JSON from an empty LLM response.")
        return None

    candidates = [text.strip()]
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend(item.strip() for item in fenced)

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
            LOGGER.error("Parsed JSON was not an object: %s", type(parsed).__name__)
        except json.JSONDecodeError as exc:
            LOGGER.error("JSON parse failed: %s", exc)
        except Exception as exc:
            LOGGER.exception("Unexpected JSON parsing error: %s", exc)
    return None

