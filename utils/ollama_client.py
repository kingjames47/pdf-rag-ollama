"""
ollama_client.py
----------------
Thin wrapper around the Ollama HTTP API for:
  - Listing available models
  - Generating chat completions (non-streaming and streaming)
"""

import json
import requests
from typing import List, Generator
from utils.config import APP_CONFIG


def get_available_models() -> List[str]:
    """
    Query the Ollama /api/tags endpoint and return a list of installed model names.
    Returns an empty list if Ollama is not running or unreachable.
    """
    try:
        resp = requests.get(
            f"{APP_CONFIG['ollama_base_url']}/api/tags",
            timeout=5,
        )
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            return [m["name"] for m in models] if models else []
    except (requests.ConnectionError, requests.Timeout):
        pass
    return []


class OllamaClient:
    """
    Client for generating responses via Ollama's chat endpoint.
    Supports both blocking and token-streaming modes.

    Usage:
        client = OllamaClient(model="llama3.2")

        # Blocking
        answer = client.generate(system_prompt="...", user_prompt="...")

        # Streaming (use in a for loop or with st.write_stream)
        for token in client.stream_generate(system_prompt="...", user_prompt="..."):
            print(token, end="", flush=True)
    """

    def __init__(self, model: str, base_url: str = None):
        self.model = model
        self.base_url = base_url or APP_CONFIG["ollama_base_url"]

    def _build_messages(self, user_prompt: str, system_prompt: str = "") -> List[dict]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        """
        Send a blocking chat request to Ollama and return the full reply string.

        Args:
            user_prompt:   The user's message / RAG prompt.
            system_prompt: Optional system instruction.
            temperature:   Sampling temperature (0 = deterministic).
            max_tokens:    Maximum tokens to generate.

        Returns:
            The model's reply as a plain string.
        """
        payload = {
            "model": self.model,
            "messages": self._build_messages(user_prompt, system_prompt),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content", "").strip()

        except requests.ConnectionError:
            return "❌ Cannot connect to Ollama. Make sure `ollama serve` is running."
        except requests.Timeout:
            return "❌ Request timed out. The model may be too large or busy."
        except requests.HTTPError as e:
            return f"❌ Ollama returned an error: {e}"
        except Exception as e:
            return f"❌ Unexpected error: {e}"

    def stream_generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> Generator[str, None, None]:
        """
        Generator that yields text tokens as they stream from Ollama.
        Compatible with Streamlit's st.write_stream() or manual iteration.

        On connection/HTTP errors, yields a single error string token.

        Args:
            user_prompt:   The user's message / RAG prompt.
            system_prompt: Optional system instruction.
            temperature:   Sampling temperature.
            max_tokens:    Maximum tokens to generate.

        Yields:
            str: Individual text tokens from the model.
        """
        payload = {
            "model": self.model,
            "messages": self._build_messages(user_prompt, system_prompt),
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            with requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break

        except requests.ConnectionError:
            yield "❌ Cannot connect to Ollama. Make sure `ollama serve` is running."
        except requests.Timeout:
            yield "❌ Request timed out. The model may be too large or busy."
        except requests.HTTPError as e:
            yield f"❌ Ollama returned an error: {e}"
        except Exception as e:
            yield f"❌ Unexpected error: {e}"
