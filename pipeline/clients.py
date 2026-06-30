"""HTTP clients for OpenRouter (LLM) and fal.ai (image generation)."""

import json
import time
import urllib.request
import urllib.error
from typing import Optional

from . import config


class OpenRouterClient:
    """Unified client for all LLM calls via OpenRouter."""

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: str = config.OPENROUTER_API_KEY):
        self.api_key = api_key

    def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.9,
        max_tokens: int = 2048,
    ) -> str:
        """Send a chat completion request. Returns the assistant message content."""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.BASE_URL}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/ai-art-floyd",
            },
            method="POST",
        )
        resp = urllib.request.urlopen(req, timeout=120)
        result = json.loads(resp.read().decode())
        return result["choices"][0]["message"]["content"]

    def embed(self, texts: list[str], model: str = config.EMBEDDING_MODEL) -> list[list[float]]:
        """Get embeddings for a list of texts."""
        payload = {"model": model, "input": texts}
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.BASE_URL}/embeddings",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        resp = urllib.request.urlopen(req, timeout=60)
        result = json.loads(resp.read().decode())
        return [item["embedding"] for item in result["data"]]


class FalClient:
    """Client for fal.ai image generation (Flux)."""

    SUBMIT_URL = "https://queue.fal.run/{model}"

    def __init__(self, api_key: str = config.FAL_API_KEY):
        self.api_key = api_key

    def _request(self, url: str, method: str = "GET", payload: Optional[dict] = None) -> dict:
        data = json.dumps(payload).encode() if payload else None
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Key {self.api_key}",
                "Content-Type": "application/json",
            },
            method=method,
        )
        resp = urllib.request.urlopen(req, timeout=120)
        return json.loads(resp.read().decode())

    def generate_image(
        self,
        prompt: str,
        model: str = config.IMAGE_MODEL,
        width: int = config.IMAGE_WIDTH,
        height: int = config.IMAGE_HEIGHT,
        num_images: int = 1,
    ) -> list[str]:
        """Submit image generation job, poll until done, return list of image URLs."""
        url = self.SUBMIT_URL.format(model=model)
        payload = {
            "prompt": prompt,
            "image_size": {"width": width, "height": height},
            "num_images": num_images,
            "safety_tolerance": "6",
        }

        result = self._request(url, method="POST", payload=payload)

        # If result contains images directly (synchronous response)
        if "images" in result:
            return [img["url"] for img in result["images"]]

        # Use the URLs returned by the queue API
        status_url = result.get("status_url")
        response_url = result.get("response_url")

        if not status_url or not response_url:
            raise RuntimeError(f"Unexpected queue response: {list(result.keys())}")

        for _ in range(120):  # max 10 min wait
            time.sleep(5)
            status = self._request(status_url)
            if status.get("status") == "COMPLETED":
                final = self._request(response_url)
                return [img["url"] for img in final["images"]]
            elif status.get("status") in ("FAILED", "CANCELLED"):
                raise RuntimeError(f"Image generation failed: {status}")

        raise TimeoutError("Image generation timed out after 10 minutes")

    def download_image(self, url: str, save_path: str) -> str:
        """Download an image from URL to local path."""
        urllib.request.urlretrieve(url, save_path)
        return save_path
