"""Built-in backend adapters."""

from backends.adapters.cli import CodexLocalBackend, GeminiCLIBackend
from backends.adapters.generic_cli import GenericCLIBackend
from backends.adapters.ollama import OllamaHTTPBackend
from backends.adapters.openai_http import OpenAIHTTPBackend

__all__ = [
    "CodexLocalBackend",
    "GeminiCLIBackend",
    "GenericCLIBackend",
    "OllamaHTTPBackend",
    "OpenAIHTTPBackend",
]
