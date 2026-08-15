"""
Package src.generation: Mô-đun tương tác với LLM API và quản trị Prompts cho Agentic RAG.
"""

from src.generation.llm import GroqLLMClient
from src.generation import prompt

__all__ = ["GroqLLMClient", "prompt"]
