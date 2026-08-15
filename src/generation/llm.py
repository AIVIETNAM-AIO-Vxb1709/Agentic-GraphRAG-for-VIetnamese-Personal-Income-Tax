"""
Mô-đun llm: Quản lý gọi mô hình LLM thông qua Groq API (Llama-3.3-70b-versatile).

Hỗ trợ:
- Tự động nạp và xoay vòng danh sách GROQ_API_KEY từ file .env.
- Tùy chỉnh temperature và system prompt.
- Trả về dạng văn bản thuần (Text) hoặc JSON có cấu trúc (JSON Mode).
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

logger = logging.getLogger(__name__)


class GroqLLMClient:
    """Client giao tiếp với Groq LLM API (Llama-3.3-70b-versatile)."""

    _global_prompt_tokens: int = 0
    _global_completion_tokens: int = 0
    _global_key_idx: int = 0

    def __init__(
        self,
        api_keys: Optional[List[str]] = None,
        model_name: Optional[str] = None,
    ) -> None:
        """
        Khởi tạo GroqLLMClient.

        Args:
            api_keys: Danh sách các API Key của Groq.
            model_name: Tên mô hình Groq (mặc định 'llama-3.3-70b-versatile').
        """
        load_dotenv()
        env_keys_str = os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEYS") or ""
        if api_keys:
            self.api_keys = api_keys
        elif env_keys_str:
            self.api_keys = [k.strip() for k in env_keys_str.split(",") if k.strip()]
        else:
            self.api_keys = []

        self.model_name = model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        logger.info(f"✓ GroqLLMClient khởi tạo thành công với {len(self.api_keys)} API Keys (Mô hình: {self.model_name})")

    @classmethod
    def reset_token_usage(cls) -> None:
        """Đặt lại bộ đếm token usage về 0 trước mỗi câu hỏi."""
        cls._global_prompt_tokens = 0
        cls._global_completion_tokens = 0

    @classmethod
    def get_token_usage(cls) -> Dict[str, int]:
        """Lấy thống kê tổng số token tiêu thụ của toàn bộ chu trình xử lý câu hỏi qua tất cả các nodes."""
        return {
            "prompt_tokens": cls._global_prompt_tokens,
            "completion_tokens": cls._global_completion_tokens,
            "total_tokens": cls._global_prompt_tokens + cls._global_completion_tokens,
        }

    def get_client(self) -> Groq:
        """Lấy đối tượng Groq Client với API Key hiện tại (chia sẻ trạng thái xoay key toàn cục)."""
        if not self.api_keys:
            raise ValueError("Không tìm thấy GROQ_API_KEY hoặc GROQ_API_KEYS trong môi trường .env.")

        key = self.api_keys[GroqLLMClient._global_key_idx % len(self.api_keys)]
        return Groq(api_key=key)

    def rotate_key(self) -> None:
        """Chuyển sang API Key tiếp theo nếu key hiện tại gặp lỗi rate limit hoặc sự cố."""
        if len(self.api_keys) > 1:
            GroqLLMClient._global_key_idx = (GroqLLMClient._global_key_idx + 1) % len(self.api_keys)
            active_idx = GroqLLMClient._global_key_idx % len(self.api_keys)
            masked_key = self.api_keys[active_idx][:6] + "..." + self.api_keys[active_idx][-4:]
            logger.info(f"🔄 [Agent LLM Key Rotation] Đã tự động xoay sang Groq API Key [{active_idx + 1}/{len(self.api_keys)}] ({masked_key})")

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        """
        Sinh câu trả lời dạng văn bản từ Groq LLM.

        Args:
            prompt: Văn bản gợi ý / câu hỏi từ người dùng.
            system_prompt: Lời hướng dẫn vai trò cho LLM.
            temperature: Mặc định 0.0 cho tính tất định và chính xác cao nhất.
            max_tokens: Số token tối đa trả về.

        Returns:
            Văn bản câu trả lời sinh ra.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        for attempt in range(len(self.api_keys) or 1):
            try:
                client = self.get_client()
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                if response.usage:
                    GroqLLMClient._global_prompt_tokens += getattr(response.usage, "prompt_tokens", 0)
                    GroqLLMClient._global_completion_tokens += getattr(response.usage, "completion_tokens", 0)
                # Luân chuyển sang key tiếp theo ngay sau mỗi request thành công
                self.rotate_key()
                return response.choices[0].message.content or ""
            except Exception as e:
                logger.warning(f"Lỗi khi gọi Groq API (thử lần {attempt + 1}): {e}")
                self.rotate_key()

        raise RuntimeError("Không thể sinh phản hồi từ Groq API sau khi thử tất cả các API Key.")

    def stream_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 3072,
    ):
        """
        Sinh phản hồi văn bản dạng streaming thực sự (stream=True) từ Groq LLM API theo từng token.
        Yield từng chunk văn bản để frontend nhận và hiển thị real-time.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        for attempt in range(len(self.api_keys) or 1):
            try:
                client = self.get_client()
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
                for chunk in response:
                    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                # Luân chuyển sang key tiếp theo sau khi stream xong
                self.rotate_key()
                return
            except Exception as e:
                logger.warning(f"Lỗi khi gọi Groq API streaming (thử lần {attempt + 1}): {e}")
                self.rotate_key()

        raise RuntimeError("Không thể stream phản hồi từ Groq API sau khi thử tất cả các API Key.")

    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Sinh phản hồi cấu trúc định dạng JSON từ Groq LLM bằng JSON mode.

        Args:
            prompt: Prompt yêu cầu trả về JSON.
            system_prompt: Hướng dẫn hệ thống.
            temperature: Mặc định 0.0 cho tính tất định.

        Returns:
            Dictionary chứa dữ liệu JSON đã parse.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        for attempt in range(len(self.api_keys) or 1):
            try:
                client = self.get_client()
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                if response.usage:
                    GroqLLMClient._global_prompt_tokens += getattr(response.usage, "prompt_tokens", 0)
                    GroqLLMClient._global_completion_tokens += getattr(response.usage, "completion_tokens", 0)
                raw_resp = response.choices[0].message.content or "{}"
                # Luân chuyển sang key tiếp theo ngay sau mỗi request JSON thành công
                self.rotate_key()
                return json.loads(raw_resp.strip())
            except Exception as e:
                logger.warning(f"Lỗi khi gọi Groq JSON API (thử lần {attempt + 1}): {e}")
                self.rotate_key()

        raise RuntimeError("Không thể sinh phản hồi JSON từ Groq API sau khi thử tất cả các API Key.")
