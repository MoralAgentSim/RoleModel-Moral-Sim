from typing import Dict, List
from openai import OpenAI
import json

from scr.api.llm_api.config import ProviderConfig
from .base import BaseProvider
from .completion_result import CompletionResult


class AlibabaProvider(BaseProvider):
    """Provider for Alibaba Cloud's Qwen-Plus model."""

    def __init__(self, config: ProviderConfig) -> None:
        """
        Initialize the Alibaba provider.

        Args:
            config (ProviderConfig): Configuration containing API key and base URL
        """
        super().__init__(config)
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url
        )
    
    def get_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        stream: bool = False,
        **kwargs: any
    ) -> CompletionResult:
        """
        Get a completion from Alibaba Cloud's Qwen model.
        
        Args:
            messages (List[Dict[str, str]]): List of message dictionaries
            model (str): Model to use for completion (e.g., "qwen-plus")
            stream (bool, optional): Whether to stream the response. Defaults to False.
            **kwargs: Additional arguments to pass to the API
            
        Returns:
            CompletionResult: The completion response containing content and optional reasoning
        """
        try:
            if stream:
                return self._handle_streaming_completion(messages, model, **kwargs)
            return self._handle_regular_completion(messages, model, **kwargs)
        except Exception as e:
            raise Exception(f"Error getting completion from Alibaba Cloud: {str(e)}")

    def _handle_streaming_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        **kwargs: any
    ) -> CompletionResult:
        """
        Handle streaming completion using OpenAI client.
        """
        response = self.client.chat.completions.create(
            messages=messages,
            model=model,
            stream=True,
            **kwargs  # <-- 支持 response_format 等参数
        )

        content = ""
        reasoning = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta.content:
                    content += delta.content
                    print(delta.content, end="", flush=True)
                if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                    reasoning += delta.reasoning_content
                    print(delta.reasoning_content, end="", flush=True)
        print("")
        return CompletionResult(content=content, reasoning=reasoning)

    def _handle_regular_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        **kwargs: any
    ) -> CompletionResult:
        """
        Handle regular (non-streaming) completion using OpenAI client.
        
        Args:
            messages (List[Dict[str, str]]): List of message dictionaries
            model (str): Model to use
            **kwargs: Additional arguments (including response_format, temperature, etc.)
            
        Returns:
            CompletionResult: The completion response
        """
        # ✅ 正确方式：使用 OpenAI 客户端，支持 response_format
        response = self.client.chat.completions.create(
            messages=messages,
            model=model,
            stream=False,
            **kwargs  # <-- 这里会接收 response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        reasoning = ""  # Qwen 目前不支持 reasoning 输出

        return CompletionResult(content=content, reasoning=reasoning)