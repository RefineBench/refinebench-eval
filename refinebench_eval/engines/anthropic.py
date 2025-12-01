"""
Anthropic engine implementation.
"""

import os
import time
from typing import Dict, Any, List, Union, Optional
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .base import BaseEngine

try:
    import anthropic
except ImportError:
    raise ImportError("If you'd like to use Anthropic models, please install the anthropic package by running `pip install anthropic`")


class ChatAnthropic(BaseEngine):
    """Anthropic engine implementation"""
    
    def __init__(self, model_path: str, model_name: str, use_cache: bool = False, config: Optional[Any] = None):
        super().__init__(model_path, model_name, use_cache, config)
        
        # Get API key
        api_key = None
        if config and hasattr(config, 'anthropic_api_key'):
            api_key = config.anthropic_api_key
        else:
            api_key = os.getenv("ANTHROPIC_API_KEY")
        
        if not api_key:
            raise ValueError("Anthropic API key is required. Set ANTHROPIC_API_KEY environment variable or provide it in config.")
        
        self.client = anthropic.Anthropic(api_key=api_key)
    
    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, messages: Union[str, List[Dict[str, str]]], **kwargs) -> Dict[str, Any]:
        """
        Generate response using Anthropic API.
        
        Args:
            messages: Input messages (string or list of message dicts)
            **kwargs: Generation parameters
            
        Returns:
            Response dictionary
        """
        start_time = time.time()
        
        # Check cache first
        if self.use_cache:
            cache_key = str(messages) + str(kwargs)
            cached_response = self._check_cache(cache_key)
            if cached_response:
                return cached_response
        
        # Prepare messages for Anthropic format
        if isinstance(messages, str):
            user_message = messages
        else:
            # Convert message list to Anthropic format
            user_message = ""
            for msg in messages:
                if msg["role"] == "user":
                    user_message += msg["content"] + "\n"
                elif msg["role"] == "assistant":
                    user_message += f"Assistant: {msg['content']}\n"
                elif msg["role"] == "system":
                    user_message = f"System: {msg['content']}\n" + user_message
        
        # Prepare generation parameters
        generation_params = {
            "model": self.model_path,
            "max_tokens": kwargs.get("max_tokens", 10000),
            "temperature": kwargs.get("temperature", 0.9),
            "top_p": kwargs.get("top_p", 1.0),
        }
        
        # Add reasoning effort for reasoning models
        if "reasoning_effort" in kwargs:
            generation_params["reasoning_effort"] = kwargs["reasoning_effort"]
        
        try:
            response = self.client.messages.create(
                messages=[{"role": "user", "content": user_message}],
                **generation_params
            )
            
            # Extract response data
            result = {
                "output": response.content[0].text if response.content else "",
                "reasoning_output": "",
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "reasoning_tokens": 0,
                "latency_ms": int((time.time() - start_time) * 1000),
                "cost": self._calculate_cost(response.usage.input_tokens + response.usage.output_tokens),
            }
            
            # Save to cache
            if self.use_cache:
                self._save_cache(cache_key, result)
            
            return result
            
        except Exception as e:
            return {
                "output": f"ERROR: {str(e)}",
                "reasoning_output": "",
                "total_tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "latency_ms": int((time.time() - start_time) * 1000),
                "cost": 0,
            }
    
    def _calculate_cost(self, total_tokens: int) -> float:
        """Calculate cost based on token usage"""
        # Rough cost estimation for Anthropic models
        if "claude-3-opus" in self.model_path:
            return total_tokens * 0.000075  # $0.075 per 1K tokens
        elif "claude-3-sonnet" in self.model_path:
            return total_tokens * 0.000003  # $0.003 per 1K tokens
        elif "claude-3-haiku" in self.model_path:
            return total_tokens * 0.00000025  # $0.00025 per 1K tokens
        else:
            return total_tokens * 0.00001  # Default estimation
