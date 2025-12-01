"""
DeepSeek engine implementation.
"""

import os
import time
from typing import Dict, Any, List, Union, Optional
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .base import BaseEngine

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("If you'd like to use DeepSeek models, please install the openai package by running `pip install openai`")


class ChatDeepSeek(BaseEngine):
    """DeepSeek engine implementation"""
    
    def __init__(self, model_path: str, model_name: str, use_cache: bool = False, config: Optional[Any] = None):
        super().__init__(model_path, model_name, use_cache, config)
        
        # Get API key
        api_key = None
        if config and hasattr(config, 'deepseek_api_key'):
            api_key = config.deepseek_api_key
        else:
            api_key = os.getenv("DEEPSEEK_API_KEY")
        
        if not api_key:
            raise ValueError("DeepSeek API key is required. Set DEEPSEEK_API_KEY environment variable or provide it in config.")
        
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
    
    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, messages: Union[str, List[Dict[str, str]]], **kwargs) -> Dict[str, Any]:
        """
        Generate response using DeepSeek API.
        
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
        
        # Prepare messages
        if isinstance(messages, str):
            message_list = [{"role": "user", "content": messages}]
        else:
            message_list = messages
        
        # Prepare generation parameters
        generation_params = {
            "model": self.model_path,
            "messages": message_list,
            "temperature": kwargs.get("temperature", 0.9),
            "top_p": kwargs.get("top_p", 1.0),
            "max_tokens": kwargs.get("max_tokens", 10000),
        }
        
        # Add reasoning effort for reasoning models
        if "reasoning_effort" in kwargs:
            generation_params["reasoning_effort"] = kwargs["reasoning_effort"]
        
        # Add extra body parameters
        if "extra_body" in kwargs:
            generation_params.update(kwargs["extra_body"])
        
        try:
            response = self.client.chat.completions.create(**generation_params)
            
            # Extract response data
            result = {
                "output": response.choices[0].message.content or "",
                "reasoning_output": getattr(response.choices[0].message, 'reasoning_content', ""),
                "total_tokens": response.usage.total_tokens,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "reasoning_tokens": getattr(response.usage, 'reasoning_tokens', 0),
                "latency_ms": int((time.time() - start_time) * 1000),
                "cost": self._calculate_cost(response.usage.total_tokens),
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
        # Rough cost estimation for DeepSeek models
        if "deepseek-reasoner" in self.model_path:
            return total_tokens * 0.00001  # $0.01 per 1K tokens
        else:
            return total_tokens * 0.000001  # $0.001 per 1K tokens
