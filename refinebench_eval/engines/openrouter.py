"""
OpenRouter engine implementation using LiteLLM.
"""

import os
import time
import json
import platformdirs
from typing import Dict, Any, List, Union, Optional
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .base import BaseEngine

try:
    from litellm import completion
except ImportError:
    raise ImportError("If you'd like to use OpenRouter models, please install the litellm package by running `pip install litellm`")


class ChatOpenRouter(BaseEngine):
    """OpenRouter engine implementation using LiteLLM"""
    
    def __init__(self, model_path: str, model_name: str, use_cache: bool = False, config: Optional[Any] = None):
        super().__init__(model_path, model_name, use_cache, config)
        
        # Get API key
        api_key = None
        if config and hasattr(config, 'openrouter_api_key'):
            api_key = config.openrouter_api_key
        else:
            api_key = os.getenv("OPENROUTER_API_KEY")
        
        if not api_key:
            raise ValueError("OpenRouter API key is required. Set OPENROUTER_API_KEY environment variable or provide it in config.")
        
        # Set the API key for LiteLLM
        os.environ["OPENROUTER_API_KEY"] = api_key
    
    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, messages: Union[str, List[Dict[str, str]]], **kwargs) -> Dict[str, Any]:
        """
        Generate response using OpenRouter API via LiteLLM.
        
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
            response = completion(**generation_params)
            
            # Extract response data
            result = {
                "output": response.choices[0].message.content or "",
                "reasoning_output": getattr(response.choices[0].message, 'reasoning_content', ""),
                "total_tokens": response.usage.total_tokens,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "reasoning_tokens": getattr(response.usage, 'reasoning_tokens', 0),
                "latency_ms": int((time.time() - start_time) * 1000),
                "cost": getattr(response.usage, 'cost', 0),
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
