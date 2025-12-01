"""
VLLM engine implementation.
"""

import os
import time
from typing import Dict, Any, List, Union, Optional
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .base import BaseEngine

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("If you'd like to use VLLM models, please install the openai package by running `pip install openai`")


class ChatVLLM(BaseEngine):
    """VLLM engine implementation"""
    
    def __init__(self, model_path: str, model_name: str, use_cache: bool = False, config: Optional[Any] = None):
        super().__init__(model_path, model_name, use_cache, config)
        
        # VLLM typically runs on localhost with OpenAI-compatible API
        try:
            self.client = OpenAI(
                base_url="http://localhost:8888/v1",
                api_key="dummy-token",
            )
        except Exception as e:
            raise ValueError(f"Failed to connect to VLLM server. Please ensure the server is running and try again. Please ensure that the model is running at localhost:8888. Error: {str(e)}")

        # Verify the model is available
        try:
            models = self.client.models.list()
            if not models.data or models.data[0].id != self.model_path.replace("vllm-", ""):
                raise ValueError(f"The VLLM server is running, but the model {self.model_path.replace('vllm-', '')} is not available. Please check the model name and try again.")
        except Exception as e:
            raise ValueError(f"Failed to verify VLLM model availability: {str(e)}")
    
    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, messages: Union[str, List[Dict[str, str]]], **kwargs) -> Dict[str, Any]:
        """
        Generate response using VLLM API.
        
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
            "model": self.model_path.replace("vllm-", ""),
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
                "cost": 0,  # VLLM is typically free for local use
            }
            
            # Handle special reasoning models (like Qwen)
            if self.model_name == 'qwq_32b':
                output = response.choices[0].message.content
                if '</think>' in output and output.count('</think>') == 1:
                    reasoning_content, answer_content = output.split('</think>')
                    result['output'] = answer_content
                    result['reasoning_output'] = reasoning_content
            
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
