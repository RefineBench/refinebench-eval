"""
Google engine implementation.
"""

import os
import time
import base64
from typing import Dict, Any, List, Union, Optional
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .base import BaseEngine

try:
    import google.generativeai as genai
except ImportError:
    raise ImportError("If you'd like to use Google models, please install the google-generativeai package by running `pip install google-generativeai`")


class ChatGoogle(BaseEngine):
    """Google engine implementation"""
    
    def __init__(self, model_path: str, model_name: str, use_cache: bool = False, config: Optional[Any] = None):
        super().__init__(model_path, model_name, use_cache, config)
        
        # Get API key
        api_key = None
        if config and hasattr(config, 'google_api_key'):
            api_key = config.google_api_key
        else:
            api_key = os.getenv("GOOGLE_API_KEY")
        
        if not api_key:
            raise ValueError("Google API key is required. Set GOOGLE_API_KEY environment variable or provide it in config.")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(self.model_path)
    
    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, messages: Union[str, List[Dict[str, str]]], **kwargs) -> Dict[str, Any]:
        """
        Generate response using Google API.
        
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
        
        # Prepare messages for Google format
        if isinstance(messages, str):
            prompt = messages
        else:
            # Convert message list to Google format
            prompt = ""
            for msg in messages:
                if msg["role"] == "user":
                    prompt += f"User: {msg['content']}\n"
                elif msg["role"] == "assistant":
                    prompt += f"Assistant: {msg['content']}\n"
                elif msg["role"] == "system":
                    prompt = f"System: {msg['content']}\n" + prompt
        
        # Prepare generation parameters
        generation_config = genai.types.GenerationConfig(
            temperature=kwargs.get("temperature", 0.9),
            top_p=kwargs.get("top_p", 1.0),
            max_output_tokens=kwargs.get("max_tokens", 10000),
        )
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            # Extract response data
            result = {
                "output": response.text or "",
                "reasoning_output": "",
                "total_tokens": getattr(response, 'usage_metadata', {}).get('total_token_count', 0),
                "prompt_tokens": getattr(response, 'usage_metadata', {}).get('prompt_token_count', 0),
                "completion_tokens": getattr(response, 'usage_metadata', {}).get('candidates_token_count', 0),
                "reasoning_tokens": 0,
                "latency_ms": int((time.time() - start_time) * 1000),
                "cost": self._calculate_cost(getattr(response, 'usage_metadata', {}).get('total_token_count', 0)),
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
        # Rough cost estimation for Google models
        if "gemini-pro" in self.model_path:
            return total_tokens * 0.000001  # $0.001 per 1K tokens
        elif "gemini-ultra" in self.model_path:
            return total_tokens * 0.00001  # $0.01 per 1K tokens
        else:
            return total_tokens * 0.000001  # Default estimation
