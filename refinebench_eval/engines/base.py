"""
Base engine interface for LLM providers.
"""

import hashlib
import diskcache as dc
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseEngine(ABC):
    """Base class for LLM engines"""
    
    def __init__(self, model_path: str, model_name: str, use_cache: bool = False, config: Optional[Any] = None):
        self.model_path = model_path
        self.model_name = model_name
        self.use_cache = use_cache
        self.config = config
        
        if use_cache:
            self._setup_cache()
    
    def _setup_cache(self):
        """Setup caching if enabled"""
        import platformdirs
        import os
        
        root = platformdirs.user_cache_dir("refinebench_eval")
        cache_path = os.path.join(root, f"cache_{self.model_name}.db")
        self.cache = dc.Cache(cache_path)
    
    def _hash_prompt(self, prompt: str) -> str:
        """Create hash for prompt caching"""
        return hashlib.sha256(f"{prompt}".encode()).hexdigest()
    
    def _check_cache(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Check if prompt is in cache"""
        if not self.use_cache:
            return None
        
        cache_key = self._hash_prompt(prompt)
        return self.cache.get(cache_key)
    
    def _save_cache(self, prompt: str, response: Dict[str, Any]) -> None:
        """Save response to cache"""
        if not self.use_cache:
            return
        
        cache_key = self._hash_prompt(prompt)
        self.cache[cache_key] = response
    
    @abstractmethod
    def generate(self, messages: Any, **kwargs) -> Dict[str, Any]:
        """
        Generate response from the model.
        
        Args:
            messages: Input messages
            **kwargs: Additional generation parameters
            
        Returns:
            Dictionary containing:
            - output: Generated text
            - reasoning_output: Reasoning text (if applicable)
            - total_tokens: Total tokens used
            - prompt_tokens: Prompt tokens
            - completion_tokens: Completion tokens
            - reasoning_tokens: Reasoning tokens (if applicable)
            - latency_ms: Latency in milliseconds
            - cost: Cost of the request
        """
        pass
    
    def __call__(self, messages: Any, **kwargs) -> Dict[str, Any]:
        """Make the engine callable"""
        return self.generate(messages, **kwargs)
