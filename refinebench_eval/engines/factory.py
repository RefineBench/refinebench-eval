"""
Engine factory for creating LLM engines.
Supports multiple providers including OpenAI, Anthropic, Google, OpenRouter, Together, Bedrock, VLLM, etc.
"""

from typing import Any, Optional
from ..config import RefineBenchConfig


def create_llm_engine(model_path: str, model_name: str, use_cache: bool = False, config: Optional[RefineBenchConfig] = None) -> Any:
    """
    Factory function to create appropriate LLM engine instance.
    
    Args:
        model_path: Path/identifier for the model
        model_name: Name of the model
        use_cache: Whether to use caching
        config: Configuration object with API keys
        
    Returns:
        LLM engine instance
    """
    print(f"Creating LLM engine for model: {model_path}")
    
    if "openrouter" in model_path:
        from .openrouter import ChatOpenRouter
        return ChatOpenRouter(model_path=model_path, model_name=model_name, use_cache=use_cache, config=config)
    
    elif "openai" in model_path or "gpt" in model_path.lower():
        from .openai import ChatOpenAI
        return ChatOpenAI(model_path=model_path, model_name=model_name, use_cache=use_cache, config=config)
    
    elif "anthropic" in model_path or "claude" in model_path.lower():
        from .anthropic import ChatAnthropic
        return ChatAnthropic(model_path=model_path, model_name=model_name, use_cache=use_cache, config=config)
    
    elif "google" in model_path or "gemini" in model_path.lower():
        from .google import ChatGoogle
        return ChatGoogle(model_path=model_path, model_name=model_name, use_cache=use_cache, config=config)
    
    elif "together" in model_path:
        from .together import ChatTogether
        return ChatTogether(model_path=model_path, model_name=model_name, use_cache=use_cache, config=config)
    
    elif "bedrock" in model_path:
        from .bedrock import ChatBedrock
        return ChatBedrock(model_path=model_path, model_name=model_name, use_cache=use_cache, config=config)
    
    elif "vllm" in model_path:
        from .vllm import ChatVLLM
        return ChatVLLM(model_path=model_path, model_name=model_name, use_cache=use_cache, config=config)
    
    elif "deepseek" in model_path:
        from .deepseek import ChatDeepSeek
        return ChatDeepSeek(model_path=model_path, model_name=model_name, use_cache=use_cache, config=config)
    
    else:
        raise ValueError(f"Engine {model_path} not supported. Supported engines: OpenAI, Anthropic, Google, OpenRouter, Together, Bedrock, VLLM, DeepSeek")
