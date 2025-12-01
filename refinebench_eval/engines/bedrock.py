"""
AWS Bedrock engine implementation.
"""

import os
import time
import json
import platformdirs
from typing import Dict, Any, List, Union, Optional
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .base import BaseEngine

try:
    import boto3
    from botocore.exceptions import ClientError
except ImportError:
    raise ImportError("If you'd like to use Amazon Bedrock models, please install the boto3 package by running `pip install boto3`")

try:
    from anthropic import AnthropicBedrock
except ImportError:
    AnthropicBedrock = None


class ChatBedrock(BaseEngine):
    """AWS Bedrock engine implementation"""
    
    def __init__(self, model_path: str, model_name: str, use_cache: bool = False, config: Optional[Any] = None):
        super().__init__(model_path, model_name, use_cache, config)
        
        # Get AWS credentials
        access_key = None
        secret_key = None
        region = None
        
        if config:
            access_key = getattr(config, 'bedrock_aws_access_key_id', None)
            secret_key = getattr(config, 'bedrock_aws_secret_access_key', None)
            region = getattr(config, 'bedrock_aws_region', None)
        
        if not access_key:
            access_key = os.getenv("AWS_ACCESS_KEY_ID")
        if not secret_key:
            secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        if not region:
            region = os.getenv("AWS_DEFAULT_REGION", "us-west-2")
        
        if not all([access_key, secret_key, region]):
            raise ValueError("AWS credentials are required. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_DEFAULT_REGION environment variables or provide them in config.")
        
        # Initialize clients based on model type
        if 'claude' in self.model_name.lower() and AnthropicBedrock:
            self.client = AnthropicBedrock(
                aws_region=region,
                max_retries=30
            )
        else:
            self.client = boto3.client(
                "bedrock-runtime", 
                region_name=region,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key
            )
    
    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, messages: Union[str, List[Dict[str, str]]], **kwargs) -> Dict[str, Any]:
        """
        Generate response using AWS Bedrock API.
        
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
        
        try:
            # Handle different model types
            if 'claude' in self.model_name.lower() and hasattr(self.client, 'messages'):
                # Anthropic Claude models
                response = self.client.messages.create(
                    model=self.model_path,
                    messages=message_list,
                    temperature=kwargs.get("temperature", 0.9),
                    max_tokens=kwargs.get("max_tokens", 10000),
                    top_p=kwargs.get("top_p", 1.0),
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
                
            else:
                # Other Bedrock models (Llama, etc.)
                # Prepare request body
                request_body = {
                    "prompt": self._format_messages_for_bedrock(message_list),
                    "max_gen_len": kwargs.get("max_tokens", 10000),
                    "temperature": kwargs.get("temperature", 0.9),
                    "top_p": kwargs.get("top_p", 1.0),
                }
                
                response = self.client.invoke_model(
                    modelId=self.model_path,
                    body=json.dumps(request_body)
                )
                
                response_body = json.loads(response['body'].read())
                
                # Extract response data
                result = {
                    "output": response_body.get('generation', ''),
                    "reasoning_output": "",
                    "total_tokens": response_body.get('usage', {}).get('total_tokens', 0),
                    "prompt_tokens": response_body.get('usage', {}).get('prompt_tokens', 0),
                    "completion_tokens": response_body.get('usage', {}).get('completion_tokens', 0),
                    "reasoning_tokens": 0,
                    "latency_ms": int((time.time() - start_time) * 1000),
                    "cost": self._calculate_cost(response_body.get('usage', {}).get('total_tokens', 0)),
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
    
    def _format_messages_for_bedrock(self, messages: List[Dict[str, str]]) -> str:
        """Format messages for Bedrock API"""
        formatted = ""
        for msg in messages:
            if msg["role"] == "user":
                formatted += f"Human: {msg['content']}\n"
            elif msg["role"] == "assistant":
                formatted += f"Assistant: {msg['content']}\n"
            elif msg["role"] == "system":
                formatted = f"System: {msg['content']}\n" + formatted
        formatted += "Assistant:"
        return formatted
    
    def _calculate_cost(self, total_tokens: int) -> float:
        """Calculate cost based on token usage"""
        # Rough cost estimation for Bedrock models
        if "claude" in self.model_name.lower():
            return total_tokens * 0.00001  # $0.01 per 1K tokens
        elif "llama" in self.model_name.lower():
            return total_tokens * 0.000001  # $0.001 per 1K tokens
        else:
            return total_tokens * 0.000005  # Default estimation
