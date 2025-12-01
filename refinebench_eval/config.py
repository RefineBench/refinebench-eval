"""
Configuration management for RefineBench evaluation.
Supports both environment variables and .env file loading.
"""

import os
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from dotenv import load_dotenv


@dataclass
class ModelConfig:
    """Configuration for a model (agent or evaluator)"""
    model_name: str
    model_path: str
    temperature: float = 0.9
    top_p: float = 1.0
    max_tokens: int = 10000
    reasoning_effort: str = "medium"


@dataclass
class ExperimentalConfig:
    """Configuration for experimental setup"""
    refinement_setting: str = "self_refinement"
    max_turn_num: int = 5
    max_workers: int = 1
    seed: int = 0
    debug: bool = False
    use_cache: bool = False
    unknown_ratio: float = 0.5  # For partial guided refinement
    run_domain: bool = False
    domain: Optional[str] = None
    enforce_execution: bool = False
    mode: str = None


@dataclass
class RefineBenchConfig:
    """Main configuration class for RefineBench evaluation"""
    agent: Optional[ModelConfig] = None
    evaluator: Optional[ModelConfig] = None
    experimental_setup: Optional[ExperimentalConfig] = None
    
    # API Keys
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    together_api_key: Optional[str] = None
    bedrock_aws_access_key_id: Optional[str] = None
    bedrock_aws_secret_access_key: Optional[str] = None
    bedrock_aws_region: Optional[str] = None
    deepseek_api_key: Optional[str] = None
    
    def __post_init__(self):
        """Initialize default configurations if not provided"""
        if self.agent is None:
            self.agent = ModelConfig(
                model_name="gpt-4o-mini",
                model_path="openai/gpt-4o-mini"
            )
        if self.evaluator is None:
            self.evaluator = ModelConfig(
                model_name="gpt-4o-mini", 
                model_path="openai/gpt-4o-mini"
            )
        if self.experimental_setup is None:
            self.experimental_setup = ExperimentalConfig()
        
        # Load API keys from environment if not provided
        self._load_api_keys_from_env()
    
    def _load_api_keys_from_env(self):
        """Load API keys from environment variables"""
        # Load .env file if it exists
        load_dotenv()
        
        # Load API keys from environment variables if not already set
        if self.openai_api_key is None:
            self.openai_api_key = os.getenv("OPENAI_API_KEY")
        if self.anthropic_api_key is None:
            self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        if self.google_api_key is None:
            self.google_api_key = os.getenv("GOOGLE_API_KEY")
        if self.openrouter_api_key is None:
            self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        if self.together_api_key is None:
            self.together_api_key = os.getenv("TOGETHER_API_KEY")
        if self.bedrock_aws_access_key_id is None:
            self.bedrock_aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
        if self.bedrock_aws_secret_access_key is None:
            self.bedrock_aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        if self.bedrock_aws_region is None:
            self.bedrock_aws_region = os.getenv("AWS_DEFAULT_REGION")
        if self.deepseek_api_key is None:
            self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "RefineBenchConfig":
        """Create configuration from dictionary"""
        agent_config = ModelConfig(**config_dict.get("agent", {}))
        evaluator_config = ModelConfig(**config_dict.get("evaluator", {}))
        experimental_config = ExperimentalConfig(**config_dict.get("experimental_setup", {}))
        
        config = cls(
            agent=agent_config,
            evaluator=evaluator_config,
            experimental_setup=experimental_config
        )
        
        # Set API keys if provided
        for key in ["openai_api_key", "anthropic_api_key", "google_api_key", 
                   "openrouter_api_key", "together_api_key", "bedrock_aws_access_key_id",
                   "bedrock_aws_secret_access_key", "bedrock_aws_region"]:
            if key in config_dict:
                setattr(config, key, config_dict[key])
        
        return config
    
    def _get_provider_from_model_path(self, model_path: str) -> str:
        """Extract the actual provider from model path"""
        parts = model_path.split('/')
        if len(parts) >= 2:
            return parts[0]  # 첫 번째 부분이 실제 제공업체
        return model_path  # fallback
    
    def validate(self) -> None:
        """Validate configuration"""
        if self.experimental_setup.refinement_setting not in [
            "self_refinement", "guided_refinement", 
            "partial_guided_refinement", "self_refinement_with_criteria"
        ]:
            raise ValueError(f"Invalid refinement setting: {self.experimental_setup.refinement_setting}")
        
        if self.experimental_setup.refinement_setting == "partial_guided_refinement":
            if not (0 < self.experimental_setup.unknown_ratio < 1):
                raise ValueError("unknown_ratio must be between 0 and 1 for partial guided refinement")
        
        # Validate API keys based on actual providers
        self._validate_api_keys_by_provider()
    
    def _validate_api_keys_by_provider(self) -> None:
        """Validate API keys based on actual provider from model path"""
        providers = {
            'openrouter': ('OpenRouter', self.openrouter_api_key),
            'openai': ('OpenAI', self.openai_api_key),
            'anthropic': ('Anthropic', self.anthropic_api_key),
            'google': ('Google', self.google_api_key),
            'together': ('Together', self.together_api_key),
            'bedrock': ('Bedrock', (self.bedrock_aws_access_key_id, self.bedrock_aws_secret_access_key, self.bedrock_aws_region)),
            'deepseek': ('DeepSeek', self.deepseek_api_key)
        }
        
        for model_config in [self.agent, self.evaluator]:
            if model_config:
                provider = self._get_provider_from_model_path(model_config.model_path)
                if provider in providers:
                    provider_name, api_key_or_creds = providers[provider]
                    
                    if provider == 'bedrock':
                        # Bedrock은 여러 자격증명이 필요
                        if not all(api_key_or_creds):
                            raise ValueError(f"AWS credentials required for {provider_name} models")
                    else:
                        # 일반적인 API 키 검증
                        if not api_key_or_creds:
                            raise ValueError(f"{provider_name} API key required for {provider_name} models")
