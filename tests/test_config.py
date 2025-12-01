"""
Tests for RefineBench configuration module.
"""

import pytest
from refinebench_eval import RefineBenchConfig
from refinebench_eval.config import ModelConfig, ExperimentalConfig


class TestModelConfig:
    """Test ModelConfig class"""
    
    def test_model_config_creation(self):
        """Test basic ModelConfig creation"""
        config = ModelConfig(
            model_name="test_model",
            model_path="test/path"
        )
        assert config.model_name == "test_model"
        assert config.model_path == "test/path"
        assert config.temperature == 0.9  # default
        assert config.top_p == 1.0  # default
        assert config.max_tokens == 10000  # default
    
    def test_model_config_with_custom_params(self):
        """Test ModelConfig with custom parameters"""
        config = ModelConfig(
            model_name="gpt-4",
            model_path="openai/gpt-4",
            temperature=0.7,
            top_p=0.95,
            max_tokens=5000,
            reasoning_effort="medium"
        )
        assert config.temperature == 0.7
        assert config.top_p == 0.95
        assert config.max_tokens == 5000
        assert config.reasoning_effort == "medium"


class TestExperimentalConfig:
    """Test ExperimentalConfig class"""
    
    def test_experimental_config_creation(self):
        """Test basic ExperimentalConfig creation"""
        config = ExperimentalConfig()
        assert config.refinement_setting == "self_refinement"
        assert config.max_turn_num == 5
        assert config.max_workers == 1
        assert config.seed == 0
        assert config.debug == False
    
    def test_experimental_config_with_custom_params(self):
        """Test ExperimentalConfig with custom parameters"""
        config = ExperimentalConfig(
            refinement_setting="guided_refinement",
            max_turn_num=10,
            max_workers=4,
            seed=42,
            debug=True,
            use_cache=True,
            unknown_ratio=0.5
        )
        assert config.refinement_setting == "guided_refinement"
        assert config.max_turn_num == 10
        assert config.max_workers == 4
        assert config.seed == 42
        assert config.debug == True
        assert config.use_cache == True
        assert config.unknown_ratio == 0.5


class TestRefineBenchConfig:
    """Test RefineBenchConfig class"""
    
    def test_refinebench_config_creation(self):
        """Test basic RefineBenchConfig creation"""
        config = RefineBenchConfig(
            agent=ModelConfig(
                model_name="test_agent",
                model_path="test/agent"
            ),
            evaluator=ModelConfig(
                model_name="test_evaluator",
                model_path="test/evaluator"
            )
        )
        assert config.agent.model_name == "test_agent"
        assert config.evaluator.model_name == "test_evaluator"
        assert config.experimental_setup.refinement_setting == "self_refinement"
    
    def test_refinebench_config_validation(self):
        """Test RefineBenchConfig validation"""
        config = RefineBenchConfig(
            agent=ModelConfig(
                model_name="test_agent",
                model_path="test/agent"
            ),
            evaluator=ModelConfig(
                model_name="test_evaluator",
                model_path="test/evaluator"
            )
        )
        # Should not raise an exception
        config.validate()
    
    def test_refinebench_config_with_experimental_setup(self):
        """Test RefineBenchConfig with custom experimental setup"""
        config = RefineBenchConfig(
            agent=ModelConfig(
                model_name="test_agent",
                model_path="test/agent"
            ),
            evaluator=ModelConfig(
                model_name="test_evaluator",
                model_path="test/evaluator"
            ),
            experimental_setup=ExperimentalConfig(
                refinement_setting="guided_refinement",
                max_turn_num=3,
                max_workers=2
            )
        )
        assert config.experimental_setup.refinement_setting == "guided_refinement"
        assert config.experimental_setup.max_turn_num == 3
        assert config.experimental_setup.max_workers == 2


if __name__ == "__main__":
    pytest.main([__file__])

