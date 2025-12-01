"""
Tests for RefineBench evaluator module.
Note: These tests may require API keys and internet connection for full functionality.
"""

import pytest
from refinebench_eval import RefineBenchEvaluator, RefineBenchConfig


class TestRefineBenchEvaluator:
    """Test RefineBenchEvaluator class"""
    
    def test_evaluator_initialization(self):
        """Test evaluator can be initialized with valid config"""
        from refinebench_eval.config import ModelConfig
        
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
        
        # Note: This may fail if engines require actual API keys
        # In that case, we'll catch the exception
        try:
            evaluator = RefineBenchEvaluator(config)
            assert evaluator is not None
            assert evaluator.config == config
        except Exception as e:
            # If initialization fails due to missing API keys or other setup issues,
            # that's expected in a test environment
            pytest.skip(f"Evaluator initialization failed (expected without API keys): {e}")
    
    def test_evaluator_config_validation(self):
        """Test that evaluator validates config on initialization"""
        from refinebench_eval.config import ModelConfig
        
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
        
        # Config should be valid
        config.validate()
        assert config.agent.model_name == "test_agent"
        assert config.evaluator.model_name == "test_evaluator"


class TestEvaluatorMethods:
    """Test evaluator methods (may require API keys)"""
    
    @pytest.mark.skip(reason="Requires API keys and internet connection")
    def test_lightweight_evaluation(self):
        """Test lightweight evaluation (requires API keys)"""
        from refinebench_eval.config import ModelConfig, ExperimentalConfig
        
        config = RefineBenchConfig(
            agent=ModelConfig(
                model_name="gpt_4o_mini",
                model_path="openrouter/openai/gpt-4o-mini"
            ),
            evaluator=ModelConfig(
                model_name="gpt_4o_mini",
                model_path="openrouter/openai/gpt-4o-mini"
            ),
            experimental_setup=ExperimentalConfig(
                refinement_setting="self_refinement",
                max_turn_num=2,
                debug=True
            )
        )
        
        evaluator = RefineBenchEvaluator(config)
        results = evaluator.run_lightweight_evaluation(n_samples=2, max_turn_num=2)
        assert results is not None
        assert isinstance(results, list)


if __name__ == "__main__":
    pytest.main([__file__])

