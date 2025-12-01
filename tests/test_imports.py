"""
Tests for module imports to ensure the library is properly structured.
"""

import pytest


class TestImports:
    """Test that all modules can be imported correctly"""
    
    def test_core_imports(self):
        """Test core module imports"""
        from refinebench_eval import (
            RefineBenchEvaluator,
            RefineBenchConfig,
            RefineBenchDataset,
            RefineBenchReporter
        )
        assert RefineBenchEvaluator is not None
        assert RefineBenchConfig is not None
        assert RefineBenchDataset is not None
        assert RefineBenchReporter is not None
    
    def test_config_imports(self):
        """Test config module imports"""
        from refinebench_eval.config import (
            ModelConfig,
            ExperimentalConfig,
            RefineBenchConfig
        )
        assert ModelConfig is not None
        assert ExperimentalConfig is not None
        assert RefineBenchConfig is not None
    
    def test_dataset_import(self):
        """Test dataset module import"""
        from refinebench_eval.dataset import RefineBenchDataset
        assert RefineBenchDataset is not None
    
    def test_reporter_import(self):
        """Test reporter module import"""
        from refinebench_eval.reporter import RefineBenchReporter
        assert RefineBenchReporter is not None
    
    def test_utils_imports(self):
        """Test utils module imports"""
        from refinebench_eval.utils import MessageBuilder
        assert MessageBuilder is not None
    
    def test_engines_imports(self):
        """Test engines module imports"""
        from refinebench_eval.engines.factory import create_llm_engine
        assert create_llm_engine is not None


if __name__ == "__main__":
    pytest.main([__file__])

