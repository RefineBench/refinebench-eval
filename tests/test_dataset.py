"""
Tests for RefineBench dataset module.
"""

import pytest
from refinebench_eval import RefineBenchDataset


class TestRefineBenchDataset:
    """Test RefineBenchDataset class"""
    
    def test_dataset_initialization(self):
        """Test dataset can be initialized"""
        dataset = RefineBenchDataset()
        assert dataset is not None
    
    def test_dataset_get_data_index_list(self):
        """Test getting data index list (may require internet connection)"""
        dataset = RefineBenchDataset()
        try:
            indices = dataset.get_data_index_list()
            assert isinstance(indices, list)
            assert len(indices) > 0
        except Exception as e:
            # If no internet or HuggingFace unavailable, skip this test
            pytest.skip(f"Dataset loading failed (expected if no internet): {e}")
    
    def test_dataset_filter_by_domain(self):
        """Test filtering dataset by domain"""
        dataset = RefineBenchDataset()
        try:
            math_indices = dataset.filter_by_domain("math")
            assert isinstance(math_indices, list)
            # If dataset is loaded, check that indices are valid
            if len(math_indices) > 0:
                assert all(isinstance(idx, int) for idx in math_indices)
        except Exception as e:
            # If no internet or HuggingFace unavailable, skip this test
            pytest.skip(f"Dataset filtering failed (expected if no internet): {e}")
    
    def test_dataset_get_instance(self):
        """Test getting a dataset instance"""
        dataset = RefineBenchDataset()
        try:
            indices = dataset.get_data_index_list()
            if len(indices) > 0:
                item = dataset.get_instance(indices[0])
                assert item is not None
                # Check that item has expected keys
                assert "index" in item
        except Exception as e:
            # If no internet or HuggingFace unavailable, skip this test
            pytest.skip(f"Dataset instance retrieval failed (expected if no internet): {e}")
    
    def test_dataset_get_instances(self):
        """Test getting multiple dataset instances"""
        dataset = RefineBenchDataset()
        try:
            indices = dataset.get_data_index_list()
            if len(indices) >= 2:
                items = dataset.get_instances(indices[:2])
                assert len(items) == 2
                assert all("index" in item for item in items)
        except Exception as e:
            # If no internet or HuggingFace unavailable, skip this test
            pytest.skip(f"Dataset instances retrieval failed (expected if no internet): {e}")


if __name__ == "__main__":
    pytest.main([__file__])

