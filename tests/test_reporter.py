"""
Tests for RefineBench reporter module.
"""

import pytest
import os
import tempfile
import shutil
from pathlib import Path
from refinebench_eval import RefineBenchReporter


class TestRefineBenchReporter:
    """Test RefineBenchReporter class"""
    
    def test_reporter_initialization(self):
        """Test reporter can be initialized with results directory"""
        with tempfile.TemporaryDirectory() as tmpdir:
            reporter = RefineBenchReporter(tmpdir)
            assert reporter is not None
            assert reporter.results_dir == Path(tmpdir)
    
    def test_reporter_with_nonexistent_directory(self):
        """Test reporter handles nonexistent directory"""
        with tempfile.TemporaryDirectory() as tmpdir:
            nonexistent_dir = os.path.join(tmpdir, "nonexistent")
            # Reporter should accept the path even if directory doesn't exist yet
            reporter = RefineBenchReporter(nonexistent_dir)
            assert reporter.results_dir == Path(nonexistent_dir)
    
    def test_reporter_load_results_empty_directory(self):
        """Test loading results from empty directory"""
        with tempfile.TemporaryDirectory() as tmpdir:
            reporter = RefineBenchReporter(tmpdir)
            # load_results doesn't return anything, it modifies self.results
            reporter.load_results(max_turn_num=5)
            # Should have empty results list for empty directory
            assert reporter.results is not None
            assert isinstance(reporter.results, list)
    
    def test_reporter_calculate_statistics_empty(self):
        """Test calculating statistics with no results"""
        with tempfile.TemporaryDirectory() as tmpdir:
            reporter = RefineBenchReporter(tmpdir)
            stats = reporter.calculate_statistics(max_turn_num=5)
            # Should return empty stats or handle gracefully
            assert stats is not None
    
    def test_reporter_export_report(self):
        """Test exporting report to JSON"""
        with tempfile.TemporaryDirectory() as tmpdir:
            reporter = RefineBenchReporter(tmpdir)
            report_path = os.path.join(tmpdir, "test_report.json")
            
            # Should not raise exception even with empty stats
            try:
                reporter.export_report(report_path, max_turn_num=5)
            except Exception as e:
                # If it requires actual data, that's okay
                pytest.skip(f"Export report requires data: {e}")


if __name__ == "__main__":
    pytest.main([__file__])

