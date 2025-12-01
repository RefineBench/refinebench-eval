# RefineBench Examples

This directory contains example scripts demonstrating various features of RefineBench.

## Available Examples

### 1. Generate Report (`generate_report.py`)

Demonstrates how to generate comprehensive reports from evaluation results.

**Usage:**
```bash
# Basic usage
python generate_report.py --results-dir ../results --max-turns 5

# Export to JSON
python generate_report.py --results-dir ../results --export report.json

# Specific refinement setting
python generate_report.py --results-dir ../results --refinement-setting guided_refinement
```

**Features:**
- Load evaluation results from any directory
- Calculate comprehensive statistics (accuracy, costs, latency)
- Display pretty formatted console report
- Export reports to JSON for further analysis
- Domain-level breakdown

## Quick Start

1. Run an evaluation first:
```bash
cd ..
refinebench-eval --mode lightweight --n-samples 5 --max-turn-num 3
```

2. Generate a report:
```bash
cd examples
python generate_report.py --results-dir ../results
```

## Python API Usage

You can also use the reporting features directly in your Python code:

```python
from refinebench_eval import RefineBenchReporter

# Initialize and load results
reporter = RefineBenchReporter("./results")
reporter.load_results(max_turn_num=5)

# Calculate and display statistics
stats = reporter.calculate_statistics(max_turn_num=5)
reporter.print_report(stats=stats, max_turn_num=5)

# Export to JSON
reporter.export_report("report.json", stats=stats)
```

