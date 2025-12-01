#!/usr/bin/env python3
"""
Example script demonstrating how to generate pretty reports from RefineBench evaluation results.

This script shows:
1. How to load evaluation results from a directory
2. How to calculate comprehensive statistics
3. How to display a pretty formatted report
4. How to export the report to JSON for further analysis
"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from refinebench_eval import RefineBenchReporter


def main():
    parser = argparse.ArgumentParser(
        description="Generate pretty reports from RefineBench evaluation results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate report from results directory
  python generate_report.py --results-dir ../results --max-turns 5

  # Generate and export report to JSON
  python generate_report.py --results-dir ../results --export report.json

  # Generate report for specific refinement setting
  python generate_report.py --results-dir ../results --refinement-setting guided_refinement
        """
    )
    
    parser.add_argument(
        "--results-dir",
        default="../results",
        help="Directory containing evaluation results (default: ../results)"
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=5,
        help="Maximum number of turns to analyze (default: 5)"
    )
    parser.add_argument(
        "--refinement-setting",
        choices=["self_refinement", "guided_refinement", "partial_guided_refinement", "self_refinement_with_criteria"],
        help="Specific refinement setting to analyze (optional)"
    )
    parser.add_argument(
        "--export",
        help="Export report to JSON file (optional)"
    )
    parser.add_argument(
        "--no-domains",
        action="store_true",
        help="Disable domain-level statistics"
    )
    
    args = parser.parse_args()
    
    # Initialize reporter
    print(f"📊 Initializing RefineBench Reporter...")
    reporter = RefineBenchReporter(args.results_dir)
    
    # Load results
    print(f"📂 Loading results from: {args.results_dir}")
    reporter.load_results(
        refinement_setting=args.refinement_setting,
        max_turn_num=args.max_turns
    )
    
    # Calculate statistics
    print(f"🔢 Calculating statistics...")
    stats = reporter.calculate_statistics(max_turn_num=args.max_turns)
    
    # Print report
    reporter.print_report(
        stats=stats,
        max_turn_num=args.max_turns,
        show_domains=not args.no_domains
    )
    
    # Export if requested
    if args.export:
        reporter.export_report(args.export, stats=stats, max_turn_num=args.max_turns)
        print(f"\n✅ Report exported to: {args.export}")


if __name__ == "__main__":
    main()

