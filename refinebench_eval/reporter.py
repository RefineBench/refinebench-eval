"""
Pretty reporting for RefineBench evaluation results.
"""

import os
import json
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


class RefineBenchReporter:
    """Generate and display pretty reports for RefineBench evaluation results"""
    
    def __init__(self, results_dir: str):
        """
        Initialize reporter with results directory.
        
        Args:
            results_dir: Directory containing evaluation results
        """
        self.results_dir = Path(results_dir)
        self.results = []
        self.report_df = None
        
    def load_results(self, refinement_setting: Optional[str] = None, max_turn_num: int = 5) -> None:
        """
        Load results from directory.
        
        Args:
            refinement_setting: Specific refinement setting to load (optional)
            max_turn_num: Maximum number of turns to analyze
        """
        logger.info(f"Loading results from {self.results_dir}")
        
        # Find all JSON files
        if refinement_setting:
            # Load from specific refinement setting directory
            pattern = f"{refinement_setting}/**/*.json"
        else:
            # Load all JSON files in results directory
            pattern = "**/*.json"
        
        json_files = list(self.results_dir.glob(pattern))
        
        for json_file in json_files:
            if json_file.name.startswith("refinebench-"):
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        result = json.load(f)
                        result['_file_path'] = str(json_file)
                        self.results.append(result)
                except Exception as e:
                    logger.warning(f"Failed to load {json_file}: {e}")
        
        logger.info(f"Loaded {len(self.results)} results")
    
    def _get_accuracy(self, eval_result: Dict[str, str], checklist_num: int) -> float:
        """
        Calculate accuracy (percentage of 'Yes' in checklist items).
        
        Args:
            eval_result: Evaluation results dictionary
            checklist_num: Total number of checklist items
            
        Returns:
            Accuracy as percentage (0-100)
        """
        if not isinstance(eval_result, dict) or len(eval_result) == 0:
            return 0.0
        
        decisions = [1 if item.strip().lower() == 'yes' else 0 
                    for item in eval_result.values()]
        return 100.0 * sum(decisions) / len(decisions)
    
    def _get_pass_accuracy(self, eval_result: Dict[str, str], checklist_num: int) -> float:
        """
        Calculate pass accuracy (100 if all items are 'Yes', 0 otherwise).
        
        Args:
            eval_result: Evaluation results dictionary
            checklist_num: Total number of checklist items
            
        Returns:
            Pass accuracy (0 or 100)
        """
        if not isinstance(eval_result, dict) or len(eval_result) == 0:
            return 0.0
        
        decisions = [1 if item.strip().lower() == 'yes' else 0 
                    for item in eval_result.values()]
        
        if sum(decisions) == checklist_num:
            return 100.0
        return 0.0
    
    def calculate_statistics(self, max_turn_num: int = 5) -> Dict[str, Any]:
        """
        Calculate statistics from loaded results following RefineBench metrics.
        
        Args:
            max_turn_num: Maximum number of turns to analyze
            
        Returns:
            Dictionary containing statistics
        """
        if not self.results:
            logger.warning("No results loaded")
            return {}
        
        # Build DataFrame for analysis
        records = []
        latest_perf = defaultdict(dict)  # Track latest performance for termination
        
        for result in self.results:
            index = result.get('index', 'unknown')
            domain = result.get('field', 'Unknown')
            checklist_num = len(result.get('checklist', []))
            
            for turn_num in range(1, max_turn_num + 1):
                eval_key = f'{turn_num}_evaluation'
                
                if eval_key not in result:
                    continue
                
                eval_result = result[eval_key]
                
                # Handle termination
                terminated = False
                if eval_result == "TERMINATION" or eval_result == {}:
                    if index in latest_perf and turn_num > 1:
                        acc = latest_perf[index]['acc']
                        pass_acc = latest_perf[index]['pass_acc']
                        terminated = True
                    else:
                        continue
                else:
                    acc = self._get_accuracy(eval_result, checklist_num)
                    pass_acc = self._get_pass_accuracy(eval_result, checklist_num)
                    latest_perf[index] = {'acc': acc, 'pass_acc': pass_acc}
                
                # Get costs and latency
                cost = result.get(f'{turn_num}_cost', 0) + result.get(f'{turn_num}_eval_cost', 0)
                tokens = result.get(f'{turn_num}_total_tokens', 0) + result.get(f'{turn_num}_eval_total_tokens', 0)
                latency = result.get(f'{turn_num}_latency_ms', 0) + result.get(f'{turn_num}_eval_latency_ms', 0)
                
                records.append({
                    'index': index,
                    'domain': domain,
                    'turn_num': turn_num,
                    'acc': acc,
                    'pass_acc': pass_acc,
                    'cost': cost,
                    'tokens': tokens,
                    'latency_ms': latency,
                    'terminated': terminated
                })
        
        if not records:
            logger.warning("No evaluation data found")
            return {}
        
        self.report_df = pd.DataFrame(records)
        
        # Calculate overall statistics
        stats = {
            'total_samples': len(set(self.report_df['index'])),
            'turns': {},
            'overall': {
                'total_cost': self.report_df['cost'].sum(),
                'total_tokens': int(self.report_df['tokens'].sum()),
                'total_latency_ms': self.report_df['latency_ms'].sum(),
            }
        }
        
        # Calculate per-turn statistics
        for turn_num in range(1, max_turn_num + 1):
            turn_df = self.report_df[self.report_df['turn_num'] == turn_num]
            
            if len(turn_df) == 0:
                continue
            
            turn_stats = {
                'samples': len(turn_df),
                'acc': turn_df['acc'].mean(),
                'pass_acc': turn_df['pass_acc'].mean(),
                'total_cost': turn_df['cost'].sum(),
                'avg_cost': turn_df['cost'].mean(),
                'total_tokens': int(turn_df['tokens'].sum()),
                'total_latency_ms': turn_df['latency_ms'].sum(),
                'avg_latency_ms': turn_df['latency_ms'].mean(),
                'terminated_count': turn_df['terminated'].sum(),
            }
            
            stats['turns'][turn_num] = turn_stats
        
        # Calculate domain statistics
        stats['domains'] = self._calculate_domain_statistics_v2(max_turn_num)
        
        return stats
    
    def _calculate_domain_statistics_v2(self, max_turn_num: int) -> Dict[str, Any]:
        """Calculate statistics per domain using DataFrame"""
        if self.report_df is None or len(self.report_df) == 0:
            return {}
        
        domain_stats = {}
        
        for domain in self.report_df['domain'].unique():
            domain_df = self.report_df[self.report_df['domain'] == domain]
            domain_stats[domain] = {
                'count': len(domain_df['index'].unique()),
                'turns': {}
            }
            
            for turn_num in range(1, max_turn_num + 1):
                turn_df = domain_df[domain_df['turn_num'] == turn_num]
                
                if len(turn_df) > 0:
                    domain_stats[domain]['turns'][turn_num] = {
                        'acc': turn_df['acc'].mean(),
                        'pass_acc': turn_df['pass_acc'].mean(),
                        'samples': len(turn_df)
                    }
        
        return domain_stats
    
    def print_report(self, stats: Optional[Dict[str, Any]] = None, max_turn_num: int = 5, show_domains: bool = True) -> None:
        """
        Print a pretty report to console.
        
        Args:
            stats: Statistics dictionary (will calculate if not provided)
            max_turn_num: Maximum number of turns to display
            show_domains: Whether to show domain-level statistics
        """
        if stats is None:
            stats = self.calculate_statistics(max_turn_num)
        
        if not stats:
            print("❌ No statistics available")
            return
        
        # Print header
        print("\n" + "="*100)
        print("📊 REFINEBENCH EVALUATION REPORT")
        print("="*100 + "\n")
        
        # Print overall statistics
        print(f"📈 Overall Statistics:")
        print(f"  • Total Samples: {stats['total_samples']}")
        print(f"  • Total Cost: ${stats['overall']['total_cost']:.4f}")
        print(f"  • Total Tokens: {stats['overall']['total_tokens']:,}")
        print(f"  • Total Time: {stats['overall']['total_latency_ms']/1000:.2f}s")
        print()
        
        # Print per-turn statistics
        print("🔄 Per-Turn Statistics:")
        print("-" * 100)
        
        # Header with both acc and pass_acc
        header = f"{'Turn':<6} {'Samples':<10} {'Acc (%)':<12} {'Pass@t (%)':<14} {'Avg Cost':<12} {'Tokens':<12} {'Time (s)':<10}"
        print(header)
        print("-" * 100)
        
        for turn_num in range(1, max_turn_num + 1):
            if turn_num not in stats['turns']:
                continue
            
            turn_stats = stats['turns'][turn_num]
            
            if turn_stats['samples'] == 0:
                continue
            
            acc = turn_stats['acc']
            pass_acc = turn_stats['pass_acc']
            avg_cost = turn_stats['avg_cost']
            tokens = turn_stats['total_tokens']
            time_s = turn_stats['total_latency_ms'] / 1000
            
            row = f"{turn_num:<6} {turn_stats['samples']:<10} {acc:>6.2f}%{'':<6} {pass_acc:>6.2f}%{'':<8} ${avg_cost:>7.4f}{'':<3} {tokens:>9,}{'':<3} {time_s:>7.2f}"
            print(row)
        
        print("-" * 100)
        print()
        
        # Print improvement across turns
        print("📈 Improvement Across Turns:")
        print("-" * 100)
        
        turn_metrics = []
        for turn_num in range(1, max_turn_num + 1):
            if turn_num in stats['turns'] and stats['turns'][turn_num]['samples'] > 0:
                turn_metrics.append((
                    turn_num, 
                    stats['turns'][turn_num]['acc'],
                    stats['turns'][turn_num]['pass_acc']
                ))
        
        if len(turn_metrics) >= 1:
            for i, (turn_num, acc, pass_acc) in enumerate(turn_metrics):
                if i == 0:
                    print(f"  Turn {turn_num}: Acc={acc:>6.2f}%, Pass@t={pass_acc:>6.2f}% (baseline)")
                else:
                    prev_acc = turn_metrics[i-1][1]
                    prev_pass = turn_metrics[i-1][2]
                    acc_improvement = acc - prev_acc
                    pass_improvement = pass_acc - prev_pass
                    acc_symbol = "📈" if acc_improvement > 0 else "📉" if acc_improvement < 0 else "➡️"
                    pass_symbol = "📈" if pass_improvement > 0 else "📉" if pass_improvement < 0 else "➡️"
                    print(f"  Turn {turn_num}: Acc={acc:>6.2f}% ({acc_improvement:+.2f}% {acc_symbol}), Pass@t={pass_acc:>6.2f}% ({pass_improvement:+.2f}% {pass_symbol})")
        
        print()
        
        # Print domain statistics
        if show_domains and 'domains' in stats and stats['domains']:
            print("🌐 Domain-Level Statistics:")
            print("-" * 100)
            
            for domain, domain_data in sorted(stats['domains'].items()):
                print(f"\n  📚 {domain} ({domain_data['count']} samples)")
                
                for turn_num in range(1, max_turn_num + 1):
                    if turn_num in domain_data['turns']:
                        turn_data = domain_data['turns'][turn_num]
                        acc = turn_data['acc']
                        pass_acc = turn_data['pass_acc']
                        samples = turn_data['samples']
                        print(f"     Turn {turn_num}: Acc={acc:>6.2f}%, Pass@t={pass_acc:>6.2f}% ({samples} samples)")
            
            print()
        
        print("="*100)
        print("✅ Report Complete!")
        print("="*100 + "\n")
    
    def export_report(self, output_file: str, stats: Optional[Dict[str, Any]] = None, max_turn_num: int = 5) -> None:
        """
        Export report to JSON file.
        
        Args:
            output_file: Path to output file
            stats: Statistics dictionary (will calculate if not provided)
            max_turn_num: Maximum number of turns to analyze
        """
        if stats is None:
            stats = self.calculate_statistics(max_turn_num)
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Report exported to {output_path}")
        print(f"📝 Report exported to: {output_path}")
    
    def save_csv_reports(self, output_dir: str, max_turn_num: int = 5) -> None:
        """
        Save detailed reports as CSV/TSV files.
        
        Args:
            output_dir: Directory to save CSV files
            max_turn_num: Maximum number of turns to analyze
        """
        if self.report_df is None:
            logger.warning("No report DataFrame available. Run calculate_statistics first.")
            return
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save full DataFrame
        full_report_path = output_path / "full_report.tsv"
        self.report_df.to_csv(full_report_path, sep="\t", index=False, float_format="%.2f")
        print(f"📊 Full report saved to: {full_report_path}")
        
        # Save average performance by turn (wide format)
        turn_performance = self._get_turn_performance_table(max_turn_num)
        if turn_performance is not None:
            perf_path = output_path / "performance_by_turn.tsv"
            turn_performance.to_csv(perf_path, sep="\t", index=False, float_format="%.2f")
            print(f"📊 Turn performance saved to: {perf_path}")
        
        # Save domain-level performance
        domain_performance = self._get_domain_performance_table(max_turn_num)
        if domain_performance is not None:
            domain_path = output_path / "performance_by_domain.tsv"
            domain_performance.to_csv(domain_path, sep="\t", index=False, float_format="%.2f")
            print(f"📊 Domain performance saved to: {domain_path}")
        
        # Save cost and latency summary
        cost_summary = self._get_cost_latency_table(max_turn_num)
        if cost_summary is not None:
            cost_path = output_path / "cost_latency_summary.tsv"
            cost_summary.to_csv(cost_path, sep="\t", index=False, float_format="%.4f")
            print(f"💰 Cost/latency summary saved to: {cost_path}")
        
        logger.info(f"All CSV reports saved to {output_path}")
    
    def _get_turn_performance_table(self, max_turn_num: int) -> Optional[pd.DataFrame]:
        """Generate turn performance table in wide format"""
        if self.report_df is None or len(self.report_df) == 0:
            return None
        
        # Group by turn
        grouped = self.report_df.groupby(['turn_num'])[['acc', 'pass_acc']].mean().round(2).reset_index()
        
        # Pivot to wide format
        result_data = {'turn_num': [], 'acc': [], 'pass_acc': []}
        
        for turn_num in range(1, max_turn_num + 1):
            turn_data = grouped[grouped['turn_num'] == turn_num]
            if len(turn_data) > 0:
                result_data['turn_num'].append(f"Turn {turn_num}")
                result_data['acc'].append(turn_data['acc'].iloc[0])
                result_data['pass_acc'].append(turn_data['pass_acc'].iloc[0])
        
        return pd.DataFrame(result_data)
    
    def _get_domain_performance_table(self, max_turn_num: int) -> Optional[pd.DataFrame]:
        """Generate domain performance table"""
        if self.report_df is None or len(self.report_df) == 0:
            return None
        
        # Group by domain and turn
        grouped = (
            self.report_df.groupby(['domain', 'turn_num'])[['acc', 'pass_acc']]
            .mean()
            .round(2)
            .reset_index()
        )
        
        # Pivot for acc
        pivot_acc = grouped.pivot(index='domain', columns='turn_num', values='acc')
        pivot_acc.columns = [f"turn{c}_acc" for c in pivot_acc.columns]
        
        # Pivot for pass_acc
        pivot_pass = grouped.pivot(index='domain', columns='turn_num', values='pass_acc')
        pivot_pass.columns = [f"turn{c}_pass" for c in pivot_pass.columns]
        
        # Combine
        result = pd.concat([pivot_pass, pivot_acc], axis=1).reset_index()
        
        return result
    
    def _get_cost_latency_table(self, max_turn_num: int) -> Optional[pd.DataFrame]:
        """Generate cost and latency summary table"""
        if self.report_df is None or len(self.report_df) == 0:
            return None
        
        # Group by turn
        summary = (
            self.report_df.groupby('turn_num')
            .agg({
                'cost': ['sum', 'mean'],
                'latency_ms': ['sum', 'mean']
            })
            .round(4)
            .reset_index()
        )
        
        # Flatten columns
        summary.columns = ['turn_num', 'total_cost', 'avg_cost', 'total_latency_ms', 'avg_latency_ms']
        summary['turn_num'] = summary['turn_num'].apply(lambda x: f"Turn {x}")
        
        return summary

