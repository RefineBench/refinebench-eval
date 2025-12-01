"""
Command-line interface for RefineBench evaluation.
"""

import argparse
import sys
import logging
from refinebench_eval import RefineBenchEvaluator, RefineBenchConfig, ModelConfig, ExperimentalConfig, RefineBenchReporter


def main():
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    parser = argparse.ArgumentParser(
        description="RefineBench Evaluation CLI - Evaluate language models on the RefineBench benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with 3 samples
  refinebench-eval --mode lightweight --n-samples 3

  # Full evaluation with default settings
  refinebench-eval --mode generate --refinement-setting self_refinement
  refinebench-eval --mode evaluate --refinement-setting self_refinement

  # Generate a report from results (shows Acc and Pass@t metrics)
  refinebench-eval --mode report --output-dir ./results --max-turn-num 5

  # Save detailed CSV/TSV reports
  refinebench-eval --mode report --output-dir ./results --save-csv ./csv_reports

  # Custom models
  refinebench-eval --mode generate --agent-model-path "anthropic/claude-3-sonnet-20240229" --evaluator-model-path "openai/gpt-4o"

  # Partial guided refinement
  refinebench-eval --mode generate --refinement-setting partial_guided_refinement --unknown-ratio 0.3

  # Evaluate specific domain (e.g., math problems only)
  refinebench-eval --mode generate --domain math

  # Using shell scripts (recommended for full evaluations)
  ./scripts/run_self_refinement.sh
  ./scripts/run_guided_refinement.sh

For more information, visit: https://github.com/RefineBench/refinebench-eval
        """
    )
    parser.add_argument("--mode", choices=["lightweight", "generate", "evaluate", "report"], default="lightweight",
                       help="Evaluation mode")
    parser.add_argument("--refinement-setting", 
                       choices=["self_refinement", "guided_refinement", "partial_guided_refinement", "self_refinement_with_criteria"],
                       default="self_refinement", help="Refinement setting")
    parser.add_argument("--agent-model", default="gpt-4o-mini", help="Agent model name")
    parser.add_argument("--agent-model-path", default="openai/gpt-4o-mini", help="Agent model path")
    parser.add_argument("--agent-temperature", type=float, default=0.9, help="Agent temperature")
    parser.add_argument("--agent-top-p", type=float, default=1.0, help="Agent top-p")
    parser.add_argument("--agent-max-tokens", type=int, default=10000, help="Agent max tokens")
    parser.add_argument("--agent-reasoning-effort", default="medium", help="Agent reasoning effort")
    parser.add_argument("--evaluator-model", default="gpt-4o-mini", help="Evaluator model name")
    parser.add_argument("--evaluator-model-path", default="openai/gpt-4o-mini", help="Evaluator model path")
    parser.add_argument("--evaluator-temperature", type=float, default=0.0, help="Evaluator temperature")
    parser.add_argument("--evaluator-top-p", type=float, default=1.0, help="Evaluator top-p")
    parser.add_argument("--evaluator-max-tokens", type=int, default=10000, help="Evaluator max tokens")
    parser.add_argument("--evaluator-reasoning-effort", default="no_reasoning", help="Evaluator reasoning effort")
    parser.add_argument("--max-turn-num", type=int, default=3, help="Maximum number of turns")
    parser.add_argument("--n-samples", type=int, default=5, help="Number of samples for lightweight mode")
    parser.add_argument("--output-dir", default="./results", help="Output directory")
    parser.add_argument("--unknown-ratio", type=float, default=0.5, help="Unknown ratio for partial guided refinement")
    parser.add_argument("--domain", choices=["law", "humanities", "chem", "bio", "physics", "other", "economics", "cs", "statistics", "engineering", "math"], 
                       help="Domain to evaluate (e.g., 'math', 'cs', 'bio')")
    parser.add_argument("--debug", action="store_true", help="Debug mode: evaluate only 10 samples")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    parser.add_argument("--export-report", help="Export report to JSON file (for report mode)")
    parser.add_argument("--save-csv", help="Save detailed CSV/TSV reports to directory (for report mode)")
    parser.add_argument("--show-domains", action="store_true", default=True, help="Show domain-level statistics in report")
    
    args = parser.parse_args()
    
    # Adjust logging level based on verbose flag
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Handle report mode separately (doesn't need full config)
    if args.mode == "report":
        print(f"📊 Generating report from: {args.output_dir}")
        reporter = RefineBenchReporter(args.output_dir)
        reporter.load_results(refinement_setting=args.refinement_setting if args.refinement_setting != "self_refinement" else None, max_turn_num=args.max_turn_num)
        stats = reporter.calculate_statistics(max_turn_num=args.max_turn_num)
        reporter.print_report(stats=stats, max_turn_num=args.max_turn_num, show_domains=args.show_domains)
        
        if args.export_report:
            reporter.export_report(args.export_report, stats=stats, max_turn_num=args.max_turn_num)
        
        if args.save_csv:
            reporter.save_csv_reports(args.save_csv, max_turn_num=args.max_turn_num)
        
        return
    
    # Create configuration
    config = RefineBenchConfig(
        agent=ModelConfig(
            model_name=args.agent_model,
            model_path=args.agent_model_path,
            temperature=args.agent_temperature,
            top_p=args.agent_top_p,
            max_tokens=args.agent_max_tokens,
            reasoning_effort=args.agent_reasoning_effort
        ),
        evaluator=ModelConfig(
            model_name=args.evaluator_model,
            model_path=args.evaluator_model_path,
            temperature=args.evaluator_temperature,
            top_p=args.evaluator_top_p,
            max_tokens=args.evaluator_max_tokens,
            reasoning_effort=args.evaluator_reasoning_effort
        ),
        experimental_setup=ExperimentalConfig(
            refinement_setting=args.refinement_setting,
            max_turn_num=args.max_turn_num,
            max_workers=1,
            seed=0,
            debug=args.debug,
            use_cache=False,
            unknown_ratio=args.unknown_ratio,
            run_domain=args.domain is not None,
            domain=args.domain,
            mode=args.mode
        )
    )
    
    # Create evaluator
    evaluator = RefineBenchEvaluator(config)
    
    if args.mode == "lightweight":
        print(f"Running lightweight evaluation with {args.n_samples} samples...")
        results = evaluator.run_lightweight_evaluation(n_samples=args.n_samples, max_turn_num=args.max_turn_num)
        
        print(f"\n✅ Evaluation completed! Processed {len(results)} samples.\n")
        
        # Generate a simple summary report with Acc and Pass@t
        print("="*100)
        print("📊 LIGHTWEIGHT EVALUATION SUMMARY")
        print("="*100)
        
        for turn_num in range(1, args.max_turn_num + 1):
            correct_items = 0
            total_items = 0
            perfect_samples = 0
            evaluated_samples = 0
            
            for result in results:
                eval_key = f'{turn_num}_evaluation'
                if eval_key in result and isinstance(result[eval_key], dict):
                    evaluated_samples += 1
                    checklist_items = len(result[eval_key])
                    correct_in_sample = 0
                    
                    for item_result in result[eval_key].values():
                        total_items += 1
                        if item_result == 'Yes':
                            correct_items += 1
                            correct_in_sample += 1
                    
                    # Check if all items are correct (pass@t)
                    if correct_in_sample == checklist_items:
                        perfect_samples += 1
            
            if total_items > 0:
                acc = (correct_items / total_items) * 100
                pass_acc = (perfect_samples / evaluated_samples * 100) if evaluated_samples > 0 else 0
                print(f"Turn {turn_num}: Acc={acc:>6.2f}%, Pass@t={pass_acc:>6.2f}% ({correct_items}/{total_items} items, {perfect_samples}/{evaluated_samples} perfect)")
        
        print("="*100 + "\n")
    
    elif args.mode == "generate":

        print(f"Running generation phase...")
        evaluator.run_generation_phase(output_dir=args.output_dir, max_turn_num=args.max_turn_num)
        print(f"Generation phase completed! Results saved to {args.output_dir}")
    
    elif args.mode == "evaluate":
        print(f"Running evaluation phase...")
        evaluator.run_evaluation_phase(output_dir=args.output_dir, max_turn_num=args.max_turn_num)
        print(f"Evaluation phase completed! Results saved to {args.output_dir}")
    
    else:
        raise ValueError(f"Invalid mode: {args.mode}")
    
    if args.mode != "lightweight":
        print(f"Evaluation completed! Results saved to {args.output_dir}")

if __name__ == "__main__":
    main()
