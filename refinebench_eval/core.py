"""
Core RefineBench evaluation engine.
Handles the main evaluation logic for different refinement settings.
"""

import os
import json
import logging
import concurrent.futures
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from tqdm import tqdm

from .config import RefineBenchConfig
from .dataset import RefineBenchDataset
from .engines.factory import create_llm_engine
from .utils.message_builder import MessageBuilder
from .utils.evaluation_utils import (
    determine_termination,
    determine_all_checklist_correct,
    parse_evaluation_result,
    get_generation_kwargs
)
from .utils.file_utils import load_json, dump_json

logger = logging.getLogger(__name__)


class RefineBenchEvaluator:
    """Main evaluation engine for RefineBench"""
    
    def __init__(self, config: RefineBenchConfig):
        """
        Initialize RefineBench evaluator.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.config.validate()
        self.output_dir = None  # Will be set in run methods
        
        # Initialize engines
        self.agent_engine = create_llm_engine(
            model_path=config.agent.model_path,
            model_name=config.agent.model_name,
            use_cache=config.experimental_setup.use_cache,
            config=config
        )
        
        self.evaluator_engine = create_llm_engine(
            model_path=config.evaluator.model_path,
            model_name=config.evaluator.model_name,
            use_cache=config.experimental_setup.use_cache,
            config=config
        )
        
        # Initialize dataset
        self.dataset = RefineBenchDataset()
        
        # Results storage
        self.results = {}
    
    def _get_output_dir(self, base_output_dir: str, turn_num: int) -> str:
        """
        Generate output directory path based on configuration, similar to dev version.
        
        Args:
            base_output_dir: Base output directory
            turn_num: Turn number
            
        Returns:
            Full output directory path
        """
        refinement_setting = self.config.experimental_setup.refinement_setting
        if refinement_setting == 'partial_guided_refinement':
            refinement_setting = f'{refinement_setting}_{self.config.experimental_setup.unknown_ratio}'

        output_dir = os.path.join(
            base_output_dir,
            refinement_setting,
            str(self.config.experimental_setup.seed),
            f'{self.config.evaluator.model_name}_{self.config.evaluator.reasoning_effort}',
            f'{self.config.evaluator.temperature}_{self.config.evaluator.top_p}',
            f'{self.config.evaluator.max_tokens}',
            f'{self.config.agent.model_name}_{self.config.agent.reasoning_effort}',
            f'{self.config.agent.temperature}_{self.config.agent.top_p}',
            f'{self.config.agent.max_tokens}',
            f'turn_{turn_num}',
        )
        
        if self.config.experimental_setup.debug:
            output_dir = os.path.join(output_dir, 'debug')
        
        os.makedirs(output_dir, exist_ok=True)
        
        return output_dir
    
    def generate_single_instance(self, instance: Dict[str, Any], turn_num: int, output_dir: str) -> Dict[str, Any]:
        """
        Generate response for a single instance for a specific turn.
        
        Args:
            instance: The instance to generate response for
            turn_num: Turn number (1-based)
            output_dir: Output directory to save results
            
        Returns:
            Updated instance with generation results
        """
        # Generate response
        generation_result = self._generate_response(instance, turn_num)
        instance.update(generation_result)
        
        # Save result immediately
        self._save_result(instance, output_dir)
        
        return instance
    
    def evaluate_single_instance(self, instance: Dict[str, Any], turn_num: int, output_dir: str) -> Dict[str, Any]:
        """
        Evaluate a single instance for a specific turn.
        
        Args:
            instance: The instance to evaluate
            turn_num: Turn number (1-based)
            output_dir: Output directory to save results
            
        Returns:
            Updated instance with evaluation results
        """
        # Evaluate response
        evaluation_result = self._evaluate_response(instance, turn_num)
        instance.update(evaluation_result)
        
        # Save result immediately
        self._save_result(instance, output_dir)
    
    def _generate_response(self, instance: Dict[str, Any], turn_num: int) -> Dict[str, Any]:
        """Generate response for a given turn"""
        refinement_setting = self.config.experimental_setup.refinement_setting
        
        # Check for early termination
        if turn_num > 1:
            if refinement_setting in ['self_refinement', 'self_refinement_with_criteria']:
                if instance.get(f'{turn_num-1}_evaluation') == 'TERMINATION':
                    return self._create_termination_result(turn_num)
            elif refinement_setting == 'guided_refinement':
                if determine_all_checklist_correct(
                    instance[f'{turn_num-1}_evaluation'], 
                    checklist_num=len(instance['checklist'])
                ):
                    return self._create_guided_refinement_finish_result(turn_num)
            elif refinement_setting == 'partial_guided_refinement':
                if determine_all_checklist_correct(
                    instance[f'{turn_num-1}_evaluation'], 
                    checklist_num=len(instance['checklist'])
                ):
                    return self._create_partial_guided_refinement_finish_result(turn_num)
        
        # Build message
        message, user_prompt = MessageBuilder.build_message(
            instance,
            agent_model_path=self.config.agent.model_path,
            agent_model_name=self.config.agent.model_name,
            turn_num=turn_num,
            refinement_setting=refinement_setting,
            unknown_ratio=self.config.experimental_setup.unknown_ratio
        )
        
        # Generate response
        generation_kwargs = get_generation_kwargs(
            model_name=self.config.agent.model_name,
            model_path=self.config.agent.model_path,
            temperature=self.config.agent.temperature,
            top_p=self.config.agent.top_p,
            max_tokens=self.config.agent.max_tokens,
            reasoning_effort=self.config.agent.reasoning_effort,
        )
        
        try:
            response = self.agent_engine.generate(message, **generation_kwargs)
            
            return {
                f'{turn_num}_generation': response.get('output', ''),
                f'{turn_num}_reasoning_output': response.get('reasoning_output', ''),
                f'{turn_num}_total_tokens': response.get('total_tokens', 0),
                f'{turn_num}_prompt_tokens': response.get('prompt_tokens', 0),
                f'{turn_num}_completion_tokens': response.get('completion_tokens', 0),
                f'{turn_num}_reasoning_tokens': response.get('reasoning_tokens', 0),
                f'{turn_num}_latency_ms': response.get('latency_ms', 0),
                f'{turn_num}_cost': response.get('cost', 0),
                f'{turn_num}_input': user_prompt,
                f'{turn_num}_messages': message,
            }
        except Exception as e:
            logger.error(f"Error generating response for instance {instance['index']}: {str(e)}")
            return self._create_error_result(turn_num, str(e))
    
    def _evaluate_response(self, instance: Dict[str, Any], turn_num: int) -> Dict[str, Any]:
        """Evaluate response for a given turn"""
        refinement_setting = self.config.experimental_setup.refinement_setting
        
        # Check for early termination
        if refinement_setting in ['self_refinement', 'self_refinement_with_criteria']:
            termination = determine_termination(instance[f'{turn_num}_generation'], turn_num)
            if termination:
                return self._create_termination_evaluation_result(turn_num)
        elif refinement_setting == 'guided_refinement':
            if instance[f'{turn_num}_generation'] == 'GUIDED_REFINEMENT_FINISH':
                return self._create_all_correct_evaluation_result(instance, turn_num)
        elif refinement_setting == 'partial_guided_refinement':
            if instance[f'{turn_num}_generation'] == 'PARTIAL_GUIDED_REFINEMENT_FINISH':
                return self._create_all_correct_evaluation_result(instance, turn_num)
        
        # Build evaluation message
        message = MessageBuilder.build_evaluation_message(
            instance,
            evaluator_model_path=self.config.evaluator.model_path,
            evaluator_model_name=self.config.evaluator.model_name,
            turn_num=turn_num,
        )
        
        # Generate evaluation
        generation_kwargs = get_generation_kwargs(
            model_name=self.config.evaluator.model_name,
            model_path=self.config.evaluator.model_path,
            temperature=self.config.evaluator.temperature,
            top_p=self.config.evaluator.top_p,
            max_tokens=self.config.evaluator.max_tokens,
            reasoning_effort=self.config.evaluator.reasoning_effort,
        )
        
        try:
            response = self.evaluator_engine.generate(message, **generation_kwargs)
            
            # Parse evaluation result
            parsed_evaluation = parse_evaluation_result(
                response.get('output', ''), 
                len(instance['checklist'])
            )
            if parsed_evaluation is None:
                parsed_evaluation = {str(i+1): 'No' for i, _ in enumerate(instance['checklist'])}
            
            return {
                f'{turn_num}_evaluation': parsed_evaluation,
                f'{turn_num}_evaluation_reasoning_output': response.get('reasoning_output', ''),
                f'{turn_num}_eval_total_tokens': response.get('total_tokens', 0),
                f'{turn_num}_eval_prompt_tokens': response.get('prompt_tokens', 0),
                f'{turn_num}_eval_completion_tokens': response.get('completion_tokens', 0),
                f'{turn_num}_eval_reasoning_tokens': response.get('reasoning_tokens', 0),
                f'{turn_num}_eval_latency_ms': response.get('latency_ms', 0),
                f'{turn_num}_eval_cost': response.get('cost', 0),
            }
        except Exception as e:
            logger.error(f"Error evaluating instance {instance['index']}: {str(e)}")
            return self._create_error_evaluation_result(instance, turn_num, str(e))
    
    def _create_termination_result(self, turn_num: int) -> Dict[str, Any]:
        """Create termination result for generation"""
        return {
            f'{turn_num}_generation': "TERMINATION",
            f'{turn_num}_reasoning_output': '',
            f'{turn_num}_total_tokens': 0,
            f'{turn_num}_prompt_tokens': 0,
            f'{turn_num}_completion_tokens': 0,
            f'{turn_num}_reasoning_tokens': 0,
            f'{turn_num}_latency_ms': 0,
            f'{turn_num}_cost': 0,
            f'{turn_num}_input': '',
            f'{turn_num}_messages': {},
        }
    
    def _create_guided_refinement_finish_result(self, turn_num: int) -> Dict[str, Any]:
        """Create guided refinement finish result"""
        return {
            f'{turn_num}_generation': "GUIDED_REFINEMENT_FINISH",
            f'{turn_num}_reasoning_output': '',
            f'{turn_num}_total_tokens': 0,
            f'{turn_num}_prompt_tokens': 0,
            f'{turn_num}_completion_tokens': 0,
            f'{turn_num}_reasoning_tokens': 0,
            f'{turn_num}_latency_ms': 0,
            f'{turn_num}_cost': 0,
            f'{turn_num}_input': '',
            f'{turn_num}_messages': {},
        }
    
    def _create_partial_guided_refinement_finish_result(self, turn_num: int) -> Dict[str, Any]:
        """Create partial guided refinement finish result"""
        return {
            f'{turn_num}_generation': "PARTIAL_GUIDED_REFINEMENT_FINISH",
            f'{turn_num}_reasoning_output': '',
            f'{turn_num}_total_tokens': 0,
            f'{turn_num}_prompt_tokens': 0,
            f'{turn_num}_completion_tokens': 0,
            f'{turn_num}_reasoning_tokens': 0,
            f'{turn_num}_latency_ms': 0,
            f'{turn_num}_cost': 0,
            f'{turn_num}_input': '',
            f'{turn_num}_messages': {},
        }
    
    def _create_termination_evaluation_result(self, turn_num: int) -> Dict[str, Any]:
        """Create termination evaluation result"""
        return {
            f'{turn_num}_evaluation': "TERMINATION",
            f'{turn_num}_evaluation_reasoning_output': '',
            f'{turn_num}_eval_total_tokens': 0,
            f'{turn_num}_eval_prompt_tokens': 0,
            f'{turn_num}_eval_completion_tokens': 0,
            f'{turn_num}_eval_reasoning_tokens': 0,
            f'{turn_num}_eval_latency_ms': 0,
            f'{turn_num}_eval_cost': 0,
        }
    
    def _create_all_correct_evaluation_result(self, instance: Dict[str, Any], turn_num: int) -> Dict[str, Any]:
        """Create all correct evaluation result"""
        return {
            f'{turn_num}_evaluation': {str(chk_idx+1): 'Yes' for chk_idx, check in enumerate(instance['checklist'])},
            f'{turn_num}_evaluation_reasoning_output': '',
            f'{turn_num}_eval_total_tokens': 0,
            f'{turn_num}_eval_prompt_tokens': 0,
            f'{turn_num}_eval_completion_tokens': 0,
            f'{turn_num}_eval_reasoning_tokens': 0,
            f'{turn_num}_eval_latency_ms': 0,
            f'{turn_num}_eval_cost': 0,
        }
    
    def _create_error_result(self, turn_num: int, error_msg: str) -> Dict[str, Any]:
        """Create error result for generation"""
        return {
            f'{turn_num}_generation': f"ERROR: {error_msg}",
            f'{turn_num}_reasoning_output': '',
            f'{turn_num}_total_tokens': 0,
            f'{turn_num}_prompt_tokens': 0,
            f'{turn_num}_completion_tokens': 0,
            f'{turn_num}_reasoning_tokens': 0,
            f'{turn_num}_latency_ms': 0,
            f'{turn_num}_cost': 0,
            f'{turn_num}_input': '',
            f'{turn_num}_messages': {},
        }
    
    def _create_error_evaluation_result(self, instance: Dict[str, Any], turn_num: int, error_msg: str) -> Dict[str, Any]:
        """Create error evaluation result"""
        return {
            f'{turn_num}_evaluation': {str(i+1): 'No' for i, _ in enumerate(instance['checklist'])},
            f'{turn_num}_evaluation_reasoning_output': f"ERROR: {error_msg}",
            f'{turn_num}_eval_total_tokens': 0,
            f'{turn_num}_eval_prompt_tokens': 0,
            f'{turn_num}_eval_completion_tokens': 0,
            f'{turn_num}_eval_reasoning_tokens': 0,
            f'{turn_num}_eval_latency_ms': 0,
            f'{turn_num}_eval_cost': 0,
        }
    
    def run_generation_phase(self, output_dir: str, max_turn_num: Optional[int] = None) -> None:
        """
        Run generation phase only across the entire dataset.
        
        Args:
            output_dir: Directory to save results
            max_turn_num: Maximum number of turns (defaults to config value)
        """
        self.output_dir = output_dir
        if max_turn_num is None:
            max_turn_num = self.config.experimental_setup.max_turn_num
        
        # Get dataset indices
        data_indices = self.dataset.get_data_index_list()
        
        if self.config.experimental_setup.run_domain and self.config.experimental_setup.domain:
            data_indices = self.dataset.filter_by_domain(self.config.experimental_setup.domain)
        
        if self.config.experimental_setup.debug:
            data_indices = data_indices[:2]
        
        logger.info(f"Running generation phase for {len(data_indices)} instances")
        
        # Run generation for each turn
        for turn_num in range(1, max_turn_num + 1):
            logger.info(f"Generating turn {turn_num}")
            
            # Get turn-specific output directory
            turn_output_dir = self._get_output_dir(output_dir, turn_num)
            logger.info(f"Output directory for turn {turn_num}: {turn_output_dir}")
            
            # Load instances for this turn
            instances = self._load_instances_for_turn(data_indices, turn_num, output_dir)
            
            if not instances:
                logger.info(f"No instances to process for turn {turn_num}")
                continue
            
            # Generate responses for all instances
            if self.config.experimental_setup.max_workers > 1:
                self._process_instances_parallel_generate(instances, turn_num, turn_output_dir)
            else:
                self._process_instances_sequential_generate(instances, turn_num, turn_output_dir)
    
    def run_evaluation_phase(self, output_dir: str, max_turn_num: Optional[int] = None) -> None:
        """
        Run evaluation phase only across the entire dataset.
        
        Args:
            output_dir: Directory to save results
            max_turn_num: Maximum number of turns (defaults to config value)
        """
        self.output_dir = output_dir
        if max_turn_num is None:
            max_turn_num = self.config.experimental_setup.max_turn_num
        
        # Get dataset indices
        data_indices = self.dataset.get_data_index_list()
        
        if self.config.experimental_setup.run_domain and self.config.experimental_setup.domain:
            data_indices = self.dataset.filter_by_domain(self.config.experimental_setup.domain)
        
        if self.config.experimental_setup.debug:
            data_indices = data_indices[:2]
        
        logger.info(f"Running evaluation phase for {len(data_indices)} instances")
        
        # Run evaluation for each turn
        for turn_num in range(1, max_turn_num + 1):
            logger.info(f"Evaluating turn {turn_num}")
            
            # Get turn-specific output directory
            turn_output_dir = self._get_output_dir(output_dir, turn_num)
            logger.info(f"Output directory for turn {turn_num}: {turn_output_dir}")
            
            # Load instances for this turn
            instances = self._load_instances_for_turn(data_indices, turn_num, output_dir)
            
            if not instances:
                logger.warning(f"No instances with generation results found for turn {turn_num}")
                logger.warning("All instances need to be generated first before evaluation can proceed")
                continue
            
            # Evaluate responses for all instances
            if self.config.experimental_setup.max_workers > 1:
                self._process_instances_parallel_evaluate(instances, turn_num, turn_output_dir)
            else:
                self._process_instances_sequential_evaluate(instances, turn_num, turn_output_dir)
    
    def run_lightweight_evaluation(self, n_samples: int = 5, max_turn_num: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Run lightweight evaluation on a small number of samples.
        Each sample is run through all turns before moving to the next sample.
        
        Args:
            n_samples: Number of samples to evaluate
            max_turn_num: Maximum number of turns (defaults to config value)
            
        Returns:
            List of evaluated instances
        """
        if max_turn_num is None:
            max_turn_num = self.config.experimental_setup.max_turn_num
        
        # Get sample instances
        if self.config.experimental_setup.debug:
            instances = self.dataset.get_sample_instances(min(n_samples, 2))
        else:
            instances = self.dataset.get_sample_instances(n_samples)
        
        logger.info(f"Running lightweight evaluation for {len(instances)} samples")
        
        results = []
        for i, instance in enumerate(instances):
            logger.info(f"Processing sample {i+1}/{len(instances)}")
            
            # Run all turns for this instance
            for turn_num in range(1, max_turn_num + 1):
                logger.info(f"  Turn {turn_num}")
                instance = self.evaluate_single_instance(instance, turn_num, "./results")
            
            results.append(instance)
        
        return results
    
    def _load_instances_for_turn(self, data_indices: List[str], turn_num: int, base_output_dir: str = None) -> List[Dict[str, Any]]:
        """
        Load instances for a specific turn, following the original prepare_dataset logic.
        Skips already processed data and loads only those that need processing.
        """
        eval_data_to_process = []
        refinement_setting = self.config.experimental_setup.refinement_setting
        
        # Handle partial_guided_refinement with unknown_ratio
        if refinement_setting == 'partial_guided_refinement':
            refinement_setting = f'{refinement_setting}_{self.config.experimental_setup.unknown_ratio}'
        
        for index in data_indices:
            # Determine data paths based on turn number and mode
            data_path, execute_data_path = self._get_data_paths(index, turn_num, refinement_setting, base_output_dir)
            
            # Check if data already exists and should be skipped
            if self._should_skip_processing(data_path, turn_num):
                continue
            
            if execute_data_path == "":
                # first turn of self_refinement, load from dataset
                data = self.dataset[index]
            else:
                data = load_json(execute_data_path)
            
            eval_data_to_process.append(data)
            logger.info(f"Processing {index}: not processed yet")
        
        logger.info(f"Processing {len(eval_data_to_process)} test cases...")
        return eval_data_to_process
    
    def _build_data_path(self, turn_num: int, refinement_setting: str = None, debug: bool = False) -> str:
        """Helper to build the data path for a given turn and debug flag."""
        base_parts = [
            self.output_dir if self.output_dir else "./results",
            refinement_setting,
            str(self.config.experimental_setup.seed),
            f'{self.config.evaluator.model_name}_{self.config.evaluator.reasoning_effort}',
            f'{self.config.evaluator.temperature}_{self.config.evaluator.top_p}',
            f'{self.config.evaluator.max_tokens}',
            f'{self.config.agent.model_name}_{self.config.agent.reasoning_effort}',
            f'{self.config.agent.temperature}_{self.config.agent.top_p}',
            f'{self.config.agent.max_tokens}',
            f'turn_{turn_num}',
        ]
        if debug:
            base_parts.append('debug')
        return os.path.join(*base_parts)
    
    def _get_data_paths(self, index: str, turn_num: int, refinement_setting: str, base_output_dir: str = None) -> tuple[str, str]:
        """
        Retrieve the `data_path` and `execute_data_path` for a given sample based on the turn number and mode.

        - **data_path**: Indicates whether the current sample has already been processed. 
        If the corresponding file exists, the sample can be skipped.
        - **execute_data_path**: Specifies the path to the data that should be processed
        (e.g., for generation or evaluation). If `data_path` does not exist, the sample
        must be executed using this path. For example, if `turn_num=2` and the result for
        turn 2 does not exist but the result for turn 1 does, the turn 2 path becomes
        the `execute_data_path`.

        Args:
            index (str): The sample identifier.
            turn_num (int): The current refinement turn number.
            refinement_setting (str): The refinement configuration to apply.
            base_output_dir (str, optional): Optional override for the output directory.

        Returns:
            tuple[str, str]: A pair `(data_path, execute_data_path)`.
        """

        debug = self.config.experimental_setup.debug
        
        if turn_num == 1:
            # Determine which refinement setting to use for turn 1
            if self.config.experimental_setup.refinement_setting in ['guided_refinement', 'self_refinement_with_criteria', 'partial_guided_refinement']:
                data_dir = self._build_data_path(turn_num, refinement_setting="self_refinement", debug=debug)
            elif self.config.experimental_setup.refinement_setting in ['self_refinement']:
                data_dir = self._build_data_path(turn_num, refinement_setting=refinement_setting, debug=debug)
            
            data_path = os.path.join(data_dir, f'{index}.json')
            
            if self.config.experimental_setup.mode == "generate":
                if self.config.experimental_setup.refinement_setting in ['guided_refinement', 'self_refinement_with_criteria', 'partial_guided_refinement']:
                    execute_data_path = os.path.join(self._build_data_path(turn_num, refinement_setting="self_refinement", debug=debug), f'{index}.json')
                elif self.config.experimental_setup.refinement_setting in ['self_refinement']:
                    execute_data_path = "" #os.path.join(data_dir, f'{index}.json')
            elif self.config.experimental_setup.mode == "evaluate":
                if self.config.experimental_setup.refinement_setting in ['guided_refinement', 'self_refinement_with_criteria', 'partial_guided_refinement']:
                    execute_data_path = os.path.join(self._build_data_path(turn_num, refinement_setting="self_refinement", debug=debug), f'{index}.json')
                elif self.config.experimental_setup.refinement_setting in ['self_refinement']:
                    execute_data_path = os.path.join(self._build_data_path(turn_num, refinement_setting=refinement_setting, debug=debug), f'{index}.json')
            else:
                raise ValueError(f"Invalid run mode: {self.config.experimental_setup.mode}")
        else:
            # For turns > 1
            data_dir = self._build_data_path(turn_num, refinement_setting=refinement_setting, debug=debug)
            data_path = os.path.join(data_dir, f'{index}.json')
            
            if self.config.experimental_setup.mode == "generate":
                if self.config.experimental_setup.refinement_setting in ['guided_refinement', 'self_refinement_with_criteria', 'partial_guided_refinement']:
                    if turn_num == 2:
                        execute_data_path = os.path.join(self._build_data_path(turn_num - 1, refinement_setting='self_refinement', debug=debug), f'{index}.json')
                    else:
                        execute_data_path = os.path.join(self._build_data_path(turn_num - 1, refinement_setting=refinement_setting, debug=debug), f'{index}.json')
                elif self.config.experimental_setup.refinement_setting in ['self_refinement']:
                    execute_data_path = os.path.join(self._build_data_path(turn_num - 1, refinement_setting=refinement_setting, debug=debug), f'{index}.json')
            elif self.config.experimental_setup.mode == "evaluate":
                execute_data_path = os.path.join(self._build_data_path(turn_num, refinement_setting=refinement_setting, debug=debug), f'{index}.json')
            else:
                raise ValueError(f"Invalid run mode: {self.config.experimental_setup.mode}")
        
        return data_path, execute_data_path
    
    def _should_skip_processing(self, data_path: str, turn_num: int) -> bool:
        """Check if data should be skipped based on existing results."""
        if not os.path.exists(data_path):
            return False
        
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                check_data = json.load(f)
            
            if self.config.experimental_setup.mode == "generate":
                if f'{turn_num}_generation' in check_data.keys() and check_data[f'{turn_num}_generation'] is not None:
                    return True
            elif self.config.experimental_setup.mode == "evaluate":
                if (f'{turn_num}_evaluation' in check_data.keys() and check_data[f'{turn_num}_evaluation'] is not None and 
                    f'{turn_num}_generation' in check_data.keys() and check_data[f'{turn_num}_generation'] is not None):
                    return True
                
                if f"{turn_num}_generation" not in check_data:
                    logger.error(f"Need to generate first: {os.path.basename(data_path)}")
                    raise ValueError("Generation required before evaluation")
            
        except Exception as e:
            logger.warning(f"Error checking existing data: {e}")
            return False
        
        return False
    
    # def _load_data_for_processing(self, execute_data_path: str, turn_num: int) -> Optional[Dict[str, Any]]:
    #     """Load data from the execute_data_path for processing."""
    #     try:
    #         if not os.path.exists(execute_data_path):
    #             logger.error(f"Execute data path not found: {execute_data_path}")
    #             return None
            
    #         with open(execute_data_path, 'r', encoding='utf-8') as f:
    #             data = json.load(f)
            
    #         # For turns > 1, add previous generation as context
    #         if turn_num > 1:
    #             prev_turn_key = f"{turn_num - 1}_generation"
    #             if prev_turn_key in data:
    #                 data["previous_generation"] = data[prev_turn_key]
    #                 data["previous_evaluation"] = data.get(f"{turn_num - 1}_evaluation", {})
            
    #         return data
            
    #     except Exception as e:
    #         logger.error(f"Error loading data from {execute_data_path}: {e}")
    #         return None
    
    
    def _process_instances_parallel_generate(self, instances: List[Dict[str, Any]], turn_num: int, output_dir: str) -> None:
        """Process instances in parallel for generation"""
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.experimental_setup.max_workers) as executor:
            futures = [
                executor.submit(self.generate_single_instance, instance, turn_num, output_dir)
                for instance in instances
            ]
            
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=f"Generating turn {turn_num}"):
                future.result()  # Just wait for completion, result is already saved
    
    def _process_instances_sequential_generate(self, instances: List[Dict[str, Any]], turn_num: int, output_dir: str) -> None:
        """Process instances sequentially for generation"""
        for instance in tqdm(instances, desc=f"Generating turn {turn_num}"):
            self.generate_single_instance(instance, turn_num, output_dir)  # Result is already saved
    
    def _process_instances_parallel_evaluate(self, instances: List[Dict[str, Any]], turn_num: int, output_dir: str) -> None:
        """Process instances in parallel for evaluation"""
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.experimental_setup.max_workers) as executor:
            futures = [
                executor.submit(self.evaluate_single_instance, instance, turn_num, output_dir)
                for instance in instances
            ]
            
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=f"Evaluating turn {turn_num}"):
                future.result()  # Just wait for completion, result is already saved
    
    def _process_instances_sequential_evaluate(self, instances: List[Dict[str, Any]], turn_num: int, output_dir: str) -> None:
        """Process instances sequentially for evaluation"""
        for instance in tqdm(instances, desc=f"Evaluating turn {turn_num}"):
            self.evaluate_single_instance(instance, turn_num, output_dir)  # Result is already saved
    
    def _save_result(self, result: Dict[str, Any], output_dir: str) -> None:
        """Save result to file"""
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{result['index']}.json")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
