"""
Message builder for RefineBench evaluation.
Handles message construction for different turns and refinement settings.
"""

from typing import Dict, Any, List, Tuple
from .prompts import (
    INITIAL_QUESTION_PROMPT_TEMPLATE,
    INITIAL_PASSAGES_QUESTION_PROMPT_TEMPLATE,
    CHECKLIST_EVALUATION_TEMPLATE,
    NEXT_TURN_EVALUATION_DEFAULT_TEMPLATE,
    NEXT_TURN_EVALUATION_DEFAULT_TEMPLATE_W_CHECKLIST,
    NEXT_TURN_EVALUATION_TEMPLATE,
    NEXT_TURN_PARTIAL_FEEDBACK_EVALUATION_TEMPLATE,
    NEXT_TURN_EVALUATION_PLAN_AND_SOLVE_TEMPLATE,
    NEXT_TURN_EVALUATION_DEFAULT_CONTINUE_TEMPLATE
)
from .evaluation_utils import convert_question_to_instruction


def get_next_turn_user_prompt(instance: dict, refinement_setting: str, target_turn_num: int = None, unknown_ratio: float = None) -> str:
    """Get user prompt for next turn based on refinement setting"""
    
    if refinement_setting == 'self_refinement':
        return NEXT_TURN_EVALUATION_DEFAULT_TEMPLATE
    
    elif refinement_setting == 'self_refinement_continue':
        return NEXT_TURN_EVALUATION_DEFAULT_CONTINUE_TEMPLATE
    
    elif refinement_setting == 'self_refinement_with_criteria':
        checklist = instance['checklist']
        return NEXT_TURN_EVALUATION_DEFAULT_TEMPLATE_W_CHECKLIST.format(
            checklist='\n- '.join(checklist)
        )
    
    elif refinement_setting == 'self_refinement_plan_and_solve':
        return NEXT_TURN_EVALUATION_PLAN_AND_SOLVE_TEMPLATE
    
    elif refinement_setting == 'guided_refinement':
        prev_result = instance[f'{target_turn_num-1}_evaluation']
        if prev_result is None:
            prev_result = {str(i+1): 'No' for i, _ in enumerate(instance['checklist'])}
        
        feedbacks = []
        for idx, (checklist_idx, decision) in enumerate(prev_result.items()):
            if decision.lower().strip() == 'no':
                feedbacks.append(instance['checklist'][idx])
        
        return NEXT_TURN_EVALUATION_TEMPLATE.format(
            feedbacks='\n'.join(['- {}'.format(convert_question_to_instruction(ele)) 
                                for ele in feedbacks])
        )
    
    elif refinement_setting == 'partial_guided_refinement':
        unknown_feedback_num = int(len(instance['checklist']) * unknown_ratio)
        return NEXT_TURN_PARTIAL_FEEDBACK_EVALUATION_TEMPLATE.format(
            feedbacks='\n'.join(['- {}'.format(convert_question_to_instruction(ele)) 
                                for ele in instance['checklist'][:unknown_feedback_num]])
        )
    
    else:
        raise ValueError('Invalid refinement setting')


class MessageBuilder:
    """Handles message construction for different turns and configurations"""
    
    @staticmethod
    def build_message(
        instance: dict, 
        agent_model_path: str = None, 
        agent_model_name: str = None, 
        turn_num: int = None, 
        refinement_setting: str = None,
        unknown_ratio: float = None
    ) -> Tuple[List[Dict[str, str]], str]:
        """Build messages for a specific turn"""
        if turn_num == 1:
            return MessageBuilder._build_first_turn_messages(instance, agent_model_path=agent_model_path, agent_model_name=agent_model_name)
        else:
            return MessageBuilder._build_subsequent_turn_messages(instance, 
                                                                  agent_model_path=agent_model_path, 
                                                                  agent_model_name=agent_model_name, 
                                                                  turn_num=turn_num, 
                                                                  refinement_setting=refinement_setting,
                                                                  unknown_ratio=unknown_ratio)
    
    @staticmethod
    def _create_user_prompt(instance: dict) -> str:
        """Create user prompt from instance data"""
        prompt_parts = []
        
        passages = instance.get('passages', [])
        if passages:
            prompt_parts.append('\n\n'.join(passages))
        
        materials = instance.get('materials', [])
        if materials:
            prompt_parts.append('\n\n'.join([e['content'] for e in materials]))
        
        question = instance.get('question', "")
        prompt_parts.append(question)
        
        return '\n\n'.join(prompt_parts)
    
    @staticmethod
    def _get_system_message(model_path: str = None) -> List[Dict[str, str]]:
        """Get initial system message based on model type"""
        return [{"role": "system", "content": "You are a helpful assistant."}]
    
    @staticmethod
    def _build_first_turn_messages(instance: dict, agent_model_path: str = None, agent_model_name: str = None) -> Tuple[List[Dict[str, str]], str]:
        """Build messages for the first turn"""
        user_prompt = MessageBuilder._create_user_prompt(instance)
        message = MessageBuilder._get_system_message(agent_model_path)
        
        # Handle special model formats
        if agent_model_name in ['deepseek_r1', 'deepseek_v3_1', 'llama_3_3_70b_it', 'llama_3_1_70b_it', 'llama_3_1_405b_it',
                'llama_4_scout', 'llama_4_maverick'] and 'bedrock-' in agent_model_path:
            message.append({"role": "user", "content": [{"text": user_prompt}]})
        else:
            message.append({"role": "user", "content": user_prompt})
        
        return message, user_prompt
    
    @staticmethod
    def _build_subsequent_turn_messages(
        instance: dict, 
        agent_model_path: str = None, 
        agent_model_name: str = None, 
        turn_num: int = None, 
        refinement_setting: str = None,
        unknown_ratio: float = None,
    ) -> Tuple[List[Dict[str, str]], str]:
        """Build messages for subsequent turns"""
        message = MessageBuilder._get_system_message(agent_model_path)
        
        # Add previous turns
        for prev_turn in range(1, turn_num):
            user_input = instance.get(f"{prev_turn}_input", "")
            assistant_gen = instance.get(f"{prev_turn}_generation", "")
            
            if not user_input:
                raise ValueError(f"Missing user input for turn {prev_turn}")
            
            # Handle special model formats
            if agent_model_name in ['deepseek_r1', 'deepseek_v3_1', 'llama_3_3_70b_it', 'llama_3_1_70b_it', 'llama_3_1_405b_it',
                'llama_4_scout', 'llama_4_maverick'] and 'bedrock-' in agent_model_path:
                message.append({"role": "user", "content": [{"text": user_input}]})
                message.append({"role": "assistant", "content": [{"text": assistant_gen}]})
            else:
                message.append({"role": "user", "content": user_input})
                message.append({"role": "assistant", "content": assistant_gen})
        
        # Add current turn message
        user_prompt = get_next_turn_user_prompt(instance,
                                                refinement_setting, 
                                                target_turn_num=turn_num,
                                                unknown_ratio=unknown_ratio)
        
        # Handle special model formats
        if agent_model_name in ['deepseek_r1', 'deepseek_v3_1', 'llama_3_3_70b_it', 'llama_3_1_70b_it', 'llama_3_1_405b_it',
                'llama_4_scout', 'llama_4_maverick'] and 'bedrock-' in agent_model_path:
            message.append({"role": "user", "content": [{"text": user_prompt}]})
        else:
            message.append({"role": "user", "content": user_prompt})
        
        return message, user_prompt
    
    @staticmethod
    def build_evaluation_message(
        instance: dict, 
        evaluator_model_path: str = None, 
        evaluator_model_name: str = None,
        turn_num: int = None,
    ) -> List[Dict[str, str]]:
        """Build evaluation message"""
        message = MessageBuilder._get_system_message(evaluator_model_path)
        
        # Get the generation to evaluate
        generation = instance.get(f'{turn_num}_generation', '')
        
        # Create evaluation prompt
        checklist = instance.get('checklist', [])
        checklist_text = '\n'.join([f"{i+1}. {item}" for i, item in enumerate(checklist)])
        
        evaluation_prompt = CHECKLIST_EVALUATION_TEMPLATE.format(
            query=instance.get('question', ''),
            model_answer=generation,
            checklist=checklist_text
        )
        
        # Handle special model formats
        if evaluator_model_name in ['deepseek_r1', 'deepseek_v3_1', 'llama_3_3_70b_it', 'llama_3_1_70b_it', 'llama_3_1_405b_it',
                'llama_4_scout', 'llama_4_maverick'] and 'bedrock-' in evaluator_model_path:
            message.append({"role": "user", "content": [{"text": evaluation_prompt}]})
        else:
            message.append({"role": "user", "content": evaluation_prompt})
        
        return message
