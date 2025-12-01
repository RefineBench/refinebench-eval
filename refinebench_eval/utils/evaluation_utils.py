"""
Evaluation utilities for RefineBench.
"""

import re
from typing import Dict, Any, List, Optional


def determine_termination(generation: str, turn_num: int) -> bool:
    """Determine if the generation indicates termination"""
    if turn_num <= 1:
        return False
    
    termination_tokens = ['[TERMINATE]', 'TERMINATE', 'TERMINATION']
    return any(token == generation or token in generation for token in termination_tokens)

def determine_all_checklist_correct(evaluation: Dict[str, str], checklist_num: int) -> bool:
    """Determine if all checklist items are correct"""
    if isinstance(evaluation, str):
        return False
    
    yes_count = sum(decision == 'Yes' for decision in evaluation.values())
    return yes_count == checklist_num


def parse_evaluation_result(output: str, checklist_num: int) -> Optional[Dict[str, str]]:
    """Parse evaluation result from model output"""
    pattern = r'(?:<?Q?(\d+)>?):\s*(Yes|No|Partially)'
    matches = re.findall(pattern, output)
    
    if not matches:
        return None
    
    parsed_dict = {f"{num}": answer for num, answer in matches}
    if len(parsed_dict) != checklist_num:
        return None
    
    return parsed_dict


def convert_question_to_instruction(sentence: str) -> str:
    """Convert question format to instruction format"""
    sentence = sentence.strip()
    sentence = re.sub(r'(?i)Did the response', 'The response should', sentence)
    sentence = re.sub(r'(?i)Does the response', 'The response should', sentence)
    
    if sentence.endswith('?'):
        sentence = sentence[:-1] + '.'
    
    return sentence



# def get_generation_kwargs(model_name: str = None, model_path: str = None, temperature: float = None, top_p: float = None, max_tokens: int = None, reasoning_effort: str = None):

#     generation_kwargs = {
#         "max_tokens": max_tokens,
#         "temperature": temperature,
#         "top_p": top_p,
#         "extra_body": {
#             "usage": {
#                 "include": True,
#             },
#             #"reasoning_effort": reasoning_effort,
#         }
#     }
#     if model_path in [
#         "openrouter/openai/o1-mini",
#         "openrouter/openai/o1",
#         "openrouter/openai/o3-mini",
#         "openrouter/openai/o4-mini"
#     ]:
#         del generation_kwargs['max_tokens']
#         generation_kwargs["max_completion_tokens"] = max_tokens

#     if model_name in OPENAI_REASONING_MODEL_NAMES:
#         generation_kwargs["extra_body"]["reasoning_effort"] = reasoning_effort
#     elif model_name in GOOGLE_REASONING_MODEL_NAMES:
#         generation_kwargs["extra_body"]["reasoning_effort"] = reasoning_effort
#     elif model_name in ANTHROPHIC_THINK_MODEL_NAMES:
#         generation_kwargs["extra_body"]["reasoning_effort"] = reasoning_effort
#     elif model_name in XAI_THINK_MODEL_NAMES:
#         generation_kwargs["extra_body"]["reasoning_effort"] = reasoning_effort
#         # generation_kwargs["extra_body"]["reasoning"] = {
#         #     "enabled": True
#         # }
#     # if model_name in DEEPSEEK_THINK_MODEL_NAMES:
#     #     generation_kwargs["extra_body"]["reasoning_effort"] = reasoning_effort

#     if model_name in QWEN3_NO_THINK_MODEL_NAMES:
#         generation_kwargs["extra_body"]["chat_template_kwargs"] = {
#             "enable_thinking": False
#         }
#         generation_kwargs["extra_body"]["enabled"] = False

#     if model_name in QWEN3_THINK_MODEL_NAMES:
#         generation_kwargs["extra_body"]["chat_template_kwargs"] = {
#             "enable_thinking": True
#         }

#     return generation_kwargs

def get_generation_kwargs(
    model_name: str = None, 
    model_path: str = None, 
    temperature: float = None, 
    top_p: float = None, 
    max_tokens: int = None, 
    reasoning_effort: str = None
) -> Dict[str, Any]:
    """Get generation kwargs for different model types"""
    
    # for openrouter
    # if you use different provider, you need to modify this kwargs correctly
    generation_kwargs = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "extra_body": {
            "usage": {
                "include": True,
            },
        }
    }
    
    # Handle special model configurations
    if model_path in [
        "openrouter/openai/o1-mini",
        "openrouter/openai/o1",
        "openrouter/openai/o3-mini",
        "openrouter/openai/o4-mini"
    ]:
        del generation_kwargs['max_tokens']
        generation_kwargs["max_completion_tokens"] = max_tokens
    
    # Add reasoning effort for reasoning models
    if reasoning_effort and reasoning_effort != "no_reasoning":
        generation_kwargs["extra_body"]["reasoning_effort"] = reasoning_effort
    
    return generation_kwargs
