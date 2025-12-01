#!/bin/bash
# RefineBench Self-Refinement with Criteria Evaluation Script
# This script runs turn-level evaluation for self-refinement with criteria setting

export CUDA_VISIBLE_DEVICES='0'
export HYDRA_FULL_ERROR=1

# Model configurations
AGENT_MODEL_PATH="openrouter/meta-llama/llama-4-scout" #"openrouter/openai/gpt-4o-mini"
AGENT_MODEL_NAME="llama_4_scout" #"gpt_4o_mini"
EVALUATOR_MODEL_PATH="openrouter/openai/gpt-4o-mini"
EVALUATOR_MODEL_NAME="gpt_4o_mini"

# Generation parameters
AGENT_TEMPERATURE=0.9
AGENT_TOP_P=1.0
AGENT_MAX_TOKENS=10000
AGENT_REASONING_EFFORT="no_reasoning"

EVALUATOR_TEMPERATURE=0.0
EVALUATOR_TOP_P=1.0
EVALUATOR_MAX_TOKENS=10000
EVALUATOR_REASONING_EFFORT="no_reasoning"

# Experimental setup
MAX_TURN_NUM=2
REFINEMENT_SETTING="self_refinement_with_criteria"
MAX_WORKERS=1
OUTPUT_DIR="./results"

echo "========================================"
echo "RefineBench Self-Refinement with Criteria Evaluation"
echo "========================================"
echo "Agent Model: ${AGENT_MODEL_NAME} (${AGENT_MODEL_PATH})"
echo "Evaluator Model: ${EVALUATOR_MODEL_NAME} (${EVALUATOR_MODEL_PATH})"
echo "Refinement Setting: ${REFINEMENT_SETTING}"
echo "Max Turn Num: ${MAX_TURN_NUM}"
echo "Output Directory: ${OUTPUT_DIR}"
echo "========================================"

# Phase 1: Generate responses
echo "Phase 1: Generating responses..."
refinebench-eval \
    --mode generate \
    --refinement-setting "${REFINEMENT_SETTING}" \
    --agent-model "${AGENT_MODEL_NAME}" \
    --agent-model-path "${AGENT_MODEL_PATH}" \
    --agent-temperature "${AGENT_TEMPERATURE}" \
    --agent-top-p "${AGENT_TOP_P}" \
    --agent-max-tokens "${AGENT_MAX_TOKENS}" \
    --agent-reasoning-effort "${AGENT_REASONING_EFFORT}" \
    --evaluator-model "${EVALUATOR_MODEL_NAME}" \
    --evaluator-model-path "${EVALUATOR_MODEL_PATH}" \
    --evaluator-temperature "${EVALUATOR_TEMPERATURE}" \
    --evaluator-top-p "${EVALUATOR_TOP_P}" \
    --evaluator-max-tokens "${EVALUATOR_MAX_TOKENS}" \
    --evaluator-reasoning-effort "${EVALUATOR_REASONING_EFFORT}" \
    --max-turn-num "${MAX_TURN_NUM}" \
    --output-dir "${OUTPUT_DIR}" \
    --domain "bio" \
    --verbose \
    --debug

echo "Phase 1 completed!"

# Phase 2: Evaluate responses
echo "Phase 2: Evaluating responses..."
refinebench-eval \
    --mode evaluate \
    --refinement-setting "${REFINEMENT_SETTING}" \
    --agent-model "${AGENT_MODEL_NAME}" \
    --agent-model-path "${AGENT_MODEL_PATH}" \
    --agent-temperature "${AGENT_TEMPERATURE}" \
    --agent-top-p "${AGENT_TOP_P}" \
    --agent-max-tokens "${AGENT_MAX_TOKENS}" \
    --agent-reasoning-effort "${AGENT_REASONING_EFFORT}" \
    --evaluator-model "${EVALUATOR_MODEL_NAME}" \
    --evaluator-model-path "${EVALUATOR_MODEL_PATH}" \
    --evaluator-temperature "${EVALUATOR_TEMPERATURE}" \
    --evaluator-top-p "${EVALUATOR_TOP_P}" \
    --evaluator-max-tokens "${EVALUATOR_MAX_TOKENS}" \
    --evaluator-reasoning-effort "${EVALUATOR_REASONING_EFFORT}" \
    --max-turn-num "${MAX_TURN_NUM}" \
    --output-dir "${OUTPUT_DIR}" \
    --domain "bio" \
    --verbose \
    --debug

echo "Phase 2 completed!"

echo "========================================"
echo "Self-refinement with criteria evaluation completed!"
echo "========================================"
