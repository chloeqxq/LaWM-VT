#!/bin/bash
TASK_NAME=${1}
TASK_CONFIG=${2}
POLICY_CONIFG=${3}
GPU=${4}
TOTAL_NUM=${5:-20}

export CUDA_VISIBLE_DEVICES=$GPU
python scripts/eval_policy.py $TASK_NAME $TASK_CONFIG $POLICY_CONIFG --total_num $TOTAL_NUM

# bash eval_policy.sh ACT/deploy_policy_insert_lean 0