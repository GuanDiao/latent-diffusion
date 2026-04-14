#!/bin/bash
# ============================================================================
# 3对1推理脚本: 输入SP + 2个增强期相，生成1个增强期相
# 从 fold_X_test.csv 加载测试数据
# ============================================================================
#
# 使用方式:
#   bash scripts/run_3_to_1.sh <GPU_ID> <FOLD> <TARGET_PHASE>
#
# 参数说明:
#   GPU_ID: GPU设备号
#   FOLD: 数据折数 (0-4)
#   TARGET_PHASE: 要生成的缺失期相 (1=AP, 2=VP, 3=DP)
#
# 期相索引:
#   0: SP (平扫期) - 始终作为输入
#   1: AP (动脉期)
#   2: VP (静脉期)
#   3: DP (延迟期)
#
# 可用场景 (SP始终存在，缺失1个增强期相):
#   缺失AP: bash scripts/run_3_to_1.sh 0 0 1   # 输入SP+VP+DP，生成AP
#   缺失VP: bash scripts/run_3_to_1.sh 0 0 2   # 输入SP+AP+DP，生成VP
#   缺失DP: bash scripts/run_3_to_1.sh 0 0 3   # 输入SP+AP+VP，生成DP
#
# ============================================================================

GPU_ID=$1
FOLD=$2
TARGET_PHASE=$3

# 验证参数
if [ -z "$GPU_ID" ] || [ -z "$FOLD" ] || [ -z "$TARGET_PHASE" ]; then
    echo "Usage: bash scripts/run_3_to_1.sh <GPU_ID> <FOLD> <TARGET_PHASE>"
    echo "  GPU_ID: GPU device number"
    echo "  FOLD: Data fold number (0-4)"
    echo "  TARGET_PHASE: Target phase to generate (1=AP, 2=VP, 3=DP)"
    echo ""
    echo "Examples:"
    echo "  bash scripts/run_3_to_1.sh 0 0 1   # Input SP+VP+DP, Generate AP"
    echo "  bash scripts/run_3_to_1.sh 0 0 2   # Input SP+AP+DP, Generate VP"
    echo "  bash scripts/run_3_to_1.sh 0 0 3   # Input SP+AP+VP, Generate DP"
    exit 1
fi

# 根据目标期相确定输入期相 (SP始终存在)
if [ "$TARGET_PHASE" == "1" ]; then
    # 缺失AP，输入SP+VP+DP
    INPUT_PHASES="0 2 3"
    SCENARIO="缺失AP: 输入SP+VP+DP，生成AP"
elif [ "$TARGET_PHASE" == "2" ]; then
    # 缺失VP，输入SP+AP+DP
    INPUT_PHASES="0 1 3"
    SCENARIO="缺失VP: 输入SP+AP+DP，生成VP"
elif [ "$TARGET_PHASE" == "3" ]; then
    # 缺失DP，输入SP+AP+VP
    INPUT_PHASES="0 1 2"
    SCENARIO="缺失DP: 输入SP+AP+VP，生成DP"
else
    echo "Error: TARGET_PHASE must be 1 (AP), 2 (VP), or 3 (DP)"
    echo "SP (0) cannot be the target phase as it always exists"
    exit 1
fi

export CUDA_VISIBLE_DEVICES=$GPU_ID

# 配置文件和检查点路径 (根据实际情况修改)
CONFIG="configs/latent-diffusion/multiphase-physics-prior.yaml"
CKPT="logs/YOUR_CHECKPOINT/checkpoints/last.ckpt"
DATA_ROOT="."
SPLIT_DIR="dataset_splits"
OUTPUT_DIR="./inference_results"

# 推理参数
NUM_INFERENCE_STEPS=50
START_IDX1=20
START_IDX2=2
TOTAL_LOOP_NUM2=50
GRADIENT_SCALE=20.0

echo "============================================"
echo "3对1推理 (Fold ${FOLD})"
echo "场景: $SCENARIO"
echo "测试数据: ${SPLIT_DIR}/fold_${FOLD}_test.csv"
echo "============================================"

python scripts/inference_multiphase.py \
    --config $CONFIG \
    --ckpt $CKPT \
    --data_root $DATA_ROOT \
    --split_dir $SPLIT_DIR \
    --fold $FOLD \
    --output_dir $OUTPUT_DIR \
    --input_phases $INPUT_PHASES \
    --target_phases $TARGET_PHASE \
    --num_inference_steps $NUM_INFERENCE_STEPS \
    --start_idx1 $START_IDX1 \
    --start_idx2 $START_IDX2 \
    --total_loop_num2 $TOTAL_LOOP_NUM2 \
    --gradient_scale $GRADIENT_SCALE \
    --compute_metrics \
    --verbose
