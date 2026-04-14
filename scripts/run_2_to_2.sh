#!/bin/bash
# ============================================================================
# 2对2推理脚本: 输入SP + 1个增强期相，生成2个增强期相
# 从 fold_X_test.csv 加载测试数据
# ============================================================================
#
# 使用方式:
#   bash scripts/run_2_to_2.sh <GPU_ID> <FOLD> <INPUT_ENHANCE_PHASE>
#
# 参数说明:
#   GPU_ID: GPU设备号
#   FOLD: 数据折数 (0-4)
#   INPUT_ENHANCE_PHASE: 输入的增强期相 (1=AP, 2=VP, 3=DP)
#
# 期相索引:
#   0: SP (平扫期) - 始终作为输入
#   1: AP (动脉期)
#   2: VP (静脉期)
#   3: DP (延迟期)
#
# 可用场景 (SP始终存在，缺失2个增强期相):
#   输入SP+AP，生成VP+DP: bash scripts/run_2_to_2.sh 0 0 1
#   输入SP+VP，生成AP+DP: bash scripts/run_2_to_2.sh 0 0 2
#   输入SP+DP，生成AP+VP: bash scripts/run_2_to_2.sh 0 0 3
#
# ============================================================================

GPU_ID=$1
FOLD=$2
INPUT_ENHANCE_PHASE=$3   # 输入的增强期相: 1=AP, 2=VP, 3=DP

# 验证参数
if [ -z "$GPU_ID" ] || [ -z "$FOLD" ] || [ -z "$INPUT_ENHANCE_PHASE" ]; then
    echo "Usage: bash scripts/run_2_to_2.sh <GPU_ID> <FOLD> <INPUT_ENHANCE_PHASE>"
    echo "  GPU_ID: GPU device number"
    echo "  FOLD: Data fold number (0-4)"
    echo "  INPUT_ENHANCE_PHASE: Input enhance phase (1=AP, 2=VP, 3=DP)"
    echo ""
    echo "Examples:"
    echo "  bash scripts/run_2_to_2.sh 0 0 1   # Input SP+AP, Generate VP+DP"
    echo "  bash scripts/run_2_to_2.sh 0 0 2   # Input SP+VP, Generate AP+DP"
    echo "  bash scripts/run_2_to_2.sh 0 0 3   # Input SP+DP, Generate AP+VP"
    exit 1
fi

# 根据输入的增强期相确定目标期相
if [ "$INPUT_ENHANCE_PHASE" == "1" ]; then
    # 输入SP+AP，生成VP+DP
    INPUT_PHASES="0 1"
    TARGET_PHASES="2 3"
    SCENARIO="输入SP+AP，生成VP+DP"
elif [ "$INPUT_ENHANCE_PHASE" == "2" ]; then
    # 输入SP+VP，生成AP+DP
    INPUT_PHASES="0 2"
    TARGET_PHASES="1 3"
    SCENARIO="输入SP+VP，生成AP+DP"
elif [ "$INPUT_ENHANCE_PHASE" == "3" ]; then
    # 输入SP+DP，生成AP+VP
    INPUT_PHASES="0 3"
    TARGET_PHASES="1 2"
    SCENARIO="输入SP+DP，生成AP+VP"
else
    echo "Error: INPUT_ENHANCE_PHASE must be 1 (AP), 2 (VP), or 3 (DP)"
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
echo "2对2推理 (Fold ${FOLD})"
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
    --target_phases $TARGET_PHASES \
    --num_inference_steps $NUM_INFERENCE_STEPS \
    --start_idx1 $START_IDX1 \
    --start_idx2 $START_IDX2 \
    --total_loop_num2 $TOTAL_LOOP_NUM2 \
    --gradient_scale $GRADIENT_SCALE \
    --compute_metrics \
    --verbose
