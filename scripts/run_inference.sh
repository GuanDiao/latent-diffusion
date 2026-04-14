#!/bin/bash
# ============================================================================
# 多期相CT图像生成推理脚本汇总
# 从 fold_X_test.csv 加载测试数据
# ============================================================================
#
# 约束条件:
#   - SP期相一定存在
#   - AP、VP、DP期相中只会有1个或2个期相缺失
#
# 期相索引:
#   0: SP (平扫期) - 始终存在
#   1: AP (动脉期)
#   2: VP (静脉期)
#   3: DP (延迟期)
#
# ============================================================================
# 场景1: 缺失1个增强期相 (3对1) - 共3种情况
# ============================================================================
#
# 缺失AP: bash scripts/run_3_to_1.sh <GPU> <FOLD> 1
# 缺失VP: bash scripts/run_3_to_1.sh <GPU> <FOLD> 2
# 缺失DP: bash scripts/run_3_to_1.sh <GPU> <FOLD> 3
#
# 示例 (Fold 0):
#   bash scripts/run_3_to_1.sh 0 0 1   # 输入SP+VP+DP，生成AP
#   bash scripts/run_3_to_1.sh 0 0 2   # 输入SP+AP+DP，生成VP
#   bash scripts/run_3_to_1.sh 0 0 3   # 输入SP+AP+VP，生成DP
#
# ============================================================================
# 场景2: 缺失2个增强期相 (2对2) - 共3种情况
# ============================================================================
#
# 缺失VP+DP: bash scripts/run_2_to_2.sh <GPU> <FOLD> 1
# 缺失AP+DP: bash scripts/run_2_to_2.sh <GPU> <FOLD> 2
# 缺失AP+VP: bash scripts/run_2_to_2.sh <GPU> <FOLD> 3
#
# 示例 (Fold 0):
#   bash scripts/run_2_to_2.sh 0 0 1   # 输入SP+AP，生成VP+DP
#   bash scripts/run_2_to_2.sh 0 0 2   # 输入SP+VP，生成AP+DP
#   bash scripts/run_2_to_2.sh 0 0 3   # 输入SP+DP，生成AP+VP
#
# ============================================================================
# 运行所有场景 (5折交叉验证)
# ============================================================================

run_all_scenarios() {
    GPU=$1

    for FOLD in 0 1 2 3 4; do
        echo "========== Fold $FOLD =========="

        # 3对1场景
        echo "--- 3对1: 缺失AP ---"
        bash scripts/run_3_to_1.sh $GPU $FOLD 1

        echo "--- 3对1: 缺失VP ---"
        bash scripts/run_3_to_1.sh $GPU $FOLD 2

        echo "--- 3对1: 缺失DP ---"
        bash scripts/run_3_to_1.sh $GPU $FOLD 3

        # 2对2场景
        echo "--- 2对2: 缺失VP+DP ---"
        bash scripts/run_2_to_2.sh $GPU $FOLD 1

        echo "--- 2对2: 缺失AP+DP ---"
        bash scripts/run_2_to_2.sh $GPU $FOLD 2

        echo "--- 2对2: 缺失AP+VP ---"
        bash scripts/run_2_to_2.sh $GPU $FOLD 3
    done
}

# 如果直接运行此脚本，显示帮助信息
echo "============================================"
echo "多期相CT图像生成推理脚本"
echo "============================================"
echo ""
echo "使用方式:"
echo ""
echo "=== 缺失1个增强期相 (3对1) ==="
echo "  bash scripts/run_3_to_1.sh <GPU> <FOLD> <TARGET>"
echo "    TARGET: 1=AP, 2=VP, 3=DP"
echo ""
echo "=== 缺失2个增强期相 (2对2) ==="
echo "  bash scripts/run_2_to_2.sh <GPU> <FOLD> <INPUT_ENHANCE>"
echo "    INPUT_ENHANCE: 1=AP(缺VP+DP), 2=VP(缺AP+DP), 3=DP(缺AP+VP)"
echo ""
echo "示例 (GPU 0, Fold 0):"
echo "  bash scripts/run_3_to_1.sh 0 0 2   # 输入SP+AP+DP，生成VP"
echo "  bash scripts/run_2_to_2.sh 0 0 1   # 输入SP+AP，生成VP+DP"
echo ""
echo "运行所有场景: source scripts/run_inference.sh && run_all_scenarios 0"
