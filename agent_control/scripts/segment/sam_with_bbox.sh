#!/bin/bash

# 激活 conda 环境
source ~/anaconda3/bin/activate

# 激活 PoseEstimation 环境( 如果你使用的是不同的环境名称，请替换为你的环境名称 )
conda activate PoseEstimation  

script_dir=$(dirname "$(realpath "$0")")
echo "当前脚本所在的目录: $script_dir"

root_dir="$(realpath "${script_dir}/../../../")"
echo "项目根目录: $root_dir"
echo


############################################## 参数配置 ##############################################

# 图像路径
image_path="$root_dir/demo/data/agent_control/table.png"

# 检测框 JSON 路径
det_path="$root_dir/results/lm_seg/qwen_det.json"

# SAM2 模型权重
sam_model="$root_dir/demo/data/agent_control/sam2_b.pt"

# 设备
device="cuda:0"

# 将参数传递给 Python 脚本
args=(
    --device "${device}"
    --image_path "${image_path}"
    --det_path "${det_path}"
    --sam_model "${sam_model}"
    --save_dir "${root_dir}/results/lm_seg"
    --show 1
)

############################################## 可执行程序 ##############################################

python3 ${root_dir}/agent_control/src/segment/sam_with_bbox.py "${args[@]}" "$@"
