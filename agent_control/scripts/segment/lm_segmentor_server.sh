#!/bin/bash

# 激活 conda 环境
source ~/anaconda3/bin/activate

# 激活 PoseEstimation 环境( 如果你使用的是不同的环境名称，请替换为你的环境名称 )
conda activate PoseEstimation  

script_dir=$(dirname "$(realpath "$0")")
root_dir="$(realpath "${script_dir}/../../../")"
echo

############################################## 参数配置 ##############################################

# Qwen 服务商密钥 (也可通过环境变量 QWEN_API_KEY 提供)
api_key="sk-aace2a75732447498733b437dbd2d616"

# 监听地址与端口
host="127.0.0.1"
port=8765

# SAM2 模型权重
sam_model="$root_dir/demo/data/agent_control/sam2_b.pt"

# 设备
device="cuda"  # 可选: "cuda" 或 "cpu"

args=(
    --host "${host}"
    --port "${port}"
    --api_key "${api_key}"
    --sam_model "${sam_model}"
    --device "${device}"
)

############################################## 可执行程序 ##############################################

# 运行环境中的 python (需安装 ultralytics/torch)
python3 "${root_dir}/agent_control/src/segment/lm_segmentor_server.py" "${args[@]}" "$@"
