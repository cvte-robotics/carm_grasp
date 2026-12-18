#!/bin/bash

script_dir=$(dirname "$(realpath "$0")")
echo "当前脚本所在的目录: $script_dir"

root_dir="$(realpath "${script_dir}/../../../")"
echo "项目根目录: $root_dir"
echo


############################################## 参数配置 ##############################################

# Qwen 服务商密钥 (也可通过环境变量 QWEN_API_KEY 提供)
api_key="sk-aace2a75732447498733b437dbd2d616"

# 图像路径
image_path="$root_dir/demo/data/agent_control/table.png"

# 将参数传递给 Python 脚本
args=(
    --api_key "${api_key}"
    --image_path "${image_path}"
    --save_dir "${root_dir}/results/lm_seg"
    --show 1
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/segment/qwen_detector.py" "${args[@]}" "$@"
