#!/bin/bash

script_dir=$(dirname "$(realpath "$0")")
root_dir="$(realpath "${script_dir}/../../../")"
echo

############################################## 参数配置 ##############################################

# 待分割图像路径
image_path="$root_dir/demo/data/agent_control/table.png"

# 服务端地址与端口
host="127.0.0.1"
port=8765

# 超时时间(秒)
timeout=60

# 将参数传递给 Python 脚本
args=(
    --image_path "${image_path}"
    --host "${host}"
    --port "${port}"
    --timeout "${timeout}"
    --save_dir "${root_dir}/results/lm_seg"
    --show 1
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/segment/lm_segmentor_client.py" "${args[@]}" "$@"
