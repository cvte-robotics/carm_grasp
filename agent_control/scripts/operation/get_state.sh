#!/bin/bash
# 子操作: 查询机械臂当前 4D 位姿 (x, y, z, rz)、关节角与夹爪距离
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode state
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/move.py" "${args[@]}" "$@"
