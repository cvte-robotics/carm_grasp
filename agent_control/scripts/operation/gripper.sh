#!/bin/bash
# 子操作: 单独控制夹爪张开/闭合距离 (0.0 ~ 0.08 m)
# 用法示例:
#   ./gripper.sh --gripper_dist 0.07
#   ./gripper.sh --gripper_dist 0.02
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode gripper
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --gripper_dist "${OPEN_GRIPPER_DIST}"
    --grip_force "${GRIP_FORCE}"
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/move.py" "${args[@]}" "$@"
