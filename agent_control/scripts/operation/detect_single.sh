#!/bin/bash
# 子操作: 在当前单个视角下 (或传入 --rgb_path / --depth_path 离线模式) 识别物体并解算 3D 位姿
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode single
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --color_img_topic "${COLOR_IMG_TOPIC}"
    --depth_img_topic "${DEPTH_IMG_TOPIC}"
    --cam_params_path "${CAM_PARAMS_PATH}"
    --calib_handeye_path "${CALIB_HANDEYE_PATH}"
    --calib_gripper_path "${CALIB_GRIPPER_PATH}"
    --server_host "${SERVER_HOST}"
    --server_port "${SERVER_PORT}"
    --runtime_dir "${RUNTIME_DIR}"
    --show 0
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/segment.py" "${args[@]}" "$@"
