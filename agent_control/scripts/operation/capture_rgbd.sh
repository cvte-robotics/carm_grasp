#!/bin/bash
# 子操作: 在机械臂当前位置采集一帧对齐的 RGB-D 图像并记录相机位姿到 runtime/
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode capture
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --color_img_topic "${COLOR_IMG_TOPIC}"
    --depth_img_topic "${DEPTH_IMG_TOPIC}"
    --cam_params_path "${CAM_PARAMS_PATH}"
    --calib_handeye_path "${CALIB_HANDEYE_PATH}"
    --calib_gripper_path "${CALIB_GRIPPER_PATH}"
    --runtime_dir "${RUNTIME_DIR}"
    --show 0
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/segment.py" "${args[@]}" "$@"
