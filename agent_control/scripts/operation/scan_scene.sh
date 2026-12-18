#!/bin/bash
# 高层操作 [功能2]: 控制机械臂前往 DETECT_POSE_LIST 多个笛卡尔观测位姿识别桌面物体并融合定位结果 -> runtime/scene_objects.json
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode scan
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --speed_level "${SPEED_LEVEL}"
    --color_img_topic "${COLOR_IMG_TOPIC}"
    --depth_img_topic "${DEPTH_IMG_TOPIC}"
    --cam_params_path "${CAM_PARAMS_PATH}"
    --calib_handeye_path "${CALIB_HANDEYE_PATH}"
    --calib_gripper_path "${CALIB_GRIPPER_PATH}"
    --server_host "${SERVER_HOST}"
    --server_port "${SERVER_PORT}"
    --detect_pose_list "${DETECT_POSE_LIST}"
    --open_gripper_dist "${OPEN_GRIPPER_DIST}"
    --min_z_end "${MIN_Z_END}"
    --max_z_end "${MAX_Z_END}"
    --min_xy_radius "${MIN_XY_RADIUS}"
    --max_xy_radius "${MAX_XY_RADIUS}"
    --runtime_dir "${RUNTIME_DIR}"
    --show 0
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/segment.py" "${args[@]}" "$@"
