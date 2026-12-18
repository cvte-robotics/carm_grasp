#!/bin/bash
# 抓取子操作 [Step 2]: 移动末端到目标物体正上方 15cm + 手眼无遮挡 XY 横向偏移处 (便于人工检查相机视野是否被夹爪遮挡)
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode observe
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --speed_level "${SPEED_LEVEL}"
    --cam_params_path "${CAM_PARAMS_PATH}"
    --calib_handeye_path "${CALIB_HANDEYE_PATH}"
    --calib_gripper_path "${CALIB_GRIPPER_PATH}"
    --obs_z_offset "${OBS_Z_OFFSET}"
    --open_gripper_dist "${OPEN_GRIPPER_DIST}"
    --grip_force "${GRIP_FORCE}"
    --min_z_end "${MIN_Z_END}"
    --max_z_end "${MAX_Z_END}"
    --min_xy_radius "${MIN_XY_RADIUS}"
    --max_xy_radius "${MAX_XY_RADIUS}"
    --runtime_dir "${RUNTIME_DIR}"
    --dry_run 0
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/grasp.py" "${args[@]}" "$@"
