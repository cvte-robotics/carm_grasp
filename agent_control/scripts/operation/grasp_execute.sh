#!/bin/bash
# 抓取子操作 [Step 4]: 读取精定位坐标执行物理抓取 (张开夹爪 -> 水平平移至正上方 -> 竖直下探 -> 收拢夹爪 -> 竖直抬升)
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode execute
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --speed_level "${SPEED_LEVEL}"
    --cam_params_path "${CAM_PARAMS_PATH}"
    --calib_handeye_path "${CALIB_HANDEYE_PATH}"
    --calib_gripper_path "${CALIB_GRIPPER_PATH}"
    --grasp_z_end "${GRASP_Z_END}"
    --grasp_sink_ratio "${GRASP_SINK_RATIO}"
    --min_grasp_sink_m "${MIN_GRASP_SINK_M}"
    --max_grasp_sink_m "${MAX_GRASP_SINK_M}"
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
