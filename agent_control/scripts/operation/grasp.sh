#!/bin/bash
# 高层操作 [功能3]: 一键闭环两阶段抓取 (目标筛选 -> 15cm+无遮挡偏移观测 -> SAM2提示框二次精定位 -> 平移下探抓取)
# 用法示例:
#   ./grasp.sh --label "bottle"
#   ./grasp.sh --label "cube" --approx_xy '[0.25, -0.05]'
#   ./grasp.sh --label "cube" --stop_after_relocalize 1   # 人工调试: 二次定位后停住检查 relocalize_vis.png
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode full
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
    --obs_z_offset "${OBS_Z_OFFSET}"
    --prompt_padding_m "${PROMPT_PADDING_M}"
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
    --skip_relocalize 0
    --stop_after_relocalize 0
    --dry_run 0
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/grasp.py" "${args[@]}" "$@"
