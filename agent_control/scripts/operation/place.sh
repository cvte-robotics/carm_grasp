#!/bin/bash
# 高层操作 [功能4]: 将已抓取的物体放置到指定位置
# 用法示例:
#   ./place.sh --xyz '[0.25, 0.15, 0.23]'
#   ./place.sh --place_xy '[0.25, 0.15]'                # Z 高度自动使用 config.sh 中的 PLACE_Z_END
#   ./place.sh --xyz '[0.25, 0.15, 0.23]' --rz_deg 45
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --speed_level "${SPEED_LEVEL}"
    --place_z_end "${PLACE_Z_END}"
    --open_gripper_dist "${OPEN_GRIPPER_DIST}"
    --grip_force "${GRIP_FORCE}"
    --min_z_end "${MIN_Z_END}"
    --max_z_end "${MAX_Z_END}"
    --min_xy_radius "${MIN_XY_RADIUS}"
    --max_xy_radius "${MAX_XY_RADIUS}"
    --keep_current_rz 0
    --dry_run 0
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/place.py" "${args[@]}" "$@"
