#!/bin/bash
# 子操作: 控制机械臂末端移动到指定 4D 位姿 (默认末端 Z 轴竖直向下; 未传 --rz 时 X 轴沿 XY 投影方向)
# 用法示例:
#   ./move.sh --xyz '[0.25, 0.0, 0.30]'
#   ./move.sh --xyz '[0.25, 0.05, 0.28]' --rz_deg 30 --gripper_dist 0.06
#   ./move.sh --joints '[0, 0, 0, 0, 0, 0]'   # 输入全零关节角回零位
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

# 若命令行未传参数, 使用默认调试目标位姿 (仅传入其他参数如 --gripper_dist 或 --joints 时不自动填 xyz)
default_xyz=""
if [ $# -eq 0 ]; then
    default_xyz="[0.25, 0.0, 0.30]"
fi

args=(
    --mode move
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --speed_level "${SPEED_LEVEL}"
    --min_z_end "${MIN_Z_END}"
    --max_z_end "${MAX_Z_END}"
    --min_xy_radius "${MIN_XY_RADIUS}"
    --max_xy_radius "${MAX_XY_RADIUS}"
    --xyz "${default_xyz}"
    --move_line 0
    --dry_run 0
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/move.py" "${args[@]}" "$@"
