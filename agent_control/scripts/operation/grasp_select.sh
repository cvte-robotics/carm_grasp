#!/bin/bash
# 抓取子操作 [Step 1]: 从 scene_objects.json 中按名称选定目标 (同名未传 --approx_xy 时选距离基座最远者)
# 结果保存到 runtime/active_target.json 供后续单步脚本直接读取
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode select
    --cam_params_path "${CAM_PARAMS_PATH}"
    --calib_handeye_path "${CALIB_HANDEYE_PATH}"
    --calib_gripper_path "${CALIB_GRIPPER_PATH}"
    --runtime_dir "${RUNTIME_DIR}"
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/grasp.py" "${args[@]}" "$@"
