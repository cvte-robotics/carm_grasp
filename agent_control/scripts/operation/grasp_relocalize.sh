#!/bin/bash
# 抓取子操作 [Step 3]: 在观测位采图 -> 重投影生成提示框 -> 调服务端 SAM2 -> 用深度图更新 (x',y',z') (不更新 rz)
# 输出可视化对比图 runtime/relocalize_vis.png 并更新 runtime/active_target.json
set -e
script_dir=$(dirname "$(realpath "$0")")
source "${script_dir}/config.sh"

############################################## 参数配置 ##############################################

args=(
    --mode relocalize
    --ip "${ARM_IP}"
    --arm_index "${ARM_INDEX}"
    --color_img_topic "${COLOR_IMG_TOPIC}"
    --depth_img_topic "${DEPTH_IMG_TOPIC}"
    --cam_params_path "${CAM_PARAMS_PATH}"
    --calib_handeye_path "${CALIB_HANDEYE_PATH}"
    --calib_gripper_path "${CALIB_GRIPPER_PATH}"
    --server_host "${SERVER_HOST}"
    --server_port "${SERVER_PORT}"
    --prompt_padding_m "${PROMPT_PADDING_M}"
    --runtime_dir "${RUNTIME_DIR}"
    --debug 0
)

############################################## 可执行程序 ##############################################

python3 "${root_dir}/agent_control/src/operation/grasp.py" "${args[@]}" "$@"
