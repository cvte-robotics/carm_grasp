#!/bin/bash
# agent_control 公共配置脚本 (由 scripts/operation/*.sh 统一加载)
# 人工联调时可在此集中调整防撞高度下限 MIN_Z_END、抓取高度 GRASP_Z_END、相机话题与标定路径

if [ -f /opt/ros/humble/setup.bash ]; then
    source /opt/ros/humble/setup.bash
elif [ -f /opt/ros/foxy/setup.bash ]; then
    source /opt/ros/foxy/setup.bash
fi

config_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
root_dir="$(realpath "${config_dir}/../../../")"

############################################## 辅助函数 ##############################################

# 设置配置变量: 若外部 (环境变量或调用方) 已显式定义该变量则保留外部值, 否则使用默认值。
# 注意:
#   - 若其他脚本/环境已定义该变量 (例如 MIN_Z_END=0.176 ./grasp.sh ...), 外部值优先;
#   - 若需要像 GRASP_Z_END="" 那样显式置空, 也可先 unset 或直接传空字符串环境变量;
#   - 若要让某变量默认值随脚本调整, 直接修改下面的 config_set 第二参数即可 (不再出现 ${VAR:-DEFAULT} 这种歧义写法)。
config_set() {
    local name="$1"
    local default_value="$2"
    if [ -z "${!name+x}" ]; then
        printf -v "${name}" '%s' "${default_value}"
    fi
}

config_set ROS_DOMAIN_ID "1"
export ROS_DOMAIN_ID

############################################## 硬件与网络配置 ##############################################

config_set ARM_IP "10.42.0.101"
config_set ARM_INDEX "0"
config_set SPEED_LEVEL "50"

# RGB-D 相机话题
config_set COLOR_IMG_TOPIC "/gemini305/color/image_raw"
config_set DEPTH_IMG_TOPIC "/gemini305/depth/image_raw"

# 标定文件路径 (可根据实际标定结果调整)
config_set CAM_PARAMS_PATH "${root_dir}/demo/data/calib/g305/cam_params.json"
config_set CALIB_HANDEYE_PATH "${root_dir}/demo/data/calib/g305/calib_handeye.json"
config_set CALIB_GRIPPER_PATH "${root_dir}/demo/data/calib/g305/gripper_body.json"

# Qwen + SAM2 分割服务端地址 (对应 lm_segmentor_server.sh)
config_set SERVER_HOST "127.0.0.1"
config_set SERVER_PORT "8765"

############################################## 安全高度与抓取参数 ##############################################

# 末端法兰防撞最低 Z 高度下限 (单位: m)
# 初期设为较大安全值 0.22m (距离桌面约 4.5cm 余量); 确认无误后可根据桌面标定逐步下调 (例如 0.176m)
config_set MIN_Z_END "0.22"
config_set MAX_Z_END "0.46"
config_set MIN_XY_RADIUS "0.10"
config_set MAX_XY_RADIUS "0.45"

# 抓取时末端法兰 Z 高度 (单位: m)
# - 初期默认设为较大安全值 "0.23" 以便空跑联调;
# - 若改为空字符串 GRASP_Z_END="" 则自动根据二次定位物体顶面深度与物体高度自适应计算下探量:
#   adaptive_sink = clip(GRASP_SINK_RATIO * height_m, MIN_GRASP_SINK_M, MAX_GRASP_SINK_M), 并受 MIN_Z_END 保护
# config_set GRASP_Z_END "0.25"
config_set GRASP_Z_END ""
config_set GRASP_SINK_RATIO "0.5"
config_set MIN_GRASP_SINK_M "0.005"
config_set MAX_GRASP_SINK_M "0.035"

# 放置时默认末端法兰 Z 高度 (单位: m, 配合 --place_xy 使用)
config_set PLACE_Z_END "0.23"

# 二次定位观测时爪尖位于物体正上方的高度偏移 (单位: m, 默认 15cm)
config_set OBS_Z_OFFSET "0.15"
config_set PROMPT_PADDING_M "0.018"

# 夹爪控制参数 (闭合距离由抓取点物体轮廓宽度减去 0.5cm 自动计算)
config_set OPEN_GRIPPER_DIST "0.070"
config_set GRIP_FORCE "30.0"

# 多视角巡检笛卡尔位姿列表 (左 / 中 / 右 三个高位俯视位姿, 兼容不同机械臂构型; 每项支持 [x,y,z]、[x,y,z,rz] 或 [tx,ty,tz,qx,qy,qz,qw])
# 多行仅为便于阅读与修改; Python 端 json.loads 可直接解析多行 JSON。
config_set DETECT_POSE_LIST '
[
    [0.20710016, -0.01114132, 0.43131619,  0.97957158,  0.00613490,  0.20062872, 0.01224783],
    [0.17931938,  0.10444258, 0.43114043, -0.93677602, -0.28657339, -0.19551646, 0.04582243],
    [0.16998689, -0.11900708, 0.43123664,  0.94350441, -0.26357741,  0.18940573, 0.06672217]
]
'

# 运行期状态文件与可视化调试图输出目录
config_set RUNTIME_DIR "${root_dir}/agent_control/runtime"
