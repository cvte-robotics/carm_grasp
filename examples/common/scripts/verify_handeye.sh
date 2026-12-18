#!/bin/bash

source /opt/ros/foxy/setup.bash     # Ubuntu 20.04 使用 foxy
source /opt/ros/humble/setup.bash   # Ubuntu 22.04 使用 humble
export ROS_DOMAIN_ID=1              # 设置 ROS_DOMAIN_ID,确保与其他设备不冲突

script_dir=$(dirname "$(realpath "$0")")
echo "当前脚本所在的目录: $script_dir"

root_dir="$(realpath "${script_dir}/../../../")"
echo "项目根目录: $root_dir"
echo


############################################## 参数配置 ##############################################

# 机械臂索引, 用于区分多机械臂系统
arm_index=0

# 机械臂 IP 地址
ip="10.42.0.101"

# 相机参数文件路径
cam_params_path="${root_dir}/data/calib/cam_params.json"

# 手眼标定文件路径
calib_handeye_path="${root_dir}/data/calib/calib_handeye.json"

# 标定板信息: [tag_size( m ), space_size( m ), tag_rows, tag_cols]
calib_board_info='[0.0352, 0.01056, 6, 6]'

# 彩色图像话题名称
color_img_topic="/camera/color/image_raw"

# 调试图像保存目录 ( 留空则使用 results/calib/verify_handeye )
debug_dir=""


# 将参数传递给 Python 脚本
args=(
    --arm_index ${arm_index}
    --ip "${ip}"
    --cam_params_path "${cam_params_path}"
    --calib_handeye_path "${calib_handeye_path}"
    --calib_board_info "${calib_board_info}"
    --color_img_topic "${color_img_topic}"
    --debug_dir "${debug_dir}"
)

############################################## 可执行程序 ##############################################

python3 ${script_dir}/../src/verify_handeye.py "${args[@]}" "$@"
