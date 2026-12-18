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

ip="10.42.0.101"

# 相机图像话题列表
# color_img_topic="/realsense/d405/color/image_rect_raw"
# color_img_topic="/gemini305/color/image_raw"
color_img_topic="/gemini215/color/image_raw"


# 数据保存路径
# data_dir="${root_dir}/data/g305/calib_handeye"
data_dir="/home/user/File/DataSets/real_datasets/g215/d3/calib_handeye"


# 将参数传递给 Python 脚本
args=(
    --arm_index $arm_index
    --ip "${ip}"
    --color_img_topic "${color_img_topic}"
    --data_dir "${data_dir}"
    --eye_in_hand
)

############################################## 可执行程序 ##############################################

python3 ${script_dir}/../src/collect_handeye.py "${args[@]}" "$@"
