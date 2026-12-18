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

# 机械臂 IP 地址
ip="10.42.0.101"

# 机械臂索引, 用于区分多机械臂系统
arm_index=0

# RGB-D 相机内参文件路径
cam_params_path="${root_dir}/demo/data/calib/g305/cam_params.json"
# cam_params_path="${root_dir}/data/calib/cam_params.json"

# 夹爪参数文件路径( 输入输出 )
calib_gripper_path="${root_dir}/demo/data/calib/g305/gripper_body.json"
# calib_gripper_path="${root_dir}/data/calib/gripper_body.json"

# RGB-D 图像话题名称
color_img_topic="/gemini305/color/image_raw"
depth_img_topic="/gemini305/depth/image_raw"
# color_img_topic="/realsense/d405/color/image_rect_raw"
# depth_img_topic="/realsense/d405/aligned_depth_to_color/image_raw"

# 夹爪的宽度和厚度(单位: m), 格式: [width,thickness]
gripper_size='[0.015,0.005]'  


# 将参数传递给 Python 脚本
args=(
    --arm_index ${arm_index}
    --ip "${ip}"
    --cam_params_path "${cam_params_path}"
    --calib_gripper_path "${calib_gripper_path}"
    --color_img_topic "${color_img_topic}"
    --depth_img_topic "${depth_img_topic}"
    --gripper_size "${gripper_size}"
)

############################################## 可执行程序 ##############################################

python3 ${script_dir}/../src/calib_gripper.py "${args[@]}" "$@"
