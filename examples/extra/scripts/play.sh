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

# 相机内参文件路径
cam_params_path="${root_dir}/demo/data/calib/g305/cam_params.json"
# cam_params_path="${root_dir}/data/calib/cam_params.json"

# 手眼标定文件路径
calib_handeye_path="${root_dir}/demo/data/calib/g305/calib_handeye.json"

tag_size=0.0313  # 标签的边长, 单位米
tag_id=0

# 图像话题名称
color_img_topic="/gemini305/color/image_raw"
# color_img_topic="/realsense/d405/color/image_rect_raw"

# 模板文件的目录
tmpl_dir="${root_dir}/demo/data/extra/g305" 

# 检测状态下的末端位姿 [tx, ty, tz, qx, qy, qz, qw]
detect_pose="[0.23461400, -0.00283822, 0.37560500, -0.98545709, -0.06961281, -0.15494201, 0.00462010]"  


############################################## 可执行程序 ##############################################

python3 ${script_dir}/../src/play.py \
    --arm_index ${arm_index} \
    --cam_params_path "${cam_params_path}" \
    --calib_handeye_path "${calib_handeye_path}" \
    --tag_size ${tag_size} \
    --tag_id ${tag_id} \
    --color_img_topic "${color_img_topic}" \
    --detect_pose "${detect_pose}" \
    --tmpl_dir "${tmpl_dir}" \
    # --debug
