#!/bin/bash

source /opt/ros/foxy/setup.bash     # Ubuntu 20.04 使用 foxy
source /opt/ros/humble/setup.bash   # Ubuntu 22.04 使用 humble
export ROS_DOMAIN_ID=1              # 设置 ROS_DOMAIN_ID,确保与其他设备不冲突

script_dir=$(dirname "$(realpath "$0")")
echo "当前脚本所在的目录: $script_dir"

root_dir="$(realpath "${script_dir}/../../")"
echo "项目根目录: $root_dir"
echo


############################################## 参数配置 ##############################################

# 机械臂索引, 用于区分多机械臂系统
arm_index=0

# 机械臂 IP 地址
ip="10.42.0.101"

# # RGB-D 图像话题名称
# color_img_topic="/realsense/d405/color/image_rect_raw"
# depth_img_topic="/realsense/d405/aligned_depth_to_color/image_raw"

# # RGB-D 相机参数文件路径
# cam_params_path="${root_dir}/demo/data/calib/d405/cam_params.json" 

# # 手眼标定文件路径
# calib_handeye_path="${root_dir}/demo/data/calib/d405/calib_handeye.json"

# # 夹爪参数文件路径
# calib_gripper_path="${root_dir}/demo/data/calib/d405/gripper_body.json"

# # 模板文件的目录
# tmpl_dir="${root_dir}/demo/data/benchmark/d405/grasp_3d"  


# RGB-D 图像话题名称
color_img_topic="/gemini305/color/image_raw"
depth_img_topic="/gemini305/depth/image_raw"

# RGB-D 相机参数文件路径
cam_params_path="${root_dir}/demo/data/calib/g305/cam_params.json" 

# 手眼标定文件路径
calib_handeye_path="${root_dir}/demo/data/calib/g305/calib_handeye.json"

# 夹爪参数文件路径
calib_gripper_path="${root_dir}/demo/data/calib/g305/gripper_body.json"

# 模板文件的目录
tmpl_dir="${root_dir}/demo/data/benchmark/g305/grasp_3d" 


# 检测状态下的末端位姿 [tx, ty, tz, qx, qy, qz, qw]
detect_pose="[0.23461400, -0.00283822, 0.37560500, -0.98545709, -0.06961281, -0.15494201, 0.00462010]"  

# 放置状态下的末端位姿 [tx, ty, tz, qx, qy, qz, qw]
place_pose="[0.06029420, 0.28073100, 0.25423200, 0.72462909, 0.68913908, -0.00001507, 0.00008348]"


# 将参数传递给 Python 脚本
args=(
    --arm_index ${arm_index}
    --ip "${ip}"
    --cam_params_path ${cam_params_path}
    --calib_handeye_path ${calib_handeye_path}
    --calib_gripper_path ${calib_gripper_path}
    --color_img_topic ${color_img_topic}
    --depth_img_topic ${depth_img_topic}
    --tmpl_dir ${tmpl_dir}
    --detect_pose "${detect_pose}"
    --place_pose "${place_pose}"
    # --debug
)

############################################## 可执行程序 ##############################################

python3 ${root_dir}/examples/benchmark/src/test_tmpl_grasp_3d.py "${args[@]}" "$@"
