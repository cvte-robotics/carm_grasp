#!/bin/bash

script_dir=$(dirname "$(realpath "$0")")
echo "当前脚本所在的目录: $script_dir"

root_dir="$(realpath "${script_dir}/../../../")"
echo "项目根目录: $root_dir"
echo


############################################## 参数配置 ##############################################

# 相机内参文件路径
# cam_params_path="/home/user/Work/ROS2/src/orbbec/calib_files/Gemini305/rgbd_params.json" 
# cam_params_path="/home/user/Work/ROS2/data/cam_params.json"  
cam_params_path="/home/user/Work/ROS2/src/orbbec/calib_files/Gemini215/rgbd_params.json"  

# 标定板信息: [tag_size( m ), space_size( m ), tag_rows, tag_cols]
calib_board_info='[0.0352, 0.01056, 6, 6]'  

# 图像目录
# img_dir="/home/user/Work/Public/carm_grasp/data/g305/calib_handeye/cam0" 
# img_dir="/home/user/Work/Public/carm_grasp/data/d405/right/calib_handeye/cam0" 
# img_dir="/home/user/Work/Public/carm_grasp/tmp/20260930/calib_handeye/cam0" 
img_dir="/home/user/File/DataSets/real_datasets/g215/d3/calib_handeye/cam0"

# 机械臂末端位姿文件路径
# arm_pose_path="/home/user/Work/Public/carm_grasp/data/g305/calib_handeye/arm_pose.json"  
arm_pose_path="$img_dir/../arm_pose.json"


# 将参数传递给 Python 脚本
args=(
    --cam_params_path "${cam_params_path}"
    --calib_board_info "${calib_board_info}"
    --img_dir "${img_dir}"
    --arm_pose_path "${arm_pose_path}"
)

############################################## 可执行程序 ##############################################

python3 ${script_dir}/../src/calib_handeye.py "${args[@]}" "$@"
