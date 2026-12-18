# -*- coding: utf-8 -*-
"""
功能说明: 标定从夹爪坐标系到相机坐标系的位姿变换

主要内容:
- compute_corners_3d(gray_img, depth_img, intrinsic, depth_scale, debug_dir):
    检测 AprilTag（ID=0），将检测到的角点向外扩展后利用深度图反投影为 3D 角点，
    并利用夹爪平面对齐等几何约束计算夹爪边界 3D 点
- 主流程:
    * 连接机械臂与 ROS2 相机节点
    * 交互循环（键盘控制机械臂移动 / 设置夹爪开度 / 采集），每轮获取 RGB-D 帧，
      检测夹爪标定工具（中心 AprilTag ID=0），计算夹爪几何并写入 GripperBody
    * 保存夹爪标定 JSON（宽度、厚度、T_cam_gripper）

命令行参数:
  --arm_index           机械臂索引（默认 0）
  --ip                 机械臂 IP 地址（默认 10.42.0.101）
  --cam_params_path     RGB-D 相机参数 JSON 路径（必填）
  --calib_gripper_path  夹爪标定结果保存路径（必填）
  --color_img_topic     彩色图像 ROS2 话题（必填）
  --depth_img_topic     深度图像 ROS2 话题（必填）
  --gripper_size        夹爪宽度和厚度 [width,thickness]（默认 [0.015,0.005]）

依赖: ROS2 (rclpy)、apriltag2、OpenCV、Open3D、本工程 core 模块
"""

import logging

logger = logging.getLogger(__name__)

import argparse
import os
import sys
import json

from typing_extensions import Optional

import numpy as np
import cv2
import open3d


# 导入其他库
import apriltag2

# ROS2 相关
import rclpy


# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_RESET, PRINT_RED, PRINT_BLUE,
    KeyboardReader, read_rgbd_params
)
from core.arm_wrapper import ArmWrapper
from core.arm_utils import GripperBody, compute_axis_aligned_pose
from core.cam_ros_utils import CamNode
from core.vision_utils import depth_mean_filter, rgbd_to_point_cloud


######################################################### 全局变量 #########################################################


######################################################### 函数定义 #########################################################

def compute_corners_3d(gray_img: np.ndarray,
                       depth_img: np.ndarray,
                       intrinsic: np.ndarray,
                       depth_scale: float,
                       debug_dir: Optional[str] = None) -> Optional[np.ndarray]:

    # 检测 AprilTag, ID: 0
    detector = apriltag2.Detector(tag_family="tag36h11", black_border=2)
    tags = detector.detect(gray_img)
    if len(tags) == 0:
        logger.error("No AprilTag detected.")
        return None
    # end if

    tag = None
    for t in tags:
        if t.id == 0:
            tag = t
            break
        # end if
    # end for

    if tag is None:
        logger.error("AprilTag ID 0 not detected.")
        return None
    # end if

    # 获取 tag 的四个角点
    corners = tag.corners  # (4,2)

    # 绘制检测结果
    vis_img = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    pt0 = (int(corners[0][0]), int(corners[0][1]))
    pt1 = (int(corners[1][0]), int(corners[1][1]))
    pt2 = (int(corners[2][0]), int(corners[2][1]))
    pt3 = (int(corners[3][0]), int(corners[3][1]))
    cv2.line(vis_img, pt0, pt1, (0, 0, 255), 1)
    cv2.line(vis_img, pt1, pt2, (255, 0, 0), 1)
    cv2.line(vis_img, pt2, pt3, (255, 0, 0), 1)
    cv2.line(vis_img, pt3, pt0, (0, 255, 0), 1)
    cv2.rectangle(vis_img, (int(pt0[0] - 5), int(pt0[1] - 5)), (int(pt0[0] + 5), int(pt0[1] + 5)), (0, 255, 255), 1)
    cv2.rectangle(vis_img, (int(pt2[0] - 5), int(pt2[1] - 5)), (int(pt2[0] + 5), int(pt2[1] + 5)), (0, 255, 255), 1)

    # 将角点往四周扩展
    center = tag.center
    expanded_corners = []
    for corner in corners:
        vec = corner - center
        expanded_corner = center + vec * 1.5
        expanded_corners.append(expanded_corner)
    # end for
    expanded_corners = np.array(expanded_corners)  # (4,2)
    pts = expanded_corners.astype(np.int32)

    cv2.polylines(vis_img, [pts], isClosed=True, color=(0, 255, 255), thickness=1)

    # 只在 x64 架构下可视化
    import platform
    if platform.machine() == 'x86_64':
        cv2.imshow('tag detection', vis_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    # end if

    # 制作掩码
    mask = np.zeros_like(gray_img, dtype=np.uint8)
    cv2.fillConvexPoly(mask, pts, 255)

    # 将非掩码区域设为0
    masked_depth = depth_img.copy()
    masked_depth[mask == 0] = 0

    # 提取掩码区域的点云f
    pc = open3d.geometry.PointCloud.create_from_depth_image(
        open3d.geometry.Image(masked_depth),
        open3d.camera.PinholeCameraIntrinsic(gray_img.shape[1], gray_img.shape[0], intrinsic[0], intrinsic[1], intrinsic[2], intrinsic[3]),
        np.eye(4),
        depth_scale=1.0 / depth_scale,
        depth_trunc=0.5
    )

    if debug_dir is not None:
        if not os.path.exists(debug_dir):
            os.makedirs(debug_dir)
        # end if

        # 保存掩码图像
        img_path = os.path.join(debug_dir, "tag.png")
        cv2.imwrite(img_path, vis_img)
        logger.info(f"Saved tag image to: {PRINT_GREEN}{img_path}{PRINT_RESET}")

        # 保存点云
        rgbd_pc = rgbd_to_point_cloud(rgb_img=vis_img,
                                      depth_img=masked_depth.astype(np.float32) * depth_scale,
                                      intrinsic=intrinsic)
        pc_path = os.path.join(debug_dir, "tag.pcd")
        open3d.io.write_point_cloud(pc_path, rgbd_pc, write_ascii=True)
        logger.info(f"Saved point cloud to: {PRINT_GREEN}{pc_path}{PRINT_RESET}")
    # end if

    # 平面拟合
    plane, inliers = pc.segment_plane(distance_threshold=0.002, ransac_n=6, num_iterations=1000)
    logger.info(f"plane equation: {plane}, inliers count: {len(inliers)}, inliers ratio: {len(inliers)/len(pc.points)}")

    # 计算角点的空间坐标( 根据平面方程计算 )
    def compute_pt3d(corner: np.ndarray, intrinsic: np.ndarray, plane: np.ndarray) -> np.ndarray:
        nx = (corner[0] - intrinsic[2]) / intrinsic[0]
        ny = (corner[1] - intrinsic[3]) / intrinsic[1]
        A, B, C, D = plane
        z = -D / (A * nx + B * ny + C)
        x = nx * z
        y = ny * z
        return np.array([x, y, z])
    # end def compute_pt3d

    corners_3d = np.array([compute_pt3d(corner, intrinsic, plane) for corner in corners])  # (4,3)

    return corners_3d
# end def compute_corners_3d


######################################################### 类定义 #########################################################


######################################################### 主函数 #########################################################
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
                        datefmt='%m-%d %H:%M:%S',
                        force=True)

    parser = argparse.ArgumentParser()

    parser.add_argument("--arm_index", type=int, default=0,
                        help="机械臂索引, 用于区分多机械臂系统")

    parser.add_argument("--ip", type=str, default="10.42.0.101",
                        help="机械臂 IP 地址")

    parser.add_argument("--cam_params_path", type=str, required=True,
                        help="相机参数文件的路径, 包含内参和畸变参数")

    parser.add_argument("--calib_gripper_path", type=str, required=True,
                        help="夹爪标定文件的路径, 包含夹爪的尺寸和位姿信息")

    parser.add_argument("--color_img_topic", type=str, required=True,
                        help="RGB 图像的 ROS2 话题名称")

    parser.add_argument("--depth_img_topic", type=str, required=True,
                        help="深度图像的 ROS2 话题名称")

    parser.add_argument('--gripper_size', type=str,
                        help='夹爪的宽度和厚度(单位: m), 格式: [width,thickness]',
                        default='[0.015,0.005]')
    args = parser.parse_args()

    arm_index = args.arm_index
    ip = args.ip

    cam_params_path = args.cam_params_path
    calib_gripper_path = args.calib_gripper_path

    color_img_topic = args.color_img_topic
    if color_img_topic is None:
        logger.error("Error: color_img_topic is not provided.")
        exit(0)
    # end if

    depth_img_topic = args.depth_img_topic
    if depth_img_topic is None:
        logger.error("Error: depth_img_topic is not provided.")
        exit(0)
    # end if

    gripper_size = json.loads(args.gripper_size)  # 夹爪的宽度和厚度(单位: m)
    gripper_width = gripper_size[0]
    gripper_thickness = gripper_size[1]

    print()
    print(f'arm index: {PRINT_GREEN}{arm_index}{PRINT_RESET}')
    print(f'arm ip: {PRINT_BLUE}{ip}{PRINT_RESET}')
    print(f"RGB-D camera parameters file: {PRINT_GREEN}{cam_params_path}{PRINT_RESET}")
    print(f"gripper calib file save path: {PRINT_GREEN}{calib_gripper_path}{PRINT_RESET}")
    print(f"color image topic: {PRINT_GREEN}{color_img_topic}{PRINT_RESET}")
    print(f"depth image topic: {PRINT_GREEN}{depth_img_topic}{PRINT_RESET}")
    print(f'gripper_width: {PRINT_GREEN}{gripper_width}{PRINT_RESET}, gripper_thickness: {PRINT_GREEN}{gripper_thickness}{PRINT_RESET}')

    # 读取相机参数
    intrinsic, distortion, depth_scale = read_rgbd_params(cam_params_path)
    print()

    # 创建机械臂对象
    arm = ArmWrapper(ip=ip, arm_index=arm_index)
    if not arm.is_connected():
        logger.error(f'{PRINT_RED}failed to connect to arm, exiting {PRINT_RESET}')   # 红色打印
        exit(1)
    # end if

    # 初始化 ROS2 节点
    rclpy.init(args=None)
    cam_node = CamNode(img_topic_list=[color_img_topic, depth_img_topic])

    # 创建键盘读取对象
    keyboard_reader = KeyboardReader()

    # 初始化夹爪对象
    gb = GripperBody(width=gripper_width, thickness=gripper_thickness)

    print()
    print(f'use keyboard to control: \n{PRINT_BLUE}'
          f'  q: 退出程序\n'
          f'  a: 调整末端姿态,使末端坐标系的 Z 轴指向下方\n'
          f'  t: 从当前 RGB-D 图像计算夹爪在相机坐标系下的位姿\n'
          f'  <: 缩小夹爪\n'
          f'  >: 放大夹爪\n'
          f'  s: 保存标定结果到文件\n'
          f'{PRINT_RESET}')

    while rclpy.ok():

        rclpy.spin_once(cam_node, timeout_sec=0.1)

        T_base_end = arm.get_pose()
        gripper_dist = arm.get_gripper_dist()

        key = keyboard_reader.get()
        if key is None:
            continue
        # end if
        # logger.info(f'pressed: {key}')

        if key == 'q':
            logger.info('exit by user command')
            break
        # end if

        # 调整末端,使末端坐标系的 Z 轴指向下方
        if key == 'a':
            target_T_base_end = compute_axis_aligned_pose(T_base_end, base_axis_idx=-3, obj_axis_idx=3)
            if target_T_base_end is None:
                continue
            # end if

            logger.info(f'try move to new T_base_end:\n{target_T_base_end}')
            is_ok = arm.set_pose(target_T_base_end)
            if not is_ok:
                logger.warning('failed to move to new T_base_end')
            # end if
            print()
        # end if

        # 夹爪控制
        gripper_step = 0.001  # 夹爪电机每次旋转的步长
        if key == ',':  # 缩小夹爪
            set_dist = gripper_dist - gripper_step
            arm.set_gripper_dist(set_dist)
            logger.info(f'set gripper {gripper_dist:.3f} -->> {set_dist:.3f}, actual: {arm.get_gripper_dist():.3f}')
        elif key == '.':  # 放大夹爪
            set_dist = gripper_dist + gripper_step
            arm.set_gripper_dist(set_dist)
            logger.info(f'set gripper {gripper_dist:.3f} -->> {set_dist:.3f}, actual: {arm.get_gripper_dist():.3f}')
        # end if

        # 计算夹爪在相机坐标系下的位姿
        if key == 't':

            # 获取 RGB-D 图像
            frames = cam_node.get_frames(do_spin_once=True, frames_num=5)
            if frames is None:
                logger.warning('No RGB-D frame available yet.')
                continue
            # end if

            color_img = frames[0][0]
            depth_img_list = [frame[1] for frame in frames]
            depth_img = depth_mean_filter(depth_img_list)
            logger.info(f"rgb_img shape: {color_img.shape}, depth_img shape: {depth_img.shape}")

            gray_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)
            K = np.array([[intrinsic[0], 0, intrinsic[2]],
                          [0, intrinsic[1], intrinsic[3]],
                          [0, 0, 1]])
            D = None if distortion is None else np.array(distortion)
            undistorted_gray_img = cv2.undistort(gray_img, K, D)

            corners3d = compute_corners_3d(undistorted_gray_img, depth_img, intrinsic, depth_scale)
            if corners3d is None:
                logger.error('failed to compute tag plane, skip this round')
                continue
            # end if

            gb.initialize(corners3d)
        # end if

        # 保存标定结果
        if key == 's':
            is_ok = gb.write(calib_gripper_path)
            if is_ok:
                logger.info(f'Successfully saved gripper calibration data to: {PRINT_GREEN}{calib_gripper_path}{PRINT_RESET}')
            else:
                logger.error(f'Failed to save gripper calibration data to: {PRINT_RED}{calib_gripper_path}{PRINT_RESET}')
            # end if
        # end if

    # end while

    cam_node.destroy_node()
    rclpy.shutdown()
    logger.info('shutdown')

# end if __name__ == '__main__
