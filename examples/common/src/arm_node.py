# -*- coding: utf-8 -*-
"""
功能说明: 启动机械臂 ROS2 节点, 发布机械臂状态信息, 并且可以通过键盘调整机械臂姿态

实现:
- 创建 ArmNode，发布 /arm_pose、/arm_joint、/grippers 话题（供 RViz 显示）
- 使用 TransformBroadcaster 发布 TF
- 通过 KeyboardReader 接收键盘输入控制机械臂运动、夹爪开合、切换控制模式、对齐位姿等
- 支持读取手眼标定与夹爪标定参数用于显示夹爪 Marker

命令行参数:
  --arm_index           机械臂索引（默认 0）
  --ip                 机械臂 IP 地址（默认 10.42.0.101）
  --calib_handeye_path  手眼标定 JSON 路径
  --calib_gripper_path  夹爪标定 JSON 路径
  --frame_id            位姿发布坐标系名称（默认 base_link）
  --pc_frame_id         点云所在坐标系名称

依赖: ROS2 (rclpy)、tf2_ros、mmengine、本工程 core.arm_wrapper/arm_ros_utils
"""

import logging

logger = logging.getLogger(__name__)
import argparse
import os
import sys
import mmengine
import time

import numpy as np

import rclpy
from tf2_ros import TransformBroadcaster


# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET,
    KeyboardReader, read_calib_handeye,
    reset_empty_str
)
from core.arm_wrapper import ArmWrapper
from core.arm_utils import (
    GripperBody,
    compute_axis_aligned_pose
)
from core.arm_ros_utils import ArmNode, pose_to_transform_stamped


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

    parser.add_argument("--calib_handeye_path", type=str,
                        help="手眼标定文件的路径, 包含相机与机械臂的位姿关系")

    parser.add_argument("--calib_gripper_path", type=str,
                        help="夹爪标定文件的路径, 包含夹爪的尺寸和位姿信息")

    parser.add_argument("--frame_id", type=str,
                        default="base_link",
                        help="机械臂发布位姿的坐标系的名称")

    parser.add_argument("--pc_frame_id", type=str,
                        help="点云所在的坐标系名称")

    args = parser.parse_args()

    arm_index = args.arm_index
    ip = args.ip

    calib_handeye_path = reset_empty_str(args.calib_handeye_path)
    calib_gripper_path = reset_empty_str(args.calib_gripper_path)
    frame_id = reset_empty_str(args.frame_id)
    pc_frame_id = reset_empty_str(args.pc_frame_id)

    print()
    print(f'arm index: {PRINT_BLUE}{arm_index}{PRINT_RESET}')
    print(f'arm ip: {PRINT_BLUE}{ip}{PRINT_RESET}')
    print(f'calib_handeye_path: {PRINT_BLUE}{calib_handeye_path}{PRINT_RESET}')
    print(f'calib_gripper_path: {PRINT_BLUE}{calib_gripper_path}{PRINT_RESET}')
    print(f'frame_id: {PRINT_BLUE}{frame_id}{PRINT_RESET}')
    print(f'pc_frame_id: {PRINT_BLUE}{pc_frame_id}{PRINT_RESET}')
    print()

    # 读取手眼标定矩阵
    T_end_cam = None
    if calib_handeye_path is not None:
        T_end_cam, _ = read_calib_handeye(calib_handeye_path)
        if T_end_cam is None:
            logger.error(f'\033[91mfailed to read calib_handeye_path: {calib_handeye_path}, exiting \033[0m')   # 红色打印
            exit(1)
        # end if
        print()
    # end if

    # 读取夹爪模型
    if calib_gripper_path is not None:
        gripper_data_dict = mmengine.load(calib_gripper_path)
        gripper_width = gripper_data_dict['width']
        gripper_thickness = gripper_data_dict['thickness']
        T_cam_gripper = np.array(gripper_data_dict['T_cam_gripper'], dtype=np.float32)
        gripper_body = GripperBody(width=gripper_width,
                                   thickness=gripper_thickness,
                                   T_cam_gripper=T_cam_gripper)
        logger.info(f"gripper width: {PRINT_GREEN}{gripper_body.width}{PRINT_RESET}, thickness: {PRINT_GREEN}{gripper_body.thickness}{PRINT_RESET}")
        logger.info(f"T_cam_gripper: \n{PRINT_GREEN}{gripper_body.T_cam_gripper}{PRINT_RESET}")
        print()
    # end if

    # 创建机械臂对象
    arm = ArmWrapper(ip=ip, arm_index=arm_index)
    if not arm.is_connected():
        logger.error('\033[91mfailed to connect to arm, exiting \033[0m')   # 红色打印
        exit(1)
    # end if

    # 初始化 ROS2 节点
    rclpy.init(args=None)
    arm_node = ArmNode(pub_arm_joints=True, pub_gripper_msg=True, frame_id=frame_id)
    tf_broadcaster = TransformBroadcaster(arm_node)

    # 创建键盘读取对象
    keyboard_reader = KeyboardReader()

    print()
    print(f'use keyboard to control: \n{PRINT_BLUE}'
          f'  q: 退出程序\n'
          f'  v: 打印当前机械臂状态\n'
          f'  a: 调整末端,使末端坐标系的 Z 轴指向基座坐标系的 -Z 轴\n'
          f'  c: 调整末端,使相机坐标系的 Z 轴指向下方\n'
          f'  <: 缩小夹爪之间的距离\n'
          f'  >: 放大夹爪之间的距离\n'
          f'{PRINT_RESET}')

    while rclpy.ok():

        time.sleep(0.005)

        T_base_end = arm.get_pose()
        gripper_dist = arm.get_gripper_dist()
        joints = arm.get_joints()

        arm_node.publish_pose(T_base_end)  # 发布机械臂末端位姿

        tmp_joint = joints.copy()
        tmp_joint.append(gripper_dist)
        arm_node.publish_joints(tmp_joint)  # 发布机械臂关节角度

        if calib_gripper_path is not None and T_end_cam is not None:
            arm_node.publish_grippers(gripper_body,
                                      gripper_dist,
                                      T_base_end,
                                      T_end_cam)  # 发布机械爪
        # end if

        if pc_frame_id is not None and T_end_cam is not None:
            T_base_cam = T_base_end @ T_end_cam
            ts = pose_to_transform_stamped(arm_node.frame_id, pc_frame_id, T_base_cam)
            ts.header.stamp = arm_node.get_clock().now().to_msg()
            tf_broadcaster.sendTransform(ts)
        # end if

        rclpy.spin_once(arm_node, timeout_sec=0.01)

        key = keyboard_reader.get()
        if key is None:
            continue
        # end if
        # logger.info(f'pressed: {key}')

        if key == 'q':  # 退出
            logger.info('exiting...')
            break
        # end if

        # 打印当前机械臂状态
        if key == 'v':
            joins = arm.get_joints()
            T_base_end = arm.get_pose()
            gripper_dist = arm.get_gripper_dist()
            pose = arm.matrix_to_array(T_base_end)
            logger.info(f'current joints: {PRINT_GREEN}[{", ".join(f"{j:.8f}" for j in joins)}]{PRINT_RESET}')
            logger.info(f'current pose: {PRINT_GREEN}[{", ".join(f"{p:.8f}" for p in pose)}]{PRINT_RESET}')
            logger.info(f'current gripper dist: {PRINT_GREEN}{gripper_dist:.4f}{PRINT_RESET}')
        # end if

        # 调整末端,使末端坐标系的 Z 轴指向基座坐标系的 -Z 轴
        if key == 'a':
            target_T_base_end = compute_axis_aligned_pose(T_base_end,
                                                          base_axis_idx=-3,
                                                          obj_axis_idx=3)
            # target_T_base_end = compute_axis_aligned_pose(T_base_end,
            #                                               base_axis_idx=1,
            #                                               obj_axis_idx=3)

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

        # 调整末端,使相机坐标系的 Z 轴指向下方
        if key == 'c' and T_end_cam is not None:
            target_T_base_end = compute_axis_aligned_pose(T_base_end,
                                                          base_axis_idx=-3,
                                                          obj_axis_idx=3,
                                                          T_end_obj=T_end_cam)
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
        gripper_step = 0.001  # 夹爪每次移动的步长
        if key == ',':  # 缩小夹爪
            set_dist = gripper_dist - gripper_step
            arm.set_gripper_dist(set_dist)
            logger.info(f'set gripper {gripper_dist:.3f} -->> {set_dist:.3f}, actual: {arm.get_gripper_dist():.3f}')
        elif key == '.':  # 放大夹爪
            set_dist = gripper_dist + gripper_step
            arm.set_gripper_dist(set_dist)
            logger.info(f'set gripper {gripper_dist:.3f} -->> {set_dist:.3f}, actual: {arm.get_gripper_dist():.3f}')
        # end if

    # end while

    arm_node.destroy_node()
    rclpy.shutdown()
    logger.info('shutdown')

# end if __name__ == '__main__'
