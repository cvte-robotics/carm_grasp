"""
功能说明:
    采集基于 AprilTag 的机械臂示教模板,供 ``play.py`` 在物体位置变化后复现示教轨迹。

    程序从 ROS2 图像话题获取 RGB 图像,通过相机参数和指定的 AprilTag 估计
    ``T_cam_tag``,同时读取机械臂末端位姿 ``T_base_end``。用户通过键盘完成示教:

    - ``r``: 保存参考彩色图、参考末端位姿和参考标签位姿;
    - ``t``: 保存当前索引下的目标彩色图和目标末端位姿;
    - ``n``: 将目标索引加 1,用于录制下一个目标点;
    - ``,`` / ``.``: 以 1 mm 步长缩小/放大夹爪距离;
    - ``a``: 调整末端姿态,使末端 Z 轴与基座 -Z 轴平行;
    - ``q``: 退出程序。

    参考数据保存为 ``<tmpl_dir>/reference.json`` 和 ``reference-color.png``;
    目标数据按 ``<tmpl_dir>/<index>/target.json`` 和 ``target-color.png`` 保存,
    其中 ``index`` 是从 ``00`` 开始的两位数字索引。在同一索引上再次保存会覆盖原文件。

    运行前需确保机械臂已连接、ROS2 图像话题可用,并提供正确的相机参数、
    AprilTag 尺寸与 ID。
"""

import rclpy

import logging
import argparse
import os
import sys
import time
import json
from typing_extensions import List

import numpy as np
import cv2

import apriltag2

# 导入本工程的模块

code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET,
    KeyboardReader, read_cam_params
)
from core.arm_wrapper import ArmWrapper
from core.arm_utils import compute_axis_aligned_pose
from core.cam_ros_utils import CamNode


######################################################### 类定义 #########################################################

class Locator:
    """Tag 定位器"""

    def __init__(self,
                 intrinsic: List[float],
                 distortion: List[float],
                 tag_size: float,
                 tag_id: int = 0):

        self.K = np.array([
            [intrinsic[0], 0.0, intrinsic[2]],
            [0.0, intrinsic[1], intrinsic[3]],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        """内参矩阵 3*3"""

        self.D = None
        """畸变参数, None 表示无畸变, 否则为 numpy 数组, 格式与 OpenCV 的畸变参数格式相同"""
        if distortion is not None and len(distortion) > 0:
            self.D = np.array(distortion, dtype=np.float64)
        # end if

        self.tag3d_list = apriltag2.create_calib_board_3d(
            tag_size=tag_size,
            space_size=tag_size * 0.3,
            rows=1,
            cols=1,
            start_tag_id=tag_id
        )  # 只有一个 tag, 所以 rows=1, cols=1

        self.detector = apriltag2.Detector(tag_family='tag36h11')
    # end def __init__

    def run(self,
            color_img: np.ndarray) -> np.ndarray:
        """
        定位标定板
        Args:
            color_img (np.ndarray): 彩色图像
        Returns:
            T_cam_board (np.ndarray): 相机到标定板的变换矩阵, 4*4 , 如果定位失败返回 None
        """

        tag2d_list = self.detector.detect(color_img, -1.0)
        if len(tag2d_list) == 0:
            logging.warning(f'{PRINT_YELLOW}no tag detected in the image{PRINT_RESET}')
            return None
        # end if

        T_cam_board = apriltag2.locate_calib_board(
            tag2d_list=tag2d_list,
            tag3d_list=self.tag3d_list,
            K=self.K,
            D=self.D
        )

        if T_cam_board is None:
            logging.error(f"{PRINT_RED}failed to locate calibration board.{PRINT_RESET}")
            return None
        # end if

        return T_cam_board
    # end def run
# end class Locator


######################################################### 主函数 #########################################################

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument("--arm_index", type=int, default=0,
                        help="机械臂索引, 用于区分多机械臂系统")

    parser.add_argument("--cam_params_path", type=str, required=True,
                        help="相机参数文件的路径, 包含内参和畸变参数")

    parser.add_argument("--tag_size", type=float, required=True,
                        help="标签的边长, 单位米")

    parser.add_argument("--tag_id", type=int, default=0,
                        help="标签的 ID, 用于区分多标签系统")

    parser.add_argument("--color_img_topic", type=str, required=True,
                        help="RGB 图像的 ROS2 话题名称")

    parser.add_argument("--tmpl_dir", type=str, required=True,
                        help="模板文件的目录")

    args = parser.parse_args()

    arm_index = args.arm_index

    cam_params_path = args.cam_params_path
    tag_size = args.tag_size
    tag_id = args.tag_id

    color_img_topic = args.color_img_topic
    if color_img_topic is None:
        logging.error("Error: color_img_topic is not provided.")
        exit(0)
    # end if

    tmpl_dir = args.tmpl_dir
    if tmpl_dir is None:
        logging.error('no tmpl_dir specified, exiting')
        exit(1)
    # end if

    print()
    print(f'arm index: {PRINT_BLUE}{arm_index}{PRINT_RESET}')
    print(f"camera parameters file: {PRINT_BLUE}{cam_params_path}{PRINT_RESET}")
    print(f"tag size: {PRINT_BLUE}{tag_size}{PRINT_RESET}")
    print(f"tag id: {PRINT_BLUE}{tag_id}{PRINT_RESET}")
    print(f"color image topic: {PRINT_BLUE}{color_img_topic}{PRINT_RESET}")
    print(f'template will be saved to: {PRINT_BLUE}{tmpl_dir}{PRINT_RESET}')
    print()

    # 读取相机参数
    intrinsic, distortion = read_cam_params(cam_params_path)
    if intrinsic is None:
        logging.error('read camera parameters failed, exiting')
        exit(1)
    # end if

    # 初始化定位器
    locator = Locator(intrinsic=intrinsic, distortion=distortion, tag_size=tag_size, tag_id=tag_id)

    # 创建机械臂对象
    arm = ArmWrapper(arm_index=arm_index)
    if not arm.is_connected():
        logging.error(f'{PRINT_RED}failed to connect to arm, exiting{PRINT_RESET}')   # 红色打印
        exit(1)
    # end if

    # 初始化 ROS2 节点
    rclpy.init(args=None)
    cam_node = CamNode(img_topic_list=[color_img_topic])

    # 创建键盘读取对象
    keyboard_reader = KeyboardReader()

    # 创建文件夹用于保存结果
    tmpl_dir = os.path.normpath(tmpl_dir)  # 规范化路径
    os.makedirs(tmpl_dir, exist_ok=True)

    print()
    print(f'use keyboard to control: \n{PRINT_BLUE}'
          f'  q: 退出程序\n'
          f'  <: 缩小夹爪距离\n'
          f'  >: 放大夹爪距离\n'
          f'  a: 使末端的 z 轴方向与基座的 -z 轴平行\n'
          f'  r: 保存参考数据\n'
          f'  t: 保存目标数据\n'
          f'  n: 目标索引+1\n'
          f'{PRINT_RESET}')

    target_idx = 0

    while rclpy.ok():

        time.sleep(0.05)  # 避免占用过多 CPU
        rclpy.spin_once(cam_node, timeout_sec=0.01)  # 处理 ROS2 回调

        key = keyboard_reader.read_key()
        if key is None:
            continue
        # end if
        # logging.info(f'pressed: {key}')

        if key == 'q':  # 退出
            print()
            logging.info('Quit.')
            break
        # end if

        T_base_end = arm.get_pose()  # 获取机械臂末端位姿
        gripper_dist = arm.get_gripper_dist()  # 获取夹爪距离
        joints = arm.get_joints()  # 获取机械臂关节角度

        # 夹爪控制
        gripper_step = 0.001  # 夹爪每次移动的步长, 单位: m
        if key == ',':  # 缩小夹爪
            set_dist = gripper_dist - gripper_step
            arm.set_gripper_dist(set_dist)
            logging.info(f'set gripper dist {gripper_dist:.3f} -->> {set_dist:.3f}, actual: {arm.get_gripper_dist():.3f}')
        elif key == '.':  # 放大夹爪
            set_dist = gripper_dist + gripper_step
            arm.set_gripper_dist(set_dist)
            logging.info(f'set gripper dist {gripper_dist:.3f} -->> {set_dist:.3f}, actual: {arm.get_gripper_dist():.3f}')
        # end if

        # 调整末端,使末端坐标系的 Z 轴指向下方
        if key == 'a':
            target_T_base_end = compute_axis_aligned_pose(T_base_end, base_axis_idx=-3, obj_axis_idx=3)
            if target_T_base_end is None:
                continue
            # end if

            logging.info(f'try move to new T_base_end:\n{target_T_base_end}')
            is_ok = arm.set_pose(target_T_base_end)
            if not is_ok:
                logging.warning('failed to move to new T_base_end')
            # end if
            print()
        # end if

        # 保存参考数据
        if key == 'r':

            print()
            logging.info(f"{PRINT_GREEN}task: save reference data {PRINT_RESET}")

            # 获取 RGB 图像
            frames = cam_node.get_frames(do_spin_once=True)
            if frames is None:
                logging.warning('no frame available yet.')
                continue
            # end if

            color_img = frames[0][0]
            logging.info(f"rgb_img shape: {color_img.shape}")

            logging.info(f"T_base_end:\n{T_base_end}")

            # 获取匹配结果
            T_cam_tag = locator.run(color_img)
            if T_cam_tag is None:
                logging.warning(f'locate tag failed, cannot save reference data')
                continue
            # end if

            logging.info(f"T_cam_tag:\n{T_cam_tag}")

            # 保存结果
            rgb_path = os.path.join(tmpl_dir, f'reference-color.png')

            cv2.imwrite(rgb_path, color_img)
            logging.info(f'Saved color images to: {rgb_path}')

            # 保存机械臂状态
            data_dict = {
                "T_base_end": T_base_end.tolist(),
                "T_cam_tag": T_cam_tag.tolist()
            }
            file_path = os.path.join(tmpl_dir, f'reference.json')
            with open(file_path, 'w') as f:
                json.dump(data_dict, f, indent=4)
            logging.info(f'Saved reference state to: {file_path}')
        # end if

        # 保存目标数据
        if key == 't':

            print()
            logging.info(f"{PRINT_GREEN}task: save target data {PRINT_RESET}")

            # 获取 RGB 图像
            frames = cam_node.get_frames(do_spin_once=True)
            if frames is None:
                logging.warning('no frame available yet.')
                continue
            # end if

            color_img = frames[0][0]
            logging.info(f"rgb_img shape: {color_img.shape}")

            logging.info(f"T_base_end:\n{T_base_end}")

            target_dir = os.path.join(tmpl_dir, f'{target_idx:02d}')
            if not os.path.exists(target_dir):
                os.makedirs(target_dir, exist_ok=True)
            # end if

            # 保存结果
            rgb_path = os.path.join(target_dir, f'target-color.png')

            cv2.imwrite(rgb_path, color_img)
            logging.info(f'Saved color images to: {rgb_path}')

            # 保存机械臂状态
            data_dict = {
                "T_base_end": T_base_end.tolist(),
            }
            file_path = os.path.join(target_dir, f'target.json')
            with open(file_path, 'w') as f:
                json.dump(data_dict, f, indent=4)

            logging.info(f'Saved target state to: {file_path}')
        # end if

        if key == 'n':
            target_idx += 1
            logging.info(f'next target index: {target_idx}')
        # end if

    # end while

    cam_node.destroy_node()
    rclpy.shutdown()
    logging.info('shutdown')

# end if __name__ == '__main__
