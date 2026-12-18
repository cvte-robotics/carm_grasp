# -*- coding: utf-8 -*-
"""
功能说明: 手眼标定交互式验证工具

验证眼在手标定结果 T_end_cam（相机到机械臂末端）的准确性：
  1. 保持标定板相对基座固定，按 i 记录参考图像、机械臂末端位姿和标定板位姿 T_cam_board
  2. 移动机械臂后按 c，根据参考状态预测当前 T_cam_board，并与当前图像定位结果比较，
     输出旋转误差（度）和平移误差（毫米），同时保存角点对比图像（蓝色：实测角点，红色：预测角点）
  3. 按 m 切换机械臂 POSITION / TEACH 模式，按 Esc 退出
  4. 调试图像保存到 results/calib/verify_handeye（init.png / curr.png / diff.png），重复操作会覆盖同名文件

实现原理:
  参考状态给出固定的 T_base_board = T_base_end_ref @ T_end_cam @ T_cam_board_ref；
  根据当前末端位姿预测 T_cam_board_pred = inv(T_base_end_curr @ T_end_cam) @ T_base_board，
  再与当前图像定位结果计算旋转误差和平移误差。
  利用相机内参与畸变参数将标定板三维角点投影到当前图像，直观展示标定偏差。

主要内容:
- 类 Locator: 标定板定位器
  - locate(color_img) -> T_cam_board：检测 AprilTag 并定位标定板
  - run(color_img) -> dict：返回 {"T_cam_board", "tag2d_list"}（失败返回 {}）
  - locate_via_ros(cam_node, timeout_sec) -> T_cam_board：经 ROS 话题获取图像后定位
- 类 HandEyeVerifyNode(Node): 交互式验证 ROS2 节点
  - img_callback(msg): 显示图像并处理按键（i 记录参考 / c 对比验证 / m 切换模式 / Esc 退出）
  - draw_diff(bgr_img, curr_tag2d_list, pred_T_cam_board): 投影预测角点并绘制对比图

命令行参数:
  --arm_index           机械臂索引（默认 0）
  --ip                  机械臂 IP（默认 10.42.0.101）
  --cam_params_path     相机参数 JSON 路径（必填，内含 intrinsic / distortion）
  --calib_handeye_path  手眼标定 JSON 路径（必填，读取 T_armend_cam）
  --calib_board_info    标定板信息 [tag_size, space_size, tag_rows, tag_cols]（必填）
  --color_img_topic     RGB 图像 ROS2 话题（必填）
  --debug_dir           调试图像保存目录（默认 <项目根目录>/results/calib/verify_handeye）

依赖: ROS2 (rclpy, cv_bridge, sensor_msgs)、apriltag2、OpenCV、transforms3d、本工程 core 模块
"""

import argparse
import json
import logging
import os
import sys
from typing import List

import cv2
import numpy as np
import transforms3d

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import apriltag2

logger = logging.getLogger(__name__)

# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET,
    read_cam_params, read_calib_handeye, inv_tf
)
from core.arm_wrapper import ArmWrapper


######################################################### 类定义 #########################################################

class Locator:
    """标定板定位器"""

    def __init__(self,
                 intrinsic: List[float],
                 distortion: List[float],
                 calib_board_info: List[float]):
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
            tag_size=calib_board_info[0],
            space_size=calib_board_info[1],
            rows=calib_board_info[2],
            cols=calib_board_info[3]
        )

        self.detector = apriltag2.Detector(tag_family='tag36h11', black_border=2)
    # end def __init__

    def locate(self, color_img: np.ndarray) -> np.ndarray:
        """
        定位标定板
        Args:
            color_img (np.ndarray): 彩色图像
        Returns:
            T_cam_board (np.ndarray): 相机到标定板的变换矩阵, 4*4 , 如果定位失败返回 None
        """

        tag2d_list = self.detector.detect(color_img, -1.0)
        if len(tag2d_list) == 0:
            logger.warning(f'{PRINT_YELLOW}no tag detected in the image{PRINT_RESET}')
            return None
        # end if

        T_cam_board = apriltag2.locate_calib_board(
            tag2d_list=tag2d_list,
            tag3d_list=self.tag3d_list,
            K=self.K,
            D=self.D
        )
        if T_cam_board is None:
            logger.error(f"{PRINT_RED}failed to locate calibration board.{PRINT_RESET}")
            return None
        # end if

        return T_cam_board
    # end def locate

    def run(self, color_img: np.ndarray) -> dict:
        """
        检测并定位标定板, 返回定位结果与检测到的 2D 标签
        Args:
            color_img (np.ndarray): 彩色图像
        Returns:
            dict: 失败返回 {}; 成功返回 {"T_cam_board": np.ndarray, "tag2d_list": List[Tag2D]}
        """
        tag2d_list = self.detector.detect(color_img, -1.0)
        if len(tag2d_list) == 0:
            logger.warning(f'{PRINT_YELLOW}no tag detected in the image{PRINT_RESET}')
            return {}
        # end if

        T_cam_board = apriltag2.locate_calib_board(
            tag2d_list=tag2d_list,
            tag3d_list=self.tag3d_list,
            K=self.K,
            D=self.D
        )
        if T_cam_board is None:
            logger.error(f"{PRINT_RED}failed to locate calibration board.{PRINT_RESET}")
            return {}
        # end if

        return {"T_cam_board": T_cam_board, "tag2d_list": tag2d_list}
    # end def run

    def locate_via_ros(self, cam_node, timeout_sec: float = 5.0) -> np.ndarray:
        """
        通过 ROS2 图像话题定位标定板
        Args:
            cam_node: 相机节点
            timeout_sec (float): 超时时间, 单位秒
        Returns:
            T_cam_board (np.ndarray): 相机到标定板的变换矩阵, 4*4 , 如果定位失败返回 None
        """

        # 获取图像
        frame_list = cam_node.get_frames(timeout_sec=timeout_sec)
        if frame_list is None:
            logger.error(f'{PRINT_RED}failed to get images{PRINT_RESET}')
            return None
        # end if

        rgb_img = frame_list[0][0]  # 取第一帧第一摄像头图像

        return self.locate(color_img=rgb_img)
    # end def locate_via_ros
# end class Locator


class HandEyeVerifyNode(Node):
    """手眼标定交互式验证 ROS2 节点"""

    def __init__(self,
                 img_topic: str,
                 arm: ArmWrapper,
                 locator: Locator,
                 T_end_cam: np.ndarray,
                 debug_dir: str):
        """
        Args:
            img_topic (str): 图像话题名称
            arm (ArmWrapper): 机械臂封装对象
            locator (Locator): 标定板定位器
            T_end_cam (np.ndarray): 从相机到机械臂末端的位姿矩阵, shape为(4, 4)
            debug_dir (str): 调试信息保存目录
        """
        super().__init__('handeye_verify_node')

        self.arm = arm
        self.locator = locator
        self.T_end_cam = T_end_cam

        self.debug_dir = debug_dir
        os.makedirs(self.debug_dir, exist_ok=True)

        self.bridge = CvBridge()

        self.img_sub = self.create_subscription(
            Image,
            img_topic,
            self.img_callback,
            1)

        self.prev_img = None
        self.prev_T_base_end = None
        self.prev_T_cam_board = None

        self.is_position_mode = None  # 机械臂是否为位置模式, True: 位置模式, False: 拖动模式

        logger.info(f"{PRINT_GREEN}HandEyeVerifyNode initialized.{PRINT_RESET}")
        logger.info(f"use keys: i -> record reference, c -> compare, m -> toggle POSITION/TEACH, Esc -> quit")
    # end def __init__

    def img_callback(self, msg: Image):

        encoding = msg.encoding
        assert encoding in ['bgr8', 'rgb8'], "Input image must be in 'bgr8' or 'rgb8' format."

        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding=encoding)
        if encoding == 'bgr8':
            bgr_img = img.copy()
        else:
            bgr_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        # end if

        # 显示图像并等待键盘输入
        cv2.imshow("img", bgr_img)
        key = cv2.waitKey(20)

        if key == ord('i'):   # 记录参考状态
            print()
            locate_result = self.locator.run(bgr_img)
            T_cam_board = locate_result.get("T_cam_board", None)
            if T_cam_board is None:
                logger.error("Failed to locate calibration board.")
                return
            # end if

            logger.info(f"init T_cam_board:\n{PRINT_GREEN}{T_cam_board}{PRINT_RESET}\n")

            self.prev_img = bgr_img
            self.prev_T_base_end = self.arm.get_pose()
            self.prev_T_cam_board = T_cam_board

            img_file = os.path.join(self.debug_dir, "init.png")
            cv2.imwrite(img_file, bgr_img)
            logger.info(f"init img saved to: {img_file}")
        # end if

        elif key == ord('c'):   # 对比验证
            print()
            if self.prev_T_cam_board is None:
                logger.warning(f"{PRINT_YELLOW}no reference state, press 'i' first.{PRINT_RESET}")
                return
            # end if

            locate_result = self.locator.run(bgr_img)
            curr_T_cam_board = locate_result.get("T_cam_board", None)
            if curr_T_cam_board is None:
                logger.error("Failed to locate calibration board.")
                return
            # end if

            logger.info(f"curr T_cam_board:\n{PRINT_GREEN}{curr_T_cam_board}{PRINT_RESET}\n")

            curr_T_base_end = self.arm.get_pose()
            pred_T_cam_board = inv_tf(curr_T_base_end @ self.T_end_cam) @ self.prev_T_base_end @ self.T_end_cam @ self.prev_T_cam_board

            logger.info(f"pred T_cam_board:\n{PRINT_GREEN}{pred_T_cam_board}{PRINT_RESET}\n")

            delta_R = pred_T_cam_board[:3, :3] @ curr_T_cam_board[:3, :3].T
            delta_angle = transforms3d.axangles.mat2axangle(delta_R)[1] * 180.0 / np.pi  # 旋转角度

            delta_t = pred_T_cam_board[:3, 3] - curr_T_cam_board[:3, 3]
            delta_pos = np.linalg.norm(delta_t) * 1000.0  # 平移距离变化, 单位: mm
            logger.info(f"delta angle(deg): {PRINT_GREEN}{delta_angle:.2f}{PRINT_RESET}, "
                        f"delta position(mm): {PRINT_GREEN}{delta_pos:.2f}{PRINT_RESET}, "
                        f"delta translation(mm): {PRINT_GREEN}{delta_t*1000.0}{PRINT_RESET}")

            img_file = os.path.join(self.debug_dir, "curr.png")
            cv2.imwrite(img_file, bgr_img)
            logger.info(f"curr img saved to: {img_file}")

            self.draw_diff(bgr_img.copy(), locate_result.get("tag2d_list", []), pred_T_cam_board)
        # end if

        elif key == ord('m'):   # 切换机械臂的控制模式
            print()

            if self.is_position_mode is None:
                is_ok = self.arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
                if not is_ok:
                    logger.error(f"set control mode failed, please check the arm status.")
                    exit(1)
                # end if

                self.is_position_mode = True
            # end if

            if self.is_position_mode is True:
                is_ok = self.arm.set_control_mode(ArmWrapper.ControlMode.TEACH)
                if not is_ok:
                    logger.error(f"set drag mode failed, please check the arm status.")
                    exit(1)
                # end if
                self.is_position_mode = False
                logger.info(f"arm mode changed to: {PRINT_YELLOW}TEACH{PRINT_RESET}")
            else:
                is_ok = self.arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
                if not is_ok:
                    logger.error(f"set position mode failed, please check the arm status.")
                    exit(1)
                # end if
                self.is_position_mode = True
                logger.info(f"arm mode changed to: {PRINT_YELLOW}POSITION{PRINT_RESET}")
            # end if

        elif key == 27:   # Esc 退出
            logger.info("exit by user (Esc)")
            try:
                rclpy.shutdown()
            except Exception:
                pass
            # end try
        # end if
    # end def img_callback

    def draw_diff(self,
                  bgr_img: np.ndarray,
                  curr_tag2d_list: List[apriltag2.Tag2D],
                  pred_T_cam_board: np.ndarray) -> None:
        """将预测的标定板角点投影到当前图像, 与实测角点绘制对比图并保存。"""

        def project_tag3d_to_image(tag3d: apriltag2.Tag3D,
                                   T_cam_board: np.ndarray,
                                   K: np.ndarray,
                                   D: np.ndarray = None) -> apriltag2.Tag2D:
            rvec, _ = cv2.Rodrigues(T_cam_board[:3, :3])
            tvec = T_cam_board[:3, 3]
            proj_pts = cv2.projectPoints(tag3d.corners, rvec, tvec, K, D)[0]

            tag2d = apriltag2.Tag2D()
            tag2d.corners = proj_pts.reshape(-1, 2)
            tag2d.id = tag3d.id
            return tag2d
        # end def project_tag3d_to_image

        # 按 tag id 配对, 避免找不到对应 3D tag 时索引错位
        tag3d_by_id = {tag3d.id: tag3d for tag3d in self.locator.tag3d_list}
        pairs = []
        for curr_tag2d in curr_tag2d_list:
            tag3d = tag3d_by_id.get(curr_tag2d.id, None)
            if tag3d is None:
                continue
            # end if
            pred_tag2d = project_tag3d_to_image(tag3d, pred_T_cam_board, self.locator.K, self.locator.D)
            pairs.append((curr_tag2d, pred_tag2d))
        # end for

        # 绘制 (蓝色: 实测角点, 红色: 预测角点, 绿色箭头: 角点偏差)
        for curr_tag2d, pred_tag2d in pairs:
            for j in range(4):
                curr_corner = tuple(curr_tag2d.corners[j].astype(int))
                pred_corner = tuple(pred_tag2d.corners[j].astype(int))
                cv2.circle(bgr_img, curr_corner, 3, (255, 0, 0), -1)
                cv2.circle(bgr_img, pred_corner, 3, (0, 0, 255), -1)

                cv2.line(bgr_img,
                         curr_corner,
                         tuple(curr_tag2d.corners[(j + 1) % 4].astype(int)),
                         (255, 0, 0), 1)
                cv2.line(bgr_img,
                         pred_corner,
                         tuple(pred_tag2d.corners[(j + 1) % 4].astype(int)),
                         (0, 0, 255), 1)

                if j == 0:
                    cv2.arrowedLine(bgr_img, curr_corner, pred_corner, (0, 255, 0), 1)
                # end if
            # end for
        # end for

        # 保存
        save_path = os.path.join(self.debug_dir, "diff.png")
        cv2.imwrite(save_path, bgr_img)
        logger.info(f"diff image saved at: {save_path}")
    # end def draw_diff
# end class HandEyeVerifyNode


######################################################### 主函数 #########################################################

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
                        datefmt='%m-%d %H:%M:%S',
                        force=True)

    parser = argparse.ArgumentParser(
        description="手眼标定交互式验证工具")

    parser.add_argument("--arm_index",
                        type=int,
                        default=0,
                        help="机械臂索引, 用于区分多机械臂系统")

    parser.add_argument("--ip",
                        type=str,
                        default="10.42.0.101",
                        help="机械臂 IP 地址")

    parser.add_argument("--cam_params_path",
                        type=str,
                        required=True,
                        help="相机参数文件的路径, 包含内参和畸变参数")

    parser.add_argument("--calib_handeye_path",
                        type=str,
                        required=True,
                        help="手眼标定文件的路径, 包含相机与机械臂的位姿关系")

    parser.add_argument("--calib_board_info",
                        type=str,
                        required=True,
                        help="标定板信息 [tag_size, space_size, tag_rows, tag_cols]")

    parser.add_argument("--color_img_topic",
                        type=str,
                        required=True,
                        help="彩色图像的 ROS2 话题名称")

    parser.add_argument("--debug_dir",
                        type=str,
                        default="",
                        help="调试图像保存目录, 留空则使用 <项目根目录>/results/calib/verify_handeye")

    args = parser.parse_args()

    arm_index = args.arm_index
    ip = args.ip
    cam_params_path = args.cam_params_path
    calib_handeye_path = args.calib_handeye_path
    calib_board_info = json.loads(args.calib_board_info)
    color_img_topic = args.color_img_topic
    if color_img_topic is None:
        logger.error("color_img_topic is not provided.")
        sys.exit(1)
    # end if

    debug_dir = args.debug_dir if args.debug_dir else os.path.join(root_dir, "results/calib/verify_handeye")

    print()
    print(f'arm index: {PRINT_BLUE}{arm_index}{PRINT_RESET}')
    print(f"arm ip: {PRINT_BLUE}{ip}{PRINT_RESET}")
    print(f"Camera parameters file: {PRINT_BLUE}{cam_params_path}{PRINT_RESET}")
    print(f"handeye calib file: {PRINT_BLUE}{calib_handeye_path}{PRINT_RESET}")
    print(f"calibration board info: {PRINT_BLUE}{calib_board_info}{PRINT_RESET}")
    print(f"color image topic: {PRINT_BLUE}{color_img_topic}{PRINT_RESET}")
    print(f"debug dir: {PRINT_BLUE}{debug_dir}{PRINT_RESET}")
    print()

    # 读取相机参数
    intrinsic, distortion = read_cam_params(cam_params_path)
    if intrinsic is None:
        logger.error("Failed to read camera parameters, exiting.")
        sys.exit(1)
    # end if

    # 读取手眼标定矩阵
    T_end_cam, eye_in_hand = read_calib_handeye(calib_handeye_path)
    if T_end_cam is None:
        logger.error("Failed to read hand-eye calibration, exiting.")
        sys.exit(1)
    # end if
    if not eye_in_hand:
        logger.error(f"{PRINT_RED}this verify tool only supports eye-in-hand calibration (T_armend_cam), exiting.{PRINT_RESET}")
        sys.exit(1)
    # end if

    # 创建标定板定位器
    locator = Locator(intrinsic=intrinsic,
                      distortion=distortion,
                      calib_board_info=calib_board_info)

    # 创建机械臂对象
    arm = ArmWrapper(arm_index=arm_index, ip=ip)
    if not arm.is_connected():
        logger.error(f'{PRINT_RED}failed to connect to arm, exiting{PRINT_RESET}')
        sys.exit(-1)
    # end if

    # 初始化 ROS2 节点
    rclpy.init(args=None)

    node = HandEyeVerifyNode(
        img_topic=color_img_topic,
        arm=arm,
        locator=locator,
        T_end_cam=T_end_cam,
        debug_dir=debug_dir
    )

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        logger.warning('interrupted by user (Ctrl+C)')
    finally:
        logger.info('shutting down...')
        try:
            arm.set_speed_level(arm.init_speed_level)
        except Exception:
            pass
        try:
            arm.arm.disconnect()
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        cv2.destroyAllWindows()
        logger.info('shutdown complete.')

# end if __name__ == '__main__':
