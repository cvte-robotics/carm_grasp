"""
文件说明: 创建 ROS 节点, 通过话题收集手眼标定数据
"""

import argparse
import os
import sys
import json
import shutil
import logging
from click import getchar

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET,
)
from core.arm_wrapper import ArmWrapper

from examples.common.src.action_record import save_action


######################################################### 函数定义 #########################################################


######################################################### 类定义 #########################################################

class HandEyeCollectNode(Node):
    def __init__(self,
                 img_topic: str,
                 data_dir: str,
                 arm: ArmWrapper,
                 eye_in_hand: bool = True,
                 action_tmpl_dir: str = None):
        """
        Parameters
        ----------
            img_topic( str ): 图像话题名称
            data_dir( str ): 结果保存目录, 会在该目录下创建 img 子目录保存图像
            arm( ArmWrapper ): 机械臂封装对象
            eye_in_hand( bool ): 是否为眼在手
            action_tmpl_dir( str, optional ): 动作模板目录. 默认值为 None
        """
        super().__init__('collect_handeye_node')

        self.data_dir = data_dir
        self.arm = arm
        self.eye_in_hand = eye_in_hand

        self.img_dir = os.path.join(self.data_dir, "cam0")
        os.makedirs(self.img_dir, exist_ok=True)
        self.pose_save_path = os.path.join(self.data_dir, 'arm_pose.json')
        self.action_dir = os.path.join(self.data_dir, "action")
        os.makedirs(self.action_dir, exist_ok=True)

        self.bridge = CvBridge()

        self.img_sub = self.create_subscription(
            Image,
            img_topic,
            self.img_callback,
            1)

        self.arm_pose_list = []  # []

        self.is_position_mode = None  # 机械臂是否为位置模式, True: 位置模式, False: 拖动模式
        self.is_finished = False

        logging.info("CollectNode initialized")
    # end __init__

    def img_callback(self, msg: Image):

        rgb_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding=msg.encoding)
        bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)

        # 绘制可视化图像
        w = 1280
        h = int(w * bgr_img.shape[0] / bgr_img.shape[1])
        resize_img = cv2.resize(bgr_img, (w, h))

        # 绘制十字线
        cv2.line(resize_img, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 255, 0), 1)
        cv2.line(resize_img, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 255, 0), 1)

        view_img = np.zeros((resize_img.shape[0] + 130, resize_img.shape[1], 3), dtype=np.uint8)
        view_img[40:resize_img.shape[0] + 40, :, :] = resize_img

        # 将已经保存的数据数量绘制在图像上
        idx = len(self.arm_pose_list)
        cv2.putText(view_img, f"data pairs: {idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        # 将位姿信息绘制在图像底部
        pose = ArmWrapper.matrix_to_array(self.arm.get_pose())
        p = pose[0:3]  # tx,ty,tz
        q = pose[3:7]  # qx,qy,qz,qw
        p_text = f"p: [{p[0]:.8f}, {p[1]:.8f}, {p[2]:.8f}]"
        q_text = f"q: [{q[0]:.8f}, {q[1]:.8f}, {q[2]:.8f} | {q[3]:.8f}]"
        cv2.putText(view_img, p_text, (10, view_img.shape[0] - 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 1)
        cv2.putText(view_img, q_text, (10, view_img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 1)

        # 显示图像并等待键盘输入
        cv2.imshow("view", view_img)
        key = cv2.waitKey(20)
        if key == ord('s') and self.is_finished is False:   # 保存图像和位姿数据

            img_file = os.path.join(self.img_dir, f"{idx:04d}.png")
            cv2.imwrite(img_file, bgr_img)

            self.arm_pose_list.append(pose)

            action_path = os.path.join(self.action_dir, f"{idx}.json")
            save_action(self.arm, action_path)

            logging.info(f"data idx {PRINT_GREEN}{idx}{PRINT_RESET}, img saved to: {img_file}")
            logging.info(f"{PRINT_GREEN}{p_text}, {q_text}{PRINT_RESET}\n")

        if key == ord('p') and self.is_finished is False:   # 切换机械臂的模式
            if self.is_position_mode is None:
                is_ok = self.arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
                if not is_ok:
                    logging.error(f"set control mode failed, please check the arm status.")
                    exit(1)
                # end if

                self.is_position_mode = True
            # end if

            if self.is_position_mode is True:
                is_ok = self.arm.set_control_mode(ArmWrapper.ControlMode.TEACH)
                if not is_ok:
                    logging.error(f"set drag mode failed, please check the arm status.")
                    exit(1)
                # end if
                self.is_position_mode = False
                logging.info(f"arm mode changed to: {PRINT_YELLOW}TEACH{PRINT_RESET}")
            else:
                is_ok = self.arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
                if not is_ok:
                    logging.error(f"set position mode failed, please check the arm status.")
                    exit(1)
                # end if
                self.is_position_mode = True
                logging.info(f"arm mode changed to: {PRINT_YELLOW}POSITION{PRINT_RESET}")
            # end if

        elif key == 27 and self.is_finished is False:
            self.is_finished = True

            # 保存结果并退出
            if len(self.arm_pose_list) == 0:
                logging.warning("no data collected, exiting.")
                exit(0)
            # end if

            result = {
                "PoseNote": "Meaning: transformation from the end of the arm to the base of the arm; Format: tx,ty,tz,qx,qy,qz,qw",
                "eye_in_hand": self.eye_in_hand,
            }

            for i, pose in enumerate(self.arm_pose_list):
                result[f"{i:04d}"] = pose
            # end for

            with open(self.pose_save_path, 'w') as f:
                json.dump(result, f, indent=4)
            # end with
            logging.info(f"all arm pose saved to: {self.pose_save_path}, data num: {len(self.arm_pose_list)}")

            exit(0)

        # end if
    # end img_callback
# end HandEyeCollectNode


######################################################### 主函数 #########################################################

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="手眼标定数据采集节点, 通过话题收集手眼标定数据")

    parser.add_argument("--arm_index",
                        type=int, default=0,
                        help="机械臂索引, 用于区分多机械臂系统")

    parser.add_argument("--ip",
                        type=str,
                        default="10.42.0.101",
                        help="机械臂 IP 地址")

    parser.add_argument("--img_topic",
                        type=str,
                        default="/camera/color/image_raw",
                        help="图像话题名称")

    parser.add_argument("--data_dir",
                        type=str,
                        required=True,
                        help="结果保存目录, 会在该目录下创建 cam0 子目录保存图像")

    parser.add_argument("--eye_in_hand",
                        action='store_true',
                        help="是否为眼在手")

    args = parser.parse_args()

    arm_index = args.arm_index
    ip = args.ip
    img_topic = args.img_topic
    data_dir = args.data_dir
    eye_in_hand = args.eye_in_hand

    print()
    print(f"arm_index: {PRINT_BLUE}{arm_index} {PRINT_RESET}")
    print(f"ip: {PRINT_BLUE}{ip} {PRINT_RESET}")
    print(f"img_topic: {PRINT_BLUE}{img_topic} {PRINT_RESET}")
    print(f"data_dir: {PRINT_BLUE}{data_dir} {PRINT_RESET}")
    print(f"eye_in_hand: {PRINT_BLUE}{eye_in_hand} {PRINT_RESET}")
    print()

    # 如果目录存在, 则删除
    if os.path.exists(data_dir):
        logging.warning(f"{PRINT_YELLOW}{data_dir} already exists, will remove , press 'y' to continue.{PRINT_RESET}")
        if getchar().lower() != 'y':
            logging.info("user canceled, exiting.")
            sys.exit(0)
        shutil.rmtree(data_dir)
    # end if

    # 初始化机械臂对象
    arm = ArmWrapper(arm_index=arm_index, ip=ip)

    # 初始化 ROS2 节点
    rclpy.init()

    node = HandEyeCollectNode(
        img_topic=img_topic,
        arm=arm,
        data_dir=data_dir,
        eye_in_hand=eye_in_hand)

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()

# end if __name__ == "__main__":
