"""
相机相关的 ROS2 工具函数和节点封装

主要内容:
- 类 CamNode(Node):
  - ROS2 节点，用于同步接收一组图像话题（如 RGB-D / 双目）的帧
  - 通过 message_filters.ApproximateTimeSynchronizer 对多个图像话题进行时间同步
  - 支持 QoS 可靠性配置: 0=SYSTEM_DEFAULT, 1=RELIABLE(默认), 2=BEST_EFFORT
  - frame_callback(*img_msgs): 同步回调，缓存最新帧到 self.imgs 并更新 self.stamp
  - get_frames(frames_num, timeout_sec, do_spin_once): 轮询获取指定数量的同步帧；
      若包含彩色图像则返回 RGB 顺序（BGR->RGB），失败返回 None
      注意: 当外部已运行 rclpy.spin/spin_once 时，应设置 do_spin_once=False 避免重复 spin

依赖:
  - ROS2 (rclpy, cv_bridge, message_filters, sensor_msgs)
  - OpenCV、NumPy
  - 本工程 core.utils（打印颜色常量）
"""

import logging

logger = logging.getLogger(__name__)

from typing_extensions import List, Tuple, Dict
import time
import platform

import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from message_filters import ApproximateTimeSynchronizer, Subscriber
import sensor_msgs.msg

# 导入本工程的模块
from .utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET
)


######################################################## 类定义 ########################################################

class CamNode(Node):
    """
    ROS2 节点, 用于同步接收一帧( 如 RGB-D/Stereo )中的多张图像     
    """

    def __init__(self,
                 img_topic_list: List[str],
                 reliability: int = 1):
        """
        初始化   
        Args:
            img_topic_list (List[str]): 图像话题列表
            reliability (int, optional): 消息可靠性. 0: SYSTEM_DEFAULT, 1: RELIABLE, 2: BEST_EFFORT. 默认值为 1
        """

        super().__init__('cam_node')  # 初始化节点名称

        assert len(img_topic_list) > 0, "img_topic_list must contain at least one topic."

        if reliability == 0:
            reliability_policy = ReliabilityPolicy.SYSTEM_DEFAULT
        elif reliability == 1:
            reliability_policy = ReliabilityPolicy.RELIABLE
        elif reliability == 2:
            reliability_policy = ReliabilityPolicy.BEST_EFFORT
        else:
            raise ValueError("Invalid reliability value. Must be 0 (SYSTEM_DEFAULT), 1 (RELIABLE), or 2 (BEST_EFFORT).")
        # end if

        qos = QoSProfile(
            reliability=reliability_policy,  # RELIABLE / BEST_EFFORT
            history=HistoryPolicy.KEEP_LAST,            # 保留最后几条消息
            depth=1                                     # 队列深度
        )

        # 创建订阅者
        self.bridge = CvBridge()  # 创建 CvBridge 实例
        self.img_sub_list = []
        for img_topic in img_topic_list:
            sub = Subscriber(self, sensor_msgs.msg.Image, img_topic, qos_profile=qos)
            self.img_sub_list.append(sub)
        # end for

        # 创建时间同步器( 允许 50 ms 的时间差 )
        self.sync = ApproximateTimeSynchronizer(
            self.img_sub_list,
            queue_size=1,
            slop=0.05  # 50ms 容差
        )
        self.sync.registerCallback(self.frame_callback)

        # 初始化图像缓存
        self.enable_receive_frame = False
        self.imgs = [None] * len(img_topic_list)
        self.stamp = None

        self.callback_cnt = 0            # 回调计数器, 用于调试
        self.callback_first_time = None  # 首次触发的回调时间, 用于调试
        self.callback_duration = 0.0     # 回调持续时间, 用于调试

        logger.info(f"platform: {PRINT_GREEN}{platform.machine()}{PRINT_RESET}")
        logger.info(f'{PRINT_GREEN}CamNode initialized.{PRINT_RESET}')
    # end def __init__

    def frame_callback(self, *img_msgs: sensor_msgs.msg.Image):
        """
        同步的图像回调
        """

        # 只在非 x64 架构下打印调试信息
        if platform.machine() != 'x86_64':

            if self.callback_first_time is None:
                self.callback_first_time = time.time()
            # end if

            duration = time.time() - self.callback_first_time
            self.callback_cnt += 1

            if int(duration) % 5 == 0 and int(duration) != int(self.callback_duration):  # 每隔 5 秒打印一次日志
                logger.info(f"frame_callback triggered, count: {self.callback_cnt}, duration: {duration:.2f} s")
            # end if

            self.callback_duration = duration
        # end if

        if not self.enable_receive_frame:
            return
        # end if

        for i, msg in enumerate(img_msgs):
            encoding = msg.encoding
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding=encoding)
            if encoding == 'bgr8':
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转换为 RGB
            # end if
            self.imgs[i] = img
        # end for

        self.stamp = img_msgs[0].header.stamp

        # logger.info(f"Received synchronized images at {self.stamp.sec}.{self.stamp.nanosec}")

    # end def frame_callback

    def get_frames(self,
                   frames_num: int = 1,
                   timeout_sec: float = 5.0,
                   do_spin_once: bool = False) -> List[List[np.ndarray]]:
        """
        获取多帧,如果包含彩色图像,则彩色图像的通道顺序为 RGB. 如果失败则返回空列表   
        Args:
            frames_num (int): 需要获取的帧的数量,每一帧可能包含多张图像
            timeout_sec (float): 超时时间( 单位: s )
            do_spin_once (bool): 是否在函数内部执行 rclpy.spin_once. 如果调用该函数前已经在外部执行了 rclpy.spin 或者 rclpy.spin_once, 
                                 则可以将该参数设置为 False 以避免重复调用
        Returns:
            (List[List[np.ndarray]]): 帧列表,如果失败则返回 None. 每一帧是一个包含多张图像的列表, 图像的顺序与 img_topic_list 中话题的顺序一致
        """

        self.enable_receive_frame = True
        self.stamp = None
        imgs_list = []  # 帧列表
        st = time.time()
        while rclpy.ok():
            if do_spin_once:
                rclpy.spin_once(self, timeout_sec=0.1)
            # end if

            if time.time() - st > timeout_sec:
                logger.error(f'{PRINT_RED}get frame timeout.{PRINT_RESET}')
                break
            # end if

            if self.stamp is None:
                time.sleep(0.03)  # 等待图像到来
                continue
            # end if

            imgs_list.append(self.imgs.copy())
            self.stamp = None  # 重置时间戳以等待下一帧

            if len(imgs_list) >= frames_num:
                break
            # end if
        # end while

        self.enable_receive_frame = False

        if len(imgs_list) < frames_num:
            logger.error(f'{PRINT_RED}not enough frames, got {len(imgs_list)} < {frames_num}.{PRINT_RESET}')
            return None
        # end if

        logger.info(f'get_frames cost time( ms ): {(time.time() - st)*1000:.2f}')

        return imgs_list

    # end def get_frames
# end class CamNode
