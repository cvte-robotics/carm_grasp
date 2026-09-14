# -*- coding: utf-8 -*-
"""
功能说明:
    读取 ``record.py`` 生成的 AprilTag 示教模板,将录制时的机械臂末端轨迹
    迁移到标签当前所在位置并循环执行。

    程序会读取相机参数、手眼标定矩阵、参考数据 ``reference.json``,以及
    从 ``00/target.json`` 开始的连续编号目标数据。各目标位姿先转换为相对于示教
    参考位姿的末端位姿增量。

    每轮执行流程如下:

    1. 机械臂移动到 ``--detect_pose`` 指定的检测位姿;
    2. 检测指定 AprilTag,结合手眼标定结果计算当前场景下的参考末端位姿;
    3. 移动到参考位姿,并通过两次重新定位迭代修正对齐误差;
    4. 按编号依次应用已录制的位姿增量,以直线运动到各目标位姿,
       沿末端 Z 轴前探 5 mm,再移动到相对目标位姿后退 30 mm 的位置;
    5. 当一轮完成后等待用户确认下一轮;结束时机械臂返回初始关节位置。

    程序启动时会先将夹爪打开至 70 mm,再关闭至 0 mm。目标位姿会通过
    ``TargetArmNode`` 发布,便于在 ROS2 中可视化。启用 ``--debug`` 后,关键执行步骤
    会等待用户确认,并输出额外的定位误差信息。

    运行前需确保机械臂已连接、ROS2 图像话题可用,示教模板编号连续,并提供
    与录制环境匹配的相机参数、手眼标定结果、AprilTag 尺寸与 ID。

原理说明:
    1. 坐标变换约定

       ``T_A_B`` 表示将 B 坐标系下的齐次坐标变换到 A 坐标系,即
       ``p_A = T_A_B @ p_B``。因此,``T_base_end`` 是末端到基座的变换,
       ``T_end_cam`` 是手眼标定得到的相机到末端的固定变换,
       ``T_cam_tag`` 是 AprilTag 定位得到的标签到相机的变换。

    2. 示教轨迹的相对表示

       录制阶段保存参考末端位姿 ``reference_T_base_end``、参考标签观测
       ``reference_T_cam_tag`` 和各目标末端位姿 ``target_T_base_end[i]``。
       播放前将每个目标位姿转换为相对于参考末端坐标系的增量:

       ``delta_T_end[i] = inv(reference_T_base_end) @ target_T_base_end[i]``

       每个增量都由参考位姿独立计算,而不是相邻目标点之间的增量。

    3. 当前场景下的参考位姿对齐

       设当前末端位姿为 ``curr_T_base_end``,当前标签观测为
       ``curr_T_cam_tag``。标签在基座坐标系下的位姿可由当前观测链得到:

       ``T_base_tag = curr_T_base_end @ T_end_cam @ curr_T_cam_tag``

       期望机械臂移动后,相机与标签的相对位姿恢复为录制时的
       ``reference_T_cam_tag``。令未知的目标末端位姿为 ``target_T_base_end``,
       根据同一标签位姿在移动前后不变,有:

       ``curr_T_base_end @ T_end_cam @ curr_T_cam_tag``
       ``= target_T_base_end @ T_end_cam @ reference_T_cam_tag``

       解得:

       ``target_T_base_end = curr_T_base_end @ T_end_cam @ curr_T_cam_tag``
       ``                    @ inv(reference_T_cam_tag) @ inv(T_end_cam)``

       这就是 ``compute_next_pose()`` 中的计算式。机械臂到达计算位姿后会
       重新定位标签,并用同一公式再次计算位姿。两次迭代修正用于减小
       标签定位噪声、手眼标定误差和机械臂到位误差带来的对齐残差。

    4. 轨迹迁移与执行前提

       对齐完成后,以机械臂的实际参考位姿 ``aligned_T_base_end`` 为新起点,
       通过下式恢复每个示教目标:

       ``replay_T_base_end[i] = aligned_T_base_end @ delta_T_end[i]``

       由于对齐阶段先恢复了参考时的相机-标签相对位姿,所以在新参考
       位姿上应用原始末端增量,即可将示教轨迹迁移到标签的当前位置。
       该方法假设 AprilTag 与操作对象刚性固定、执行期间标签保持静止,
       且相机与机械臂末端之间的手眼变换不变。
"""

import rclpy

import logging
import argparse
import os
import sys
import time
import json
import threading
from typing_extensions import List, Tuple, Dict

import numpy as np
import transforms3d


# 导入本工程的模块

code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET,
    debug_key, get_key,
    read_cam_params, read_calib_handeye, inv_tf
)

from core.arm_wrapper import ArmWrapper

from core.arm_ros_utils import TargetArmNode

from core.cam_ros_utils import (
    CamNode,
)

from core.vision_utils import (
    compute_locate_error
)

from examples.extra.src.record import Locator


######################################################### 全局常量( 仅本文件使用 ) #########################################################


######################################################### 函数定义 #########################################################


def read_tmpl(tmpl_dir: str) -> Dict:
    """
    读取目标模板数据
    Args:
        tmpl_dir (str): 目标模板文件夹路径
    Returns:
        (Dict): 目标模板数据字典
    """

    # 1. 读取参考数据
    path = os.path.join(tmpl_dir, 'reference.json')
    if not os.path.exists(path):
        logging.warning(f'file not found: {path}')
        return None
    # end if

    with open(path, 'r') as f:
        data = json.load(f)
    # end with

    reference_T_base_end = np.array(data['T_base_end'], dtype=np.float32)
    reference_T_cam_tag = np.array(data['T_cam_tag'], dtype=np.float32)

    # 2. 读取目标数据
    target_idx = 0
    delta_T_end_list = []
    while True:
        path = os.path.join(tmpl_dir, f'{target_idx:02d}', 'target.json')
        if not os.path.exists(path):
            break
        # end if
        target_idx += 1

        with open(path, 'r') as f:
            data = json.load(f)
        # end with

        target_T_base_end = np.array(data['T_base_end'], dtype=np.float32)
        delta_T_end = inv_tf(reference_T_base_end) @ target_T_base_end  # 末端坐标系下的位姿增量
        delta_T_end_list.append(delta_T_end)
    # end while

    if len(delta_T_end_list) == 0:
        logging.warning(f'no target found in {tmpl_dir}')
        return None
    # end if

    tmpl_dict = {
        'delta_T_end_list': delta_T_end_list,
        'reference_T_cam_tag': reference_T_cam_tag,
    }

    logging.info(f'read tmpl successfully!')
    print()

    return tmpl_dict
# end def read_tmpl


def compute_next_pose(T_end_cam: np.ndarray,
                      reference_T_cam_tag: np.ndarray,
                      curr_T_base_end: np.ndarray,
                      curr_T_cam_tag: np.ndarray) -> np.ndarray:
    """
    计算机械臂位姿,使得机械臂从当前位姿移动到设定位姿时, curr_T_cam_tag = reference_T_cam_tag    
    Args:
        T_end_cam (np.ndarray): 从相机到机械臂末端的变换矩阵, 4*4
        reference_T_cam_tag (np.ndarray): 准备阶段从物体到相机的变换矩阵, 4*4
        curr_T_base_end (np.ndarray): 当前从机械臂末端到基座的变换矩阵, 4*4
        curr_T_cam_tag (np.ndarray): 当前从物体到相机的变换矩阵, 4*4
    Returns:
        (np.ndarray): 计算得到的机械臂位姿 T_base_end
    """

    reference_T_tag_cam = inv_tf(reference_T_cam_tag)
    T_cam_end = inv_tf(T_end_cam)

    target_T_base_end = curr_T_base_end @ T_end_cam @ curr_T_cam_tag @ reference_T_tag_cam @ T_cam_end

    return target_T_base_end
# end def compute_next_pose


def locate(cam_node: CamNode,
           locator: Locator,
           debug_level: int) -> np.ndarray:
    """
    定位物体并返回位姿
    Args:
        cam_node (CamNode): 相机节点
        locator (Locator): Tag 定位器
        debug_level (int): 调试级别
    Returns:
        (np.ndarray): 定位得到的从物体到相机的变换矩阵
    """

    frames = cam_node.get_frames()
    if frames is None:
        logging.error(f"{PRINT_RED}get frames failed.{PRINT_RESET}")
        return None
    # end if

    color_img = frames[0][0]

    return locator.run(color_img)
# end def locate


def compute_valid_pose(raw_T_base_end: np.ndarray,
                       arm: ArmWrapper,
                       length: float,
                       max_angle: float = 15.0) -> np.ndarray:
    """
    计算可以被逆解的末端位姿,当 raw_T_base_end 逆解失败时,
    计算批量候选末端位姿( 无论怎么旋转,末端探针的的顶点在基座坐标系下的坐标保持不变 ),
    并选择与原始位姿最接近的候选位姿作为最终结果
    Args:
        raw_T_base_end (np.ndarray): 原始位姿, 4*4
        arm (ArmWrapper): 机械臂对象
        length (float): 末端探针长度(从末端沿 Z 轴的偏移量), 探针顶点在末端坐标系下的坐标为 [0,0,length], 单位米
        max_angle (float): 候选位姿的 Z 轴与原始位姿 Z 轴的最大夹角, 单位: deg
    Returns:
        (np.ndarray): 计算得到的机械臂位姿 T_base_end
    """

    try:
        max_angle = float(max_angle)
    except (TypeError, ValueError):
        logging.error('max_angle must be a finite non-negative number.')
        return None
    # end try

    if not np.isfinite(max_angle) or max_angle < 0.0:
        logging.error('max_angle must be a finite non-negative number.')
        return None
    # end if

    joints_list = arm.inverse_kinematics([raw_T_base_end])
    if len(joints_list[0]) > 0:   # 可以逆解
        return raw_T_base_end
    # end if

    # 旋转中心为末端探针顶点
    T0 = np.eye(4, dtype=np.float32)
    T0[2, 3] = length

    # 计算候选位姿增量列表 new_T_base_end = raw_T_base_end @ delta_T
    delta_T_list = []
    angle_step = 5.0
    if max_angle == 0.0:
        angle_list = np.array([0.0])
    else:
        angle_steps = int(np.ceil(max_angle / angle_step))
        angle_list = np.linspace(-max_angle,
                                 max_angle,
                                 2 * angle_steps + 1)
    # end if
    for angle in angle_list:
        for axis_angle in np.arange(-np.pi, np.pi, np.pi / 4):
            axis = np.array([np.cos(axis_angle), np.sin(axis_angle), 0], dtype=np.float32)
            Rxy = transforms3d.axangles.axangle2mat(axis, np.deg2rad(angle))
            for angle_z in np.arange(-np.pi, np.pi, np.pi / 4):
                Rz = transforms3d.axangles.axangle2mat(np.array([0, 0, 1], dtype=np.float32), angle_z)
                T1 = np.eye(4, dtype=np.float32)
                T1[:3, :3] = Rxy @ Rz
                delta_T = T0 @ T1 @ inv_tf(T0)
                delta_T_list.append(delta_T)
            # end for angle_z
        # end for axis_angle
    # end for angle

    # 计算候选位姿列表
    T_base_end_list = [raw_T_base_end @ delta_T for delta_T in delta_T_list]

    # 计算候选位姿的逆解
    joints_list = arm.inverse_kinematics(T_base_end_list)

    # 选择与原始旋转最接近的候选位姿
    best_T_base_end = None
    min_angle_diff = float('inf')
    raw_R = raw_T_base_end[:3, :3]
    for T_base_end, joints in zip(T_base_end_list, joints_list):
        if len(joints) == 0:
            continue
        # end if
        R = T_base_end[:3, :3]
        delta_R = R.T @ raw_R
        angle_diff = transforms3d.axangles.mat2axangle(delta_R)[1]  # 旋转角度
        if angle_diff < min_angle_diff:
            min_angle_diff = angle_diff
            best_T_base_end = T_base_end
        # end if
    # end for

    return best_T_base_end

# end def compute_valid_pose


def execute(T_end_cam: np.ndarray,
            tmpl_dict: Dict,
            arm: ArmWrapper,
            cam_node: CamNode,
            arm_node: TargetArmNode,
            locator: Locator,
            debug_level: int,
            debug: bool = False) -> bool:
    """
    执行一次任务
    Args:
        T_end_cam (np.ndarray): 从相机到机械臂末端的变换矩阵, 4*4
        tmpl_dict (Dict): 目标模板数据字典, 包含检测位姿、参考位姿和目标位姿等信息
        arm (ArmWrapper): 机械臂
        cam_node (CamNode): 相机节点
        arm_node (TargetArmNode): 机械臂目标节点
        locator (Locator): Tag 定位器
        debug_level (int): 调试级别
        debug (bool): 是否启用调试模式, 启用后会在每个步骤等待用户按键确认, 并显示更多日志信息
    Returns:
        (bool): 执行结果, False: 任务失败; True: 任务成功
    """

    reference_T_cam_tag = tmpl_dict['reference_T_cam_tag']
    delta_T_end_list = tmpl_dict['delta_T_end_list']

    first_T_end = np.eye(4, dtype=np.float32)
    first_T_end[2, 3] = -0.025

    second_T_end = np.eye(4, dtype=np.float32)
    second_T_end[2, 3] = -0.005

    max_refine_cnt = 2  # 最大细化次数

    show_locate_err = True  # 是否显示定位误差

    ######## 1. 定位物体 ########
    print()
    logging.info(f'step [1], {PRINT_BLUE}locate tag{PRINT_RESET}')
    if not debug_key(debug):
        return False
    # end if

    curr_T_cam_tag = locate(cam_node=cam_node,
                           locator=locator,
                           debug_level=debug_level)
    if curr_T_cam_tag is None:
        return False
    # end if

    logging.info(f'[1] T_cam_tag: \n{PRINT_GREEN}{curr_T_cam_tag}{PRINT_RESET}')

    ######## 2. 计算参考位姿 ########
    print()
    logging.info(f'step [2], {PRINT_BLUE}compute reference pose{PRINT_RESET}')

    target_T_base_end = compute_next_pose(T_end_cam=T_end_cam,
                                          reference_T_cam_tag=reference_T_cam_tag,
                                          curr_T_base_end=arm.get_pose(),
                                          curr_T_cam_tag=curr_T_cam_tag)
    logging.info(f'[2] reference T_base_end: \n{PRINT_GREEN}{target_T_base_end}{PRINT_RESET}')

    # 发布将要到达的位姿( 用于可视化 )
    arm_node.publish_pose(target_T_base_end)

    ######## 3. 移动到参考位置 ########
    print()
    logging.info(f'step [3], {PRINT_BLUE}move to reference pose{PRINT_RESET}')
    if not debug_key(debug):
        return False
    # end if

    is_ok = arm.set_pose(target_T_base_end)
    if not is_ok:
        logging.error(f"{PRINT_RED}move arm to reference pose failed. try next label.{PRINT_RESET}")
        return False
    # end if

    # 计算定位偏差
    if show_locate_err:
        curr_T_cam_tag = locate(cam_node=cam_node,
                               locator=locator,
                               debug_level=debug_level)
        if curr_T_cam_tag is None:
            logging.error(f"{PRINT_RED}locate tag failed at reference pose.{PRINT_RESET}")
            return False
        # end if

        pos_err, rot_err = compute_locate_error(reference_T_cam_tag, curr_T_cam_tag)
        logging.info(f'locate error at reference pose, pos_err(mm): {pos_err:.2f}, rot_err(deg): {rot_err:.2f}')
    # end if

    ######## 迭代细化参考位姿 ########
    refine_cnt = 0
    while refine_cnt < max_refine_cnt:
        refine_cnt += 1

        ######## 4. 定位物体并计算参考位姿 ########
        print()
        logging.info(f'step [4-{refine_cnt}] , {PRINT_BLUE}locate tag{PRINT_RESET}')
        if not debug_key(debug):
            return False
        # end if

        curr_T_cam_tag = locate(cam_node=cam_node,
                               locator=locator,
                               debug_level=debug_level)
        if curr_T_cam_tag is None:
            logging.error(f"{PRINT_RED}locate tag failed at reference pose.{PRINT_RESET}")
            return False
        # end if
        logging.info(f'[4-{refine_cnt}] T_cam_tag: \n{PRINT_GREEN}{curr_T_cam_tag}{PRINT_RESET}')

        # 计算定位偏差
        if show_locate_err:
            pos_err, rot_err = compute_locate_error(reference_T_cam_tag, curr_T_cam_tag)
            logging.info(f'locate error at reference pose, pos_err(mm): {pos_err:.2f}, rot_err(deg): {rot_err:.2f}')
        # end if

        # 计算参考位姿
        target_T_base_end = compute_next_pose(T_end_cam=T_end_cam,
                                              reference_T_cam_tag=reference_T_cam_tag,
                                              curr_T_base_end=arm.get_pose(),
                                              curr_T_cam_tag=curr_T_cam_tag)
        logging.info(f'[4-{refine_cnt}] reference T_base_end: \n{PRINT_GREEN}{target_T_base_end}{PRINT_RESET}')

        # 发布将要到达的位姿( 用于可视化 )
        arm_node.publish_pose(target_T_base_end)

        ######## 5. 再次移动到参考位置并计算目标位姿 ########
        print()
        logging.info(f'step [5-{refine_cnt}] , {PRINT_BLUE}move to reference pose again{PRINT_RESET}')
        if not debug_key(debug):
            return False
        # end if

        # 移动到参考位置
        is_ok = arm.set_pose(target_T_base_end)
        if not is_ok:
            logging.error(f"{PRINT_RED}move arm to reference pose failed. try next label.{PRINT_RESET}")
            return False
        # end if
    # end while

    # 达到最大细化次数时,计算目标位姿
    logging.info('reached max refine count.')

    # 计算定位偏差
    if show_locate_err and debug:
        curr_T_cam_tag = locate(cam_node=cam_node,
                               locator=locator,
                               debug_level=debug_level)
        if curr_T_cam_tag is None:
            logging.error('locate tag failed.')
            return False
        # end if
        logging.info(f'T_cam_tag: \n{PRINT_GREEN}{curr_T_cam_tag}{PRINT_RESET}')

        # 计算定位偏差
        pos_err, rot_err = compute_locate_error(reference_T_cam_tag, curr_T_cam_tag)
        logging.info(f'locate error at reference pose, pos_err(mm): {pos_err:.2f}, rot_err(deg): {rot_err:.2f}')
    # end if

    curr_T_base_end = arm.get_pose()
    for idx, delta_T_end in enumerate(delta_T_end_list):

        # 计算目标位姿
        base_T_base_end = curr_T_base_end @ delta_T_end
        logging.info(f'[6-{idx}] target T_base_end: \n{PRINT_GREEN}{base_T_base_end}{PRINT_RESET}')

        first_T_base_end = base_T_base_end @ first_T_end
        second_T_base_end = base_T_base_end @ second_T_end

        first_T_base_end = compute_valid_pose(raw_T_base_end=first_T_base_end,
                                              arm=arm,
                                              length=0.15,
                                              max_angle=15.0)

        second_T_base_end = compute_valid_pose(raw_T_base_end=second_T_base_end,
                                               arm=arm,
                                               length=0.15,
                                               max_angle=15.0)

        # 发布将要到达的位姿( 用于可视化 )
        arm_node.publish_pose(first_T_base_end)

        print()
        logging.info(f'step [6] tmpl [{idx}], {PRINT_BLUE}move to target pose{PRINT_RESET}')
        if not debug_key(debug):
            return False
        # end if

        # 移动到目标位姿
        is_ok = arm.set_pose(first_T_base_end, move_line=False)
        if not is_ok:
            logging.error(f"{PRINT_RED}move arm to target pose failed.{PRINT_RESET}")
            return False
        # end if

        # 往前戳一点,使夹爪碰到物体
        is_ok = arm.set_pose(second_T_base_end, move_line=False)  # True
        if not is_ok:
            logging.error(f"{PRINT_RED}move arm to target pose failed.{PRINT_RESET}")
            return False
        # end if

        # 回到目标位姿
        is_ok = arm.set_pose(first_T_base_end, move_line=False)
        if not is_ok:
            logging.error(f"{PRINT_RED}move arm to target pose failed.{PRINT_RESET}")
            return False
        # end if
    # end for

    return True
# end def execute


def run(T_end_cam: np.ndarray,
        tmpl_dict: Dict,
        arm: ArmWrapper,
        cam_node: CamNode,
        arm_node: TargetArmNode,
        locator: Locator,
        debug_level: int,
        debug: bool = False,
        stop_event: threading.Event = None):
    """
    循环执行 3D 目标任务
    Args:
        stop_event (threading.Event): 停止事件, 正常结束时设置此事件以通知主线程退出 spin 循环
    """

    while rclpy.ok():

        print()
        logging.info(f"{PRINT_GREEN}new loop {PRINT_RESET}")

        ######## 0. 拖动到检测位置 ########
        logging.info(f'step [0] , {PRINT_BLUE}drag arm to random detect pose{PRINT_RESET}')
        if not debug_key(True):
            break
        # end if

        is_ok = arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
        if not is_ok:
            logging.error(f"{PRINT_RED}set control mode failed.{PRINT_RESET}")
            break
        # end if
        is_position_mode = True

        while rclpy.ok():
            logging.info(f'press {PRINT_BLUE}[p]{PRINT_RESET} to switch to position mode, '
                         f'{PRINT_BLUE}[t]{PRINT_RESET} to switch to teach mode, '
                         f'{PRINT_BLUE}[q]{PRINT_RESET} to quit.')
            key = get_key()
            if key == 'p':
                is_ok = arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
                if not is_ok:
                    logging.error(f"{PRINT_RED}set control mode failed.{PRINT_RESET}")
                    break
                # end if
                is_position_mode = True
            elif key == 't':
                is_ok = arm.set_control_mode(ArmWrapper.ControlMode.TEACH)
                if not is_ok:
                    logging.error(f"{PRINT_RED}set control mode failed.{PRINT_RESET}")
                    break
                # end if
                is_position_mode = False
            elif key == 'q':
                if not is_position_mode:
                    is_ok = arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
                    if not is_ok:
                        logging.error(f"{PRINT_RED}set control mode failed.{PRINT_RESET}")
                        break
                    # end if
                # end if
                break
            # end if
        # end while

        is_ok = execute(T_end_cam=T_end_cam,
                        tmpl_dict=tmpl_dict,
                        arm=arm,
                        cam_node=cam_node,
                        arm_node=arm_node,
                        locator=locator,
                        debug_level=debug_level,
                        debug=debug)

        if not is_ok:
            logging.error(f"{PRINT_RED}target failed at current loop.{PRINT_RESET}")
            break
        # end if

    # end while

    # 通知主线程停止 spin 循环
    if stop_event is not None:
        stop_event.set()

    logging.info('run loop finished.')

# end def run


######################################################### 主函数 #########################################################


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument("--arm_index", type=int, default=0,
                        help="机械臂索引, 用于区分多机械臂系统")

    parser.add_argument("--cam_params_path", type=str, required=True,
                        help="相机参数文件的路径, 包含内参和畸变参数")

    parser.add_argument("--calib_handeye_path", type=str, required=True,
                        help="手眼标定文件的路径, 包含相机与机械臂的位姿关系")

    parser.add_argument("--tag_size", type=float, required=True,
                        help="标签的边长, 单位米")

    parser.add_argument("--tag_id", type=int, default=0,
                        help="标签的 ID, 用于区分多标签系统")

    parser.add_argument("--color_img_topic", type=str, required=True,
                        help="彩色图像的 ROS2 话题名称")

    parser.add_argument("--tmpl_dir", type=str, required=True,
                        help="模板文件的目录")

    parser.add_argument("--debug", action='store_true',
                        help="是否开启调试模式")

    args = parser.parse_args()

    arm_index = args.arm_index

    cam_params_path = args.cam_params_path
    calib_handeye_path = args.calib_handeye_path
    tag_size = args.tag_size
    tag_id = args.tag_id

    color_img_topic = args.color_img_topic
    if color_img_topic is None:
        logging.error("color_img_topic is not provided.")
        exit(0)
    # end if

    tmpl_dir = args.tmpl_dir
    if tmpl_dir is None:
        logging.error('no tmpl_dir specified, exiting')
        sys.exit(-1)
    # end if

    debug = args.debug
    debug_level = 0
    if debug is True:
        debug_level = 3
    # end if

    print()
    print(f'arm index: {PRINT_BLUE}{arm_index}{PRINT_RESET}')
    print(f"camera parameters file: {PRINT_BLUE}{cam_params_path}{PRINT_RESET}")
    print(f"handeye calib file: {PRINT_BLUE}{calib_handeye_path}{PRINT_RESET}")
    print(f"tag size: {PRINT_BLUE}{tag_size}{PRINT_RESET}")
    print(f"tag id: {PRINT_BLUE}{tag_id}{PRINT_RESET}")
    print(f"color image topic: {PRINT_BLUE}{color_img_topic}{PRINT_RESET}")
    print(f'load target template from: {PRINT_BLUE}{tmpl_dir}{PRINT_RESET}')
    print(f'enable debug mode: {PRINT_BLUE}{debug}{PRINT_RESET}')
    print(f'debug level: {PRINT_BLUE}{debug_level}{PRINT_RESET}')
    print()

    # 读取相机参数
    intrinsic, distortion = read_cam_params(cam_params_path)
    if intrinsic is None:
        exit(1)
    # end if

    # 读取手眼标定矩阵
    T_end_cam, _ = read_calib_handeye(calib_handeye_path)
    if T_end_cam is None:
        exit(1)
    # end if

    # 读取目标模板
    print()
    tmpl_dir = os.path.normpath(tmpl_dir)  # 规范化路径
    tmpl_dict = read_tmpl(tmpl_dir)
    if tmpl_dict is None:
        logging.error('read target tmpl failed.')
        sys.exit(-1)
    # end if

    # 创建机械臂对象
    arm = ArmWrapper(arm_index=arm_index)
    if not arm.is_connected():
        logging.error(f'{PRINT_RED}failed to connect to arm, exiting{PRINT_RESET}')   # 红色打印
        sys.exit(-1)
    # end if
    arm.set_speed_level(50)

    # 设置夹爪开合
    is_ok = arm.set_gripper_dist(0.07)
    if not is_ok:
        logging.error('set gripper initial position failed, exiting')
        sys.exit(-1)
    # end if
    time.sleep(0.5)
    is_ok = arm.set_gripper_dist(0.00)
    if not is_ok:
        logging.error('set gripper initial position failed, exiting')
        sys.exit(-1)
    # end if

    # 初始化定位器
    locator = Locator(intrinsic=intrinsic, distortion=distortion, tag_size=tag_size, tag_id=tag_id)

    # 初始化 ROS2 节点
    rclpy.init(args=None)

    cam_node = CamNode(img_topic_list=[color_img_topic])
    arm_node = TargetArmNode()

    # 线程停止事件: 子线程正常结束时设置此事件, 通知主线程退出 spin 循环
    stop_event = threading.Event()

    # 运行
    thd_run = threading.Thread(target=run,
                               args=(T_end_cam,
                                     tmpl_dict,
                                     arm,
                                     cam_node,
                                     arm_node,
                                     locator,
                                     debug_level,
                                     debug,
                                     stop_event)  # 传入停止事件
                               )
    thd_run.start()

    try:
        # 使用 spin_once 循环代替 rclpy.spin, 以便周期性检查子线程是否结束
        while rclpy.ok() and not stop_event.is_set():
            rclpy.spin_once(cam_node, timeout_sec=0.1)
            time.sleep(0.03)  # 避免 CPU 占用过高
        # end while

    except KeyboardInterrupt:
        logging.warning('interrupted by user (Ctrl+C)')
    finally:
        logging.info('shutting down ...')

        # 等待目标子线程结束
        thd_run.join(timeout=10.0)
        if thd_run.is_alive():
            logging.warning('run thread still alive after timeout, force proceeding.')

        # 销毁 ROS2 节点
        cam_node.destroy_node()
        arm_node.destroy_node()

        # 关闭 rclpy( 加保护避免 SIGINT handler 已抢先 shutdown 导致重复调用报错 )
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

        logging.info(f'{PRINT_YELLOW}shutdown complete.{PRINT_RESET}')

    # end try

# end if __name__ == '__main__'
