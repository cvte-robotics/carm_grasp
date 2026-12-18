# -*- coding: utf-8 -*-
"""
功能说明: 录制机械臂的行动模板文件, 包含机械臂末端位姿, 关节角, 夹爪距离

主要内容:
- save_action(arm, file_path): 读取机械臂当前状态保存为行动模板 JSON
    字段: T_base_end (4x4 位姿), joints (关节角列表), gripper_dist (夹爪距离)
- load_action(file_path): 读取行动模板 JSON，返回 (T_base_end, joints, gripper_dist)，失败返回 (None, None, None)
- 交互方式: 运行后通过键盘控制机械臂（q 退出 / z 位置模式 / x 拖动模式 / a 对齐 Z 轴 / > < 切换模板 / e 执行 / s 保存）

命令行参数:
  --arm_index  机械臂索引（默认 0）
  --ip                 机械臂 IP 地址（默认 10.42.0.101）
  --tmpl_dir   行动模板保存目录

依赖: 本工程 core.arm_wrapper、core.arm_utils
"""

import argparse
import os
import sys
import logging

logger = logging.getLogger(__name__)
import time
import json

from typing_extensions import List, Tuple

import numpy as np


# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET,
)
from core.arm_wrapper import ArmWrapper
from core.arm_utils import compute_axis_aligned_pose


######################################################### 全局变量 #########################################################


######################################################### 函数定义 #########################################################

def save_action(arm: ArmWrapper,
                file_path: str):
    """
    保存当前机械臂状态为一个行动模板, 包含机械臂末端位姿, 关节角, 夹爪距离
    Args:
        arm (ArmWrapper): 机械臂对象
        save_dir (str): 保存路径
    """

    # 获取机械臂末端位姿
    T_base_end = arm.get_pose()

    # 获取机械臂关节角
    joints = arm.get_joints()

    # 获取夹爪距离
    gripper_dist = arm.get_gripper_dist()

    data_dict = {
        'T_base_end': T_base_end.tolist(),
        'joints': joints,
        'gripper_dist': gripper_dist
    }

    logger.info(f'joints: {PRINT_GREEN}{joints}{PRINT_RESET} ...')

    # 保存模板数据
    with open(file_path, 'w') as f:
        json.dump(data_dict, f, indent=4)
    logger.info(f'saved action to: {PRINT_GREEN}{file_path}{PRINT_RESET}')
# end def save_action


def load_action(file_path: str) -> Tuple[np.ndarray, List[float], float]:
    """
    从模板文件中加载一个行动模板, 包含机械臂末端位姿, 关节角, 夹爪距离
    Args:
        file_path (str): 模板文件路径

    Returns:
        (Tuple[np.ndarray, List[float], float]): 机械臂末端位姿, 关节角, 夹爪距离
    """

    if not os.path.exists(file_path):
        logger.warning(f'{PRINT_YELLOW}action tmpl file not found: {file_path}{PRINT_RESET}')
        return None, None, None
    # end if

    try:
        with open(file_path, 'r') as f:
            data_dict = json.load(f)
    except Exception as e:
        logger.warning(f'{PRINT_YELLOW}failed to load action from file: {file_path}, error: {e}{PRINT_RESET}')
        return None, None, None
    # end try

    if 'T_base_end' not in data_dict or 'joints' not in data_dict or 'gripper_dist' not in data_dict:
        logger.error(f"{PRINT_RED}invalid action tmpl file: {file_path}, missing required fields 'T_base_end'/'joints'/'gripper_dist'{PRINT_RESET}")
        return None, None, None
    # end if

    T_base_end = np.array(data_dict['T_base_end'])
    joints = data_dict['joints']
    gripper_dist = data_dict['gripper_dist']

    return T_base_end, joints, gripper_dist
# end def load_action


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

    parser.add_argument("--tmpl_dir", type=str,
                        help="保存模板文件的目录")

    args = parser.parse_args()

    # 解析参数
    arm_index = args.arm_index
    ip = args.ip

    tmpl_dir = args.tmpl_dir
    if tmpl_dir is None:
        logger.error('no tmpl_dir specified, exiting')
        exit(1)
    # end if

    print()
    print(f'arm index: {PRINT_BLUE}{arm_index}{PRINT_RESET}')
    print(f'arm ip: {PRINT_BLUE}{ip}{PRINT_RESET}')
    print(f'action template will be saved to: {PRINT_GREEN}{tmpl_dir}{PRINT_RESET}')
    print()

    # 创建模板文件夹
    tmpl_dir = os.path.normpath(tmpl_dir)
    os.makedirs(tmpl_dir, exist_ok=True)

    # 创建机械臂对象
    arm = ArmWrapper(ip=ip, arm_index=arm_index)
    if not arm.is_connected():
        logger.error(f'{PRINT_RED}failed to connect to arm, exiting {PRINT_RESET}')
        exit(1)
    # end if
    # arm.set_speed_level(10)

    # 主循环
    print()
    logger.info(f'use keyboard to control: \n{PRINT_BLUE}'
                 f'  q: 退出 \n'
                 f'  z: 位置控制模式 \n'
                 f'  x: 拖动模式 \n'
                 f'  a: 对齐 arm_end z 轴到 arm_base -z 轴 \n'
                 f'  >: 转到下一个模板 \n'
                 f'  <: 转到上一个模板 \n'
                 f'  e: 执行当前模板 \n'
                 f'  s: 保存当前模板 \n'
                 f'  d: 删除当前模板 \n{PRINT_RESET}')

    current_tmpl_idx = 0
    while True:

        print()
        key = input(f'press: ')
        if key is None:
            time.sleep(0.03)
            continue
        # end if
        logger.info(f'you pressed: [{key}]')

        if key == 'q':
            logger.info(f'{PRINT_BLUE}exit program ...{PRINT_RESET}')
            break
        # end if

        if key == 'z':
            logger.info(f'{PRINT_BLUE}切换到位置控制模式 ...{PRINT_RESET}')
            is_ok = arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
            if not is_ok:
                logger.warning(f'{PRINT_YELLOW}切换到位置控制模式失败{PRINT_RESET}')
            # end if
            print()
        # end if

        if key == 'x':
            logger.info(f'{PRINT_BLUE}切换到拖动模式 ...{PRINT_RESET}')
            is_ok = arm.set_control_mode(ArmWrapper.ControlMode.TEACH)
            if not is_ok:
                logger.warning(f'{PRINT_YELLOW}切换到拖动模式失败{PRINT_RESET}')
            # end if
            print()
        # end if

        if key == 'a':
            logger.info(f'{PRINT_BLUE}开始对齐 arm_end z 轴到 arm_base -z 轴 ...{PRINT_RESET}')

            T_base_end = arm.get_pose()
            target_T_base_end = compute_axis_aligned_pose(T_base_end, base_axis_idx=-3, obj_axis_idx=3)
            if target_T_base_end is None:
                continue
            # end if

            logger.info(f'尝试移动到 T_base_end:\n{target_T_base_end}')
            is_ok = arm.set_pose(target_T_base_end)
            if not is_ok:
                logger.warning('移动到 T_base_end 失败')
            # end if
            print()
        # end if

        file_path = os.path.join(tmpl_dir, f'{current_tmpl_idx}.json')

        if key == '.':   # 注意: 键盘上是 > 键, 但是输入时是 . 键
            if not os.path.exists(file_path):
                logger.warning(f'{PRINT_YELLOW}当前模板未找到, idx: [{current_tmpl_idx}], 无法转到下一个模板{PRINT_RESET}')
                continue
            # end if

            current_tmpl_idx += 1
            logger.info(f'{PRINT_BLUE}转到下一个模板, idx: [{current_tmpl_idx}]{PRINT_RESET}')
        # end if

        if key == ',':   # 注意: 键盘上是 < 键, 但是输入时是 , 键
            if current_tmpl_idx == 0:
                logger.warning(f'{PRINT_YELLOW}已经是第一个模板, 无法返回{PRINT_RESET}')
                continue
            # end if

            current_tmpl_idx -= 1
            logger.info(f'{PRINT_BLUE}转到上一个模板, idx: [{current_tmpl_idx}]{PRINT_RESET}')
        # end if

        if key == 'e':
            logger.info(f'{PRINT_BLUE}执行当前模板, idx: [{current_tmpl_idx}]{PRINT_RESET}')

            if not os.path.exists(file_path):
                logger.warning(f'{PRINT_YELLOW}当前模板未找到, idx: [{current_tmpl_idx}]{PRINT_RESET}')
                continue
            # end if

            T_base_end, joints, gripper_dist = load_action(file_path)

            logger.info(f'尝试执行当前模板, idx: [{current_tmpl_idx}] ...{PRINT_RESET}')
            is_ok = arm.set_joints(joints)
            if not is_ok:
                logger.warning(f'{PRINT_YELLOW}移动到模板关节位置失败{PRINT_RESET}')
                continue
            # end if

            # arm.set_speed_level(10)  # 设置较慢的速度, 以免执行模板时机械臂运动过快

            is_ok = arm.set_control_mode(ArmWrapper.ControlMode.POSITION)
            if not is_ok:
                logger.warning(f'{PRINT_YELLOW}切换到位置控制模式失败{PRINT_RESET}')
                continue
            # end if

            is_ok = arm.set_gripper_dist(gripper_dist)
            if not is_ok:
                logger.warning(f'{PRINT_YELLOW}移动到模板夹爪距离失败{PRINT_RESET}')
                continue
            # end if
        # end if

        if key == 's':
            logger.info(f'{PRINT_BLUE}保存模板, idx: [{current_tmpl_idx}]{PRINT_RESET}')

            file_path = os.path.join(tmpl_dir, f'{current_tmpl_idx}.json')
            save_action(arm, file_path)
        # end if

        if key == 'd':
            logger.info(f'{PRINT_BLUE}删除模板, idx: [{current_tmpl_idx}]{PRINT_RESET}')

            file_path = os.path.join(tmpl_dir, f'{current_tmpl_idx}.json')
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f'{PRINT_BLUE}已删除模板, idx: [{current_tmpl_idx}]{PRINT_RESET}')
            else:
                logger.warning(f'{PRINT_RED}模板未找到, idx: [{current_tmpl_idx}]{PRINT_RESET}')
            # end if
        # end if
    # end while

# end if __name__ == '__main__'
