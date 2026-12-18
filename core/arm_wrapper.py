"""
自研机械臂 CARM 控制器封装类

对 CARM 机械臂 Python SDK (import carm) 的高层封装，屏蔽底层接口差异，
后续适配其他机械臂时只需修改该类的实现。

主要内容:
- 类 ArmWrapper:
  - 内嵌 ControlMode 枚举: IDLE(0) 空闲 / POSITION(1) 位置控制 / MIT(2) 力矩-阻抗-轨迹 / TEACH(3) 拖动 / PF(4) 力位混合
  - 连接与初始化: __init__(ip, control_mode, speed_level, arm_index)，支持多机械臂（arm_index）
  - 状态读取: get_joints()、get_pose()、get_gripper_dist()、get_external_force()、get_torques()
  - 控制接口: set_control_mode()、set_speed_level()、set_joints()、set_pose()、set_gripper_dist()
  - 运动学: forward_kinematics()、inverse_kinematics()
  - 静态转换工具: array_to_matrix()（[tx,ty,tz,qx,qy,qz,qw] -> 4x4）、matrix_to_array()（4x4 -> [tx,ty,tz,qx,qy,qz,qw]）

依赖:
  - carm（自研机械臂 Python API）、NumPy、transforms3d、typing_extensions
  - 本工程 core.utils（打印颜色常量）
"""

import logging

logger = logging.getLogger(__name__)
import time

import transforms3d
import numpy as np

from typing_extensions import List, Tuple

# 自研机械臂 CARM 的 Python API
import carm

# 导入本工程的模块
from .utils import PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET


######################################################### 类定义 #########################################################


class ArmWrapper:
    """ 
    机械臂控制封装类( 后续适配其他机械臂时, 只需要修改该类的实现即可, 不需要修改其他代码 )
    """

    class ControlMode:
        """机械臂控制模式枚举类"""

        IDLE = 0
        """空闲模式"""

        POSITION = 1
        """位置控制模式"""

        MIT = 2
        """力矩-阻抗-轨迹模式"""

        TEACH = 3
        """拖动模式"""

        PF = 4
        """力位混合模式"""
    # end class ControlMode

    def __init__(self,
                 ip: str = "10.42.0.101",
                 control_mode: int = ControlMode.POSITION,
                 speed_level: int = 50,
                 arm_index: int = 0) -> None:
        """
        构造函数    
        Args:
            ip (str): 机械臂的 IP 地址
            control_mode (int): 机械臂的控制模式, 0: 空闲模式, 1: 位置控制模式, 2: MIT 模式, 3: 拖动模式, 4: PF 模式
            speed_level (int): 机械臂的速度等级, 范围为 1~100, 数值越大速度越快
            arm_index (int): 机械臂的索引号, 用于区分多机械臂, 默认值为 0
        """

        self.init_speed_level = speed_level
        """机械臂的初始速度等级"""

        # 如果是 arm64 平台, 则使用本地 IP 地址连接机械臂, 127.0.0.1
        import platform
        if platform.machine() == 'aarch64':
            ip = '127.0.0.1'
            logger.info(f'Running on arm64 platform, using local IP address: {PRINT_GREEN}{ip}{PRINT_RESET}')
        # end if

        # 初始化 CARM
        self.arm = carm.Carm(addr=ip, arm_index=arm_index)
        # logger.info(f'SDK version: {PRINT_GREEN}{self.arm.version}{PRINT_RESET}')

        self.arm.set_ready()  # 使能机械臂
        self.arm.set_control_mode(control_mode)  # 设置机械臂控制模式
        self.set_speed_level(speed_level)

        self.zero_joints = [0] * len(self.get_joints())
        """机械臂的关节零点"""

        logger.info(f'Arm has {PRINT_GREEN}{len(self.zero_joints)}{PRINT_RESET} joints.')

        limits = self.arm.get_limits()
        self.joints_lower = limits.get('limit_lower', [])
        self.joints_upper = limits.get('limit_upper', [])

        logger.info(f'Joint lowwer limits: {PRINT_GREEN}{self.joints_lower}{PRINT_RESET}, '
                     f'upper limits: {PRINT_GREEN}{self.joints_upper}{PRINT_RESET}')

        logger.info(f'{PRINT_GREEN}Arm initialized.{PRINT_RESET}')
    # end def __init__

    def __del__(self):
        """析构函数"""
        # Python 解释器退出阶段可能导致模块被卸载,析构里只做尽力清理并忽略异常
        try:
            if hasattr(self, 'arm') and self.arm is not None:
                try:
                    self.set_speed_level(self.init_speed_level)  # 恢复机械臂初始速度等级
                except Exception:
                    pass

                try:
                    self.arm.disconnect()  # 断开机械臂连接
                except Exception:
                    pass

                logger.info(f'{PRINT_GREEN}Arm disconnected.{PRINT_RESET}')
        except Exception:
            pass
    # end def __del__

    def is_connected(self) -> bool:
        """
        检查机械臂是否连接  
        Returns:
            (bool): 机械臂是否连接
        """

        return self.arm.is_connected()
    # end def is_connected

    def set_control_mode(self, control_mode: int) -> bool:
        """
        设置机械臂的控制模式    
        Args:
            control_mode (int): 机械臂的控制模式, 0: 空闲模式, 1: 位置控制模式, 2: MIT 模式, 3: 拖动模式, 4: PF 模式
        Returns:
            (bool): 是否设置成功
        """

        logger.info(f'Setting control mode to: {PRINT_GREEN}[{control_mode}]{PRINT_RESET} ...')

        return self.arm.set_control_mode(control_mode)
    # end def set_control_mode

    def set_speed_level(self, speed_level: int) -> bool:
        """
        设置机械臂的速度等级    
        Args:
            speed_level (int): 速度等级, 范围为 1~100, 数值越大速度越快
        Returns:
            (bool): 是否设置成功
        """

        logger.info(f'Setting speed level to: {PRINT_GREEN}[{speed_level}]{PRINT_RESET} ...')

        return self.arm.set_speed_level(float(speed_level) / 10.0, 20)
    # end def set_speed_level

    def get_joints(self) -> List[float]:
        """
        获取机械臂的关节角度
        Returns:
            (List[float]): 机械臂的关节角度列表,单位: rad
        """

        joints = [float(v) for v in self.arm.joint_pos]  # 返回值为 List[float]

        return joints
    # end def get_joints

    def get_pose(self) -> np.ndarray:
        """
        获取机械臂的位姿    
        Returns:
            (np.ndarray): 从机械臂末端到机械臂基座的欧式变换矩阵 T_base_end, 4*4 
        """

        pose = self.arm.cart_pose  # 返回值为 List[float], 长度为7, [tx, ty, tz, qx, qy, qz, qw]
        T_base_end = self.array_to_matrix(pose)

        return T_base_end
    # end def get_pose

    def get_gripper_dist(self) -> float:
        """
        获取机械爪的夹持距离
        Returns:
            (float): 机械爪的夹持距离( 单位: 米 )
        """

        dist = self.arm.gripper_pos

        return dist
    # end def get_gripper_dist

    def get_external_force(self) -> List[float]:
        """
        获取机械臂末端的外部力信息    
        Returns:
            (List[float]): 机械臂末端的外部力列表 [fx, fy, fz, tx, ty, tz], 前三个元素为力的分量( 单位: N ), 后三个元素为力矩的分量( 单位: N*m )
        """

        force_info = self.arm.cart_external_force  # 返回值为 List[float], [fx, fy, fz, tx, ty, tz]

        return force_info
    # end def get_external_force

    # def get_torques(self) -> List[float]:
    #     """
    #     获取机械臂各关节的力矩信息( 通过电流计算得到 )
    #     Returns:
    #         (List[float]): 机械臂各关节的力矩列表, 单位: N*m
    #     """

    #     torque_list = self.arm.joint_external_tau  # 返回值为 List[float]

    #     return torque_list
    # # end def get_torques

    def get_torques(self,
                    joint_pos_list: List[float] = None) -> List[float]:
        """
        获取机械臂各关节的静态力矩信息( 通过重力及负载计算得到 )    
        Args:
            joint_pos_list (List[float]): 机械臂各关节的角度列表, 长度为机械臂关节数, 若为 None 则使用机械臂当前的关节角度
        Returns:
            (List[float]): 机械臂各关节的静态力矩列表, 单位: N*m
        """

        if joint_pos_list is None:
            joint_pos_list = self.get_joints()
        # end if

        joint_val_list = [0] * len(joint_pos_list)  # 关节速度列表, 全部为0
        joint_acc_list = [0] * len(joint_pos_list)  # 关节加速度列表, 全部为0

        is_ok = self.arm.set_low_mode(True)  # 进入底层控制接口
        if not is_ok:
            logger.error(f'{PRINT_RED}Failed to set_low_mode true{PRINT_RESET}')
            return []
        # end if

        time.sleep(0.5)  # 需要等待一段时间

        result = self.arm.low_get_dynamics(joint_pos_list, joint_val_list, joint_acc_list)

        is_ok = self.arm.set_low_mode(False)  # 退出底层控制接口
        time.sleep(0.5)  # 需要等待一段时间
        if not is_ok:
            logger.error(f'{PRINT_RED}Failed to set_low_mode false{PRINT_RESET}')
            return []
        # end if

        if not result[0]:
            logger.error(f'{PRINT_RED}Failed to get dynamics info{PRINT_RESET}')
            return []
        # end if

        torque_list = result[4]  # 返回值为 List[float], 机械臂各关节的力矩列表, 单位: N*m

        return torque_list
    # end def get_torques

    def set_joints(self,
                   target_joints: List[float],
                   desire_time: float = -1,
                   move_line: bool = False,
                   th_joint_err: float = 0.1) -> bool:
        """
        设置机械臂的关节角度     
        Args:
            target_joints (List[float]): 目标机械臂的关节角度列表, 单位: rad, 长度为机械臂关节数
            desire_time (float): 期望的运动时间, 单位( 秒 ), 默认值为-1表示使用机械臂默认速度, 当 move_line=True 时, 该参数会被忽略
            move_line (bool): 是否进行直线运动, 默认值为 False
            th_joint_err (float): 关节角度误差阈值, 单位: deg, 默认值为 0.1
        Returns:
            (bool): 设置是否成功
        """

        assert len(target_joints) == len(self.zero_joints), \
            f"target_joints length ({len(target_joints)}) must match the the arm joints length ({len(self.zero_joints)})."

        # 检查目标关节角度是否在机械臂的关节角度范围内
        for i, joint in enumerate(target_joints):
            if joint < self.joints_lower[i] or joint > self.joints_upper[i]:
                logger.error(f'Joint {i} angle {joint:.3f} rad is out of range [{self.joints_lower[i]:.3f}, {self.joints_upper[i]:.3f}] rad.')
                return False
            # end if
        # end for

        def print_state_info():
            logger.warning(f'{PRINT_YELLOW}init joints: {self.get_joints()}, target joints: {target_joints}{PRINT_RESET}')
        # end def print_state_info

        t = time.time()

        if move_line:
            is_ok = self.arm.move_line_joint(target_joints)
            if not is_ok:
                logger.error(f'{PRINT_RED}Failed to [move_line_joint]{PRINT_RESET}')
            # end if
        else:
            is_ok = self.arm.move_joint(target_joints, desire_time)
            if not is_ok:
                logger.error(f'{PRINT_RED}Failed to [move_joint]{PRINT_RESET}')
            # end if
        # end if

        logger.info(f'call sdk [move_joint/move_line_joint] cost time( ms ): {(time.time() - t) * 1000:.1f}')
        t = time.time()

        if not is_ok:
            print_state_info()
            return False
        # end if

        # 检查是否到达目标关节角度
        try_cnt = 0
        is_ok = False
        while try_cnt < 40:
            current_joints = self.get_joints()
            max_joint_error = max(abs(np.array(current_joints) - np.array(target_joints)))  # 关节角度误差, 单位: deg

            # logger.info(f'{PRINT_GREEN}joint error( deg ): {joint_error:.3f}{PRINT_RESET}')

            if max_joint_error > th_joint_err * np.pi / 360.0:  # 关节角度误差大于阈值
                try_cnt += 1
                time.sleep(0.05)
            else:
                is_ok = True
                break
            # end if
        # end while

        logger.info(f'joint check: {try_cnt} iters, {(time.time()-t)*1000:.1f} ms, '
                     f'final_err(deg): {max_joint_error*180/np.pi:.4f}, th={th_joint_err}')
        # current_joints = self.get_joints()
        # max_joint_error = max(abs(np.array(current_joints) - np.array(target_joints)))  # 关节角度误差, 单位: deg
        # is_ok = max_joint_error <= th_joint_err * np.pi / 180.0

        if not is_ok:
            delta_joints = np.array(current_joints) - np.array(target_joints)
            logger.error(f'{PRINT_RED}Failed to reach target joints: {target_joints}, '
                          f'delta joints( deg ): {(delta_joints * 180.0 / np.pi).tolist()}{PRINT_RESET}')
            return False
        # end if

        return True
    # end def set_joints

    def set_pose(self,
                 T_base_end: np.ndarray,
                 desire_time: float = -1,
                 ref_joints: List[float] = None,
                 move_line: bool = False,
                 th_pos_err: float = 1.0,
                 th_rot_err: float = 0.5) -> bool:
        """ 
        设置机械臂的位姿        
        Args:
            T_base_end (np.ndarray): 目标机械臂的位姿矩阵, 4*4 的齐次变换矩阵
            desire_time (float): 期望的运动时间, 单位( 秒 ), 默认值为-1表示使用机械臂默认速度, 当 move_line=True 时, 该参数会被忽略
            ref_joints (List[float]): 机械臂的参考关节角度列表, 长度为机械臂关节数, 若为 None 则使用机械臂当前的关节角度
            move_line (bool): 是否进行直线运动, 默认值为 False
            th_pos_err (float): 位置误差阈值, 单位: mm, 默认值为 1.0
            th_rot_err (float): 旋转误差阈值, 单位: deg, 默认值为 0.5
        Returns:
            (bool): 设置是否成功
        """

        t = time.time()

        init_joints = self.get_joints()
        target_pose = self.matrix_to_array(T_base_end)
        if ref_joints is None:
            ref_joints = init_joints
        # end if

        def print_state_info():
            logger.warning(f'{PRINT_YELLOW}ref joints: {ref_joints}, target pose: {target_pose}{PRINT_RESET}')
        # end def print_state_info

        # 检查能否逆运动学求解出关节角度, 若不能求解则直接返回失败
        ik_joints = self.inverse_kinematics([T_base_end], [ref_joints])[0]
        if len(ik_joints) == 0:
            return False
        # end if

        logger.info(f'Inverse kinematics cost time( ms ): {(time.time() - t) * 1000:.1f}')
        t = time.time()

        # 检查目标关节角度是否在机械臂的关节角度范围内
        for i, joint in enumerate(ik_joints):
            if joint < self.joints_lower[i] or joint > self.joints_upper[i]:
                logger.error(
                    f'{PRINT_RED}Joint {i} angle {joint:.3f} rad is out of range [{self.joints_lower[i]:.3f}, {self.joints_upper[i]:.3f}] rad.{PRINT_RESET}')
                print_state_info()
                return False
            # end if
        # end for

        # init_T_base_end = self.get_pose()

        # if move_line:
        #     is_ok = self.arm.move_line_pose(target_pose)
        #     if not is_ok:
        #         logger.error(f'{PRINT_RED}Failed to [move_line_pose]{PRINT_RESET}')
        # else:
        #     is_ok = self.set_joints(ik_joints, desire_time=desire_time)
        # # end if

        if move_line:
            is_ok = self.arm.move_line_pose(target_pose)
            if not is_ok:
                logger.error(f'{PRINT_RED}Failed to [move_line_pose]{PRINT_RESET}')
            # end if

            # is_ok = self.arm.move_flow_pose(target_pose)
            # if not is_ok:
            #     logger.error(f'{PRINT_RED}Failed to [move_flow_pose]{PRINT_RESET}')
            # # end if
        else:
            is_ok = self.set_joints(ik_joints, desire_time=desire_time, th_joint_err=th_rot_err)
        # end if

        logger.info(f'call self.set_joints / sdk [move_flow_pose] cost time( ms ): {(time.time() - t) * 1000:.1f}')
        t = time.time()

        if not is_ok:
            print_state_info()
            return False
        # end if

        def pose_diff(T1: np.ndarray, T2: np.ndarray) -> Tuple[float, float]:
            """
            计算两个位姿矩阵之间的位置误差和旋转误差    
            Args:
                T1 (np.ndarray): 位姿矩阵1, 4*4 的齐次变换矩阵
                T2 (np.ndarray): 位姿矩阵2, 4*4 的齐次变换矩阵
            Returns:
                (float, float): 位置误差( mm ), 旋转误差( deg )
            """

            position_error = (T1[:3, 3] - T2[:3, 3]) * 1000  # 位置误差, 单位: mm

            delta_R = T1[:3, :3] @ T2[:3, :3].T
            angle_error = abs(transforms3d.axangles.mat2axangle(delta_R)[1] * 180 / np.pi)  # 旋转误差角度, 单位: 度

            return position_error, angle_error
        # end def pose_diff

        # 检查是否到达目标位姿
        try_cnt = 0
        is_ok = False
        t = time.time()
        while try_cnt < 40:

            curr_pose = self.get_pose()

            # position_diff, angle_diff = pose_diff(init_T_base_end, curr_pose)
            position_error, angle_error = pose_diff(T_base_end, curr_pose)

            # logger.info(f'{PRINT_GREEN}position error( mm ): {position_error:.3f}, angle error( deg ): {angle_error:.3f}{PRINT_RESET}')

            if np.linalg.norm(position_error) > th_pos_err or angle_error > th_rot_err:  # 位置误差大于阈值 or 旋转误差大于阈值
                try_cnt += 1
                time.sleep(0.05)
            else:
                is_ok = True
                break
            # end if

            # if try_cnt > 10:
            #     if np.linalg.norm(position_diff) < 0.5 and angle_diff < 0.5:  # 位姿变化很小, 说明机械臂可能卡住了
            #         logger.error(f'{PRINT_RED}Arm may be stuck, position diff( mm ): {position_diff}, angle diff( deg ): {angle_diff:.3f}{PRINT_RESET}')
            #         print_state_info()
            #         return False
            #     # end if
            # # end if
        # end while

        logger.info(f'pose check cost time( ms ): {(time.time() - t) * 1000:.1f}')

        # position_error, angle_error = pose_diff(T_base_end, self.get_pose())
        # is_ok = np.linalg.norm(position_error) <= th_pos_err and angle_error <= th_rot_err

        if not is_ok:
            logger.error(f'{PRINT_RED}Failed to reach target pose, '
                          f'position error( mm ): {position_error}, angle error( deg ): {angle_error:.3f}{PRINT_RESET}, '
                          f'curr_joints: {self.get_joints()}, '
                          f'curr_pose: {self.matrix_to_array(self.get_pose())}')
            print_state_info()
            return False
        # end if

        return True
    # end def set_pose

    def set_gripper_dist(self,
                         target_dist: float,
                         grip_force: float = 25,
                         th_dist_err: float = -1.0) -> bool:
        """
        设置机械爪的夹持距离
        Args:
            target_dist (float): 两个爪指之间的目标夹持距离, 范围为 0.0~0.08 米
            grip_force (float): 机械爪的夹持力, 范围为 0.0~100.0 N
            th_dist_err (float): 夹持距离误差阈值( 单位: 米 ), 默认值为 -1.0, 如果该值小于等于0, 则不进行结果检查, 直接返回成功
        Returns:
            (bool): 是否设置成功
        """

        is_ok = self.arm.set_gripper(target_dist, grip_force)

        if not is_ok:
            logger.error(f'Failed to send set gripper command to arm sdk: target_dist: {target_dist}, grip_force: {grip_force}')
            return False
        # end if

        current_dist = self.get_gripper_dist()
        dist_err = abs(current_dist - target_dist)
        if th_dist_err > 0 and dist_err > th_dist_err:
            logger.error(f'Gripper distance( m ) error is too large: {dist_err:.4f}, target: {target_dist:.4f}, current: {current_dist:.4f}')
            return False
        # end if

        return True
    # end def set_gripper_dist

    def forward_kinematics(self,
                           joints_list: List[List[float]]) -> List[np.ndarray]:
        """
        批量计算正运动学并统一转换为 T_base_end 矩阵.

        Args:
            joints_list (List[List[float]]): 非空的 N*关节数角度列表. 单位为 rad. 
                如果有关节角度超出机械臂的关节角度范围, 则会返回空的位姿矩阵列表, 并在日志中打印错误信息.
        Returns:
            (List[np.ndarray]): N 个 4*4 齐次变换矩阵.
        """
        if len(joints_list) == 0:
            logger.error('joints_list 不能为空')
            return []
        # end if

        # 检查目标关节角度是否在机械臂的关节角度范围内
        for i, joints in enumerate(joints_list):
            for j, joint in enumerate(joints):
                if joint < self.joints_lower[j] or joint > self.joints_upper[j]:
                    logger.error(f'joints_list[{i}][{j}] = {joint:.3f} rad '
                                  f'is out of range [{self.joints_lower[j]:.3f}, {self.joints_upper[j]:.3f}] rad.')
                    return []
                # end if
            # end for
        # end for

        pose_list = self.arm.forward_kine(joints_list)
        T_list = [None] * len(pose_list)
        for i, pose in enumerate(pose_list):
            if len(pose) == 0:
                logger.warning(f'Failed to compute forward kinematics for joints_list[{i}] = {joints_list[i]}')
                continue
            # end if
            T_list[i] = self.array_to_matrix(pose)
        # end for

        return T_list
    # end def forward_kinematics

    def inverse_kinematics(self,
                           T_base_end_list: List[np.ndarray],
                           ref_joints_list: List[List[float]] = None) -> List[List[float]]:
        """
        逆运动学计算( 机械臂的末端位姿 --> 机械臂的各关节的角度 )    
        Args:
            T_base_end_list (List[np.ndarray]): 机械臂的位姿矩阵列表 N*4*4
            ref_joints_list (List[List[float]]): 机械臂的参考关节角度列表, N*6, 若为 None 则使用机械臂当前的关节角度
        Returns:
            (List[List[float]]): 计算得到的机械臂关节角度列表,长度为 N, 对于逆解失败的位姿, 列表中对应位置为 []
        """

        if ref_joints_list is None:
            ref_joints = self.get_joints()
            ref_joints_list = [ref_joints] * len(T_base_end_list)
        else:
            assert len(ref_joints_list) == len(T_base_end_list), "length of ref_joints_list must match length of T_base_end_list."
        # end if

        pose_list = []
        for T in T_base_end_list:
            pose = self.matrix_to_array(T)
            pose_list.append(pose)
        # end for

        joints_list = self.arm.inverse_kine(pose_list, ref_joints_list)
        for idx, joints in enumerate(joints_list):
            if len(joints) == 0:
                logger.warning(f'Failed to compute inverse kinematics for pose idx: {PRINT_YELLOW}{idx}{PRINT_RESET}')
                logger.warning(f'{PRINT_YELLOW}ref joints: {ref_joints_list[idx]}, target pose: {pose_list[idx]}{PRINT_RESET}')
            # end if
        # end for

        return joints_list
    # end def inverse_kinematics

    @staticmethod
    def array_to_matrix(pose: List[float]) -> np.ndarray:
        """
        将位姿列表转换为位姿矩阵    
        Args:
            pose (List[float]): 位姿列表 [tx, ty, tz, qx, qy, qz, qw]
        Returns:
            (np.ndarray): 位姿矩阵, 4*4 的齐次变换矩阵
        """

        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = np.array(pose[:3])
        q = [pose[6], pose[3], pose[4], pose[5]]  # 转换为 [qw, qx, qy, qz]
        T[:3, :3] = transforms3d.quaternions.quat2mat(q)

        return T
    # end def array_to_matrix

    @staticmethod
    def matrix_to_array(T: np.ndarray) -> List[float]:
        """
        将位姿矩阵转换为位姿列表    
        Args:
            T (np.ndarray): 位姿矩阵, 4*4 的齐次变换矩阵
        Returns:
            (List[float]): 位姿列表 [tx, ty, tz, qx, qy, qz, qw]
        """

        p = T[:3, 3].tolist()
        q = transforms3d.quaternions.mat2quat(T[:3, :3]).tolist()  # 将旋转矩阵转换为四元数 [qw, qx, qy, qz]
        pose = [p[0], p[1], p[2], q[1], q[2], q[3], q[0]]  # 四元数和位置 tx, ty, tz, qx, qy, qz, qw

        return pose
    # end def matrix_to_array
# end class ArmWrapper
