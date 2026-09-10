"""
自研机械臂 CARM 控制器封装类
"""

import logging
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
            logging.info(f'Running on arm64 platform, using local IP address: {PRINT_GREEN}{ip}{PRINT_RESET}')
        # end if

        # 初始化 CARM
        self.arm = carm.Carm(addr=ip, arm_index=arm_index)

        self.arm.set_ready()  # 使能机械臂
        self.arm.set_control_mode(control_mode)  # 设置机械臂控制模式
        self.set_speed_level(speed_level)

        self.init_joints = [0] * len(self.get_joints())
        """机械臂的初始关节角度"""

        logging.info(f'Arm has {PRINT_GREEN}{len(self.init_joints)}{PRINT_RESET} joints.')

        logging.info(f'{PRINT_GREEN}Arm initialized.{PRINT_RESET}')
    # end def __init__

    def __del__(self):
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

                logging.info(f'{PRINT_GREEN}Arm disconnected.{PRINT_RESET}')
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

        logging.info(f'Setting control mode to: {PRINT_GREEN}[{control_mode}]{PRINT_RESET} ...')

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

        logging.info(f'Setting speed level to: {PRINT_GREEN}[{speed_level}]{PRINT_RESET} ...')

        return self.arm.set_speed_level(float(speed_level) / 10.0, 20)
    # end def set_speed_level

    def get_joints(self) -> List[float]:
        """
        获取机械臂的关节角度
        Returns:
            (List[float]): 机械臂的关节角度列表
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

    def set_joints(self,
                   target_joints: List[float],
                   desire_time: float = -1,
                   move_line: bool = False,
                   th_joint_err: float = 0.1) -> bool:
        """
        设置机械臂的关节角度     
        Args:
            target_joints (List[float]): 目标机械臂的关节角度列表
            desire_time (float): 期望的运动时间, 单位( 秒 ), 默认值为-1表示使用机械臂默认速度, 当 move_line=True 时, 该参数会被忽略
            move_line (bool): 是否进行直线运动, 默认值为 False
            th_joint_err (float): 关节角度误差阈值, 单位: deg, 默认值为 0.1
        Returns:
            (bool): 设置是否成功
        """

        assert len(target_joints) == len(self.init_joints), \
            f"target_joints length ({len(target_joints)}) must match the the arm joints length ({len(self.init_joints)})."

        if move_line:
            is_ok = self.arm.move_line_joint(target_joints)
        else:
            is_ok = self.arm.move_joint(target_joints, desire_time)
        # end if

        if not is_ok:
            logging.error(f'Failed to send joints to arm sdk: {target_joints}')
            return False
        # end if

        # 检查是否到达目标关节角度
        try_cnt = 0
        is_ok = False
        while try_cnt < 10:
            current_joints = self.get_joints()
            max_joint_error = max(abs(np.array(current_joints) - np.array(target_joints)))  # 关节角度误差, 单位: deg

            # logging.info(f'{PRINT_GREEN}joint error( deg ): {joint_error:.3f}{PRINT_RESET}')

            if max_joint_error > th_joint_err:  # 关节角度误差大于阈值
                try_cnt += 1
                time.sleep(0.5)
            else:
                is_ok = True
                break
            # end if
        # end while

        if not is_ok:
            delta_joints = np.array(current_joints) - np.array(target_joints)
            logging.error(f'{PRINT_RED}Failed to reach target joints, '
                          f'delta joints( deg ): {delta_joints}{PRINT_RESET}')
            return False
        # end if

        return True
    # end def set_joints

    def set_pose(self,
                 T_base_end: np.ndarray,
                 move_line: bool = False,
                 th_pos_err: float = 1.0,
                 th_rot_err: float = 1.0) -> bool:
        """ 
        设置机械臂的位姿        
        Args:
            T_base_end (np.ndarray): 目标机械臂的位姿矩阵, 4*4 的齐次变换矩阵
            move_line (bool): 是否进行直线运动, 默认值为 False
            th_pos_err (float): 位置误差阈值, 单位: mm, 默认值为 1.0
            th_rot_err (float): 旋转误差阈值, 单位: deg, 默认值为 1.0
        Returns:
            (bool): 设置是否成功
        """

        target_pose = self.matrix_to_array(T_base_end)
        init_T_base_end = self.get_pose()

        if move_line:
            is_ok = self.arm.move_line_pose(target_pose)
        else:
            is_ok = self.arm.move_pose(target_pose)
        # end if

        if not is_ok:
            logging.error(f'Failed to send pose to arm sdk: {target_pose}')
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

            position_error = np.linalg.norm(T1[:3, 3] - T2[:3, 3]) * 1000  # 位置误差, 单位: mm

            delta_R = T1[:3, :3] @ T2[:3, :3].T
            angle_error = abs(transforms3d.axangles.mat2axangle(delta_R)[1] * 180 / np.pi)  # 旋转误差角度, 单位: 度

            return position_error, angle_error
        # end def pose_diff

        # 检查是否到达目标位姿
        try_cnt = 0
        is_ok = False
        while try_cnt < 10:

            position_diff, angle_diff = pose_diff(init_T_base_end, self.get_pose())
            position_error, angle_error = pose_diff(T_base_end, self.get_pose())

            # logging.info(f'{PRINT_GREEN}position error( mm ): {position_error:.3f}, angle error( deg ): {angle_error:.3f}{PRINT_RESET}')

            if position_error > th_pos_err or angle_error > th_rot_err:  # 位置误差大于阈值 or 旋转误差大于阈值
                try_cnt += 1
                time.sleep(0.5)
            else:
                is_ok = True
                break
            # end if

            if try_cnt > 1:
                if position_diff < 0.5 and angle_diff < 0.5:  # 位姿变化很小, 说明机械臂可能卡住了
                    return False
                # end if
            # end if
        # end while

        if not is_ok:
            logging.error(f'{PRINT_RED}Failed to reach target pose, '
                          f'position error( mm ): {position_error:.3f}, angle error( deg ): {angle_error:.3f}{PRINT_RESET}')
            return False
        # end if

        return True
    # end def set_pose

    def track_pose(self,
                   T_base_end: np.ndarray,
                   gripper_dist: float = -1) -> bool:
        """
        发布位姿和夹爪距离, 作为机械臂的目标状态, 用于实时跟踪控制        
        Args:
            T_base_end (np.ndarray): 目标机械臂的位姿矩阵, 4*4 的齐次变换矩阵
            gripper_dist (float): 目标机械爪的夹持距离, 范围为 0.0~0.08 米
        Returns:
            (bool): 指令发送是否成功 
        """

        target_pose = self.matrix_to_array(T_base_end)

        is_ok = self.arm.track_pose(target_pose, gripper_dist)
        if not is_ok:
            logging.error(f'Failed to send track pose command to arm sdk: {target_pose}, gripper_dist: {gripper_dist}')
            return False
        # end if

        return True
    # end def track_pose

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
            logging.error(f'Failed to send set gripper command to arm sdk: target_dist: {target_dist}, grip_force: {grip_force}')
            return False
        # end if

        current_dist = self.get_gripper_dist()
        dist_err = abs(current_dist - target_dist)
        if th_dist_err > 0 and dist_err > th_dist_err:
            logging.error(f'Gripper distance( m ) error is too large: {dist_err:.4f}, target: {target_dist:.4f}, current: {current_dist:.4f}')
            return False
        # end if

        return True
    # end def set_gripper_dist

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

        T = np.eye(4)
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
