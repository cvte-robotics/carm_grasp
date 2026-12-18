# -*- coding: utf-8 -*-
"""
agent_control 公共运动学、标定与 3D 视觉定位工具模块

主要内容:
- JSON 与参数解析工具:
  - setup_logging(): 统一初始化日志格式
  - to_jsonable(): 递归转换 NumPy 类型为 JSON 原生类型
  - emit_result(): 输出带边界标记的结构化 JSON 结果
  - parse_float_list(): 解析列表字符串参数
- 4 自由度运动学与安全校验:
  - compute_R_base_end(): 根据 rz 构造末端竖直向下的旋转矩阵
  - pose4d_to_matrix() / matrix_to_pose4d(): 4D 位姿 (x,y,z,rz) 与 4x4 齐次矩阵互转
  - parse_pose_to_matrix(): 兼容 3D/4D/7D(四元数)/4x4 矩阵的通用位姿解析
  - validate_target_xyz(): 工作空间与防撞高度下限校验
- 标定与手眼几何计算:
  - 类 CalibBundle: 统一加载相机内参、手眼标定 T_end_cam 与夹爪几何标定 GripperBody (T_cam_gripper),
      提供彩色图去畸变 (深度图默认无畸变不做处理)、夹爪张开轴对齐角 rz 解算、夹爪图像投影几何分析
  - compute_observe_pose(): 反解无夹爪遮挡的二次定位观测位姿 (上方 15cm + 横向 XY 偏移)
  - project_object_prompt_box(): 将物体 3D 先验包络框沿正交边外扩后重投影为 2D SAM2 提示框
- 物体 3D 点云定位:
  - localize_polygon_3d(): 基于掩码内逐像素深度反投影至基座坐标系 3D 点云, 滤除边缘飞点后在基座 X-Y 平面
      拟合真实尺度最小外接矩形与凹形安全抓取点 (消除倾斜相机视角下的透视畸变与立柱视差)
- 硬件会话封装:
  - connect_arm(): 连接 CARM 机械臂并默认切换至 PF (力位混合防撞) 模式
  - 类 RgbdSession: ROS2 同步采集多帧 RGB-D 并执行深度均值滤波

依赖:
  - NumPy、OpenCV、transforms3d
  - 本工程 core 模块 (ArmWrapper, GripperBody, CamNode, depth_mean_filter 等)
"""

import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import transforms3d

code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(os.path.join(code_dir, "../../../"))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from core.arm_utils import GripperBody
from core.utils import (
    PRINT_BLUE,
    PRINT_GREEN,
    PRINT_RED,
    PRINT_RESET,
    PRINT_YELLOW,
    inv_tf,
    read_calib_handeye,
    read_rgbd_params,
)

logger = logging.getLogger(__name__)


######################################################### 全局常量 #########################################################

RESULT_JSON_BEGIN = "===AGENT_RESULT_JSON_BEGIN==="
"""终端结构化 JSON 输出起始标记"""

RESULT_JSON_END = "===AGENT_RESULT_JSON_END==="
"""终端结构化 JSON 输出结束标记"""


######################################################### JSON 与日志工具 #########################################################


def setup_logging(debug: bool = False) -> None:
    """
    初始化全局日志输出格式与日志等级
    Args:
        debug (bool): 是否开启 DEBUG 级别日志, 默认为 False (INFO 级别)
    """

    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s.%(msecs)03d][%(levelname)s][%(filename)s:%(lineno)d] %(message)s",
        datefmt="%m-%d %H:%M:%S",
        force=True,
    )
# end def setup_logging


def to_jsonable(obj: Any) -> Any:
    """
    将包含 NumPy 数组或标量的嵌套数据结构递归转换为 JSON 可序列化的 Python 原生类型
    Args:
        obj (Any): 待转换的数据对象
    Returns:
        (Any): 可直接传入 json.dumps 的 Python 原生对象
    """

    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    # end if

    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    # end if

    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # end if

    if isinstance(obj, np.generic):
        return obj.item()
    # end if

    return obj
# end def to_jsonable


def emit_result(result: Dict[str, Any],
                exit_code: Optional[int] = None) -> None:
    """
    在终端末尾输出带边界标记的结构化 JSON 结果, 供脚本与 Agent 稳定解析
    Args:
        result (Dict[str, Any]): 结果字典
        exit_code (Optional[int]): 若非 None, 输出后以该状态码退出进程
    """

    payload = to_jsonable(result)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(f"\n{RESULT_JSON_BEGIN}\n{text}\n{RESULT_JSON_END}", flush=True)

    if exit_code is not None:
        sys.exit(exit_code)
    # end if
# end def emit_result


def str_to_bool(val: Any) -> bool:
    """
    解析命令行布尔参数, 同时兼容 0/1、true/false 与无值开关写法
    Args:
        val (Any): 输入参数值
    Returns:
        (bool): 解析后的布尔值
    """

    if isinstance(val, bool):
        return val
    # end if

    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    # end if

    if s in ("0", "false", "no", "n", "off", ""):
        return False
    # end if

    raise ValueError(f"Invalid boolean argument value: {val}")
# end def str_to_bool


def parse_float_list(text: Optional[str],
                     expected_len: Optional[int] = None,
                     name: str = "param") -> Optional[List[float]]:
    """
    解析 JSON 数组字符串或逗号分隔的浮点数列表, 例如 '[0.25, 0.0, 0.30]' 或 '0.25,0.0,0.30'
    Args:
        text (Optional[str]): 输入字符串, 为空或 None 时返回 None
        expected_len (Optional[int]): 期望的列表长度, 若不匹配则抛出 ValueError
        name (str): 参数名称, 用于报错提示
    Returns:
        (Optional[List[float]]): 解析后的浮点数列表
    """

    if text is None:
        return None
    # end if

    s = text.strip()
    if not s:
        return None
    # end if

    if s.startswith("["):
        vals = [float(v) for v in json.loads(s)]
    else:
        vals = [float(v.strip()) for v in s.split(",") if v.strip()]
    # end if

    if expected_len is not None and len(vals) != expected_len:
        raise ValueError(f"{name} expected {expected_len} floats, got {len(vals)}: {text}")
    # end if

    return vals
# end def parse_float_list


######################################################### 4自由度运动学与安全校验 #########################################################


def wrap_angle_pi(angle: float) -> float:
    """
    将任意弧度角归一化到 [-pi, pi) 区间
    Args:
        angle (float): 输入角度, 单位: rad
    Returns:
        (float): 归一化后的角度, 范围 [-pi, pi), 单位: rad
    """

    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)
# end def wrap_angle_pi


def default_rz_from_xy(x: float,
                       y: float) -> float:
    """
    未显式指定 rz 时, 计算默认旋转角: 使末端 X 轴指向末端位置在基座 X-Y 平面上的径向投影方向
    Args:
        x (float): 末端在基座坐标系下的 X 坐标, 单位: m
        y (float): 末端在基座坐标系下的 Y 坐标, 单位: m
    Returns:
        (float): 默认旋转角 rz, 单位: rad
    """

    if float(np.hypot(x, y)) < 1e-6:
        return 0.0
    # end if

    return float(np.arctan2(y, x))
# end def default_rz_from_xy


def compute_R_base_end(rz: float) -> np.ndarray:
    """
    根据平面旋转角 rz 构造末端竖直向下的旋转矩阵 R_base_end:
        - 末端 Z 轴固定指向基座 -Z 方向: [0, 0, -1]
        - 末端 X 轴在基座水平面内: [cos(rz), sin(rz), 0]
        - 末端 Y 轴由右手定则确定: Z x X = [sin(rz), -cos(rz), 0]
    Args:
        rz (float): 末端 X 轴在基座 X-Y 平面内相对基座 +X 轴的旋转角, 单位: rad
    Returns:
        (np.ndarray): 3*3 旋转矩阵 R_base_end
    """

    c, s = float(np.cos(rz)), float(np.sin(rz))
    x_axis = np.array([c, s, 0.0], dtype=np.float64)
    z_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    return np.column_stack((x_axis, y_axis, z_axis))
# end def compute_R_base_end


def pose4d_to_matrix(x: float,
                     y: float,
                     z: float,
                     rz: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """
    将 4 自由度末端位姿 (x, y, z, rz) 转换为 4*4 齐次变换矩阵 T_base_end
    Args:
        x (float): 基座系下末端 X 坐标, 单位: m
        y (float): 基座系下末端 Y 坐标, 单位: m
        z (float): 基座系下末端 Z 坐标, 单位: m
        rz (Optional[float]): 绕竖直轴旋转角, 单位: rad; 为 None 时自动按 XY 投影方向计算
    Returns:
        (Tuple[np.ndarray, float]): (T_base_end 4*4 矩阵, 实际使用的 rz 弧度值)
    """

    rz_used = default_rz_from_xy(x, y) if rz is None else wrap_angle_pi(float(rz))

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = compute_R_base_end(rz_used)
    T[:3, 3] = [float(x), float(y), float(z)]

    return T, rz_used
# end def pose4d_to_matrix


def matrix_to_pose4d(T_base_end: np.ndarray) -> Dict[str, Any]:
    """
    从 4*4 末端位姿矩阵 T_base_end 提取等效 4D 位姿参数及末端 Z 轴与竖直向下方向的夹角
    Args:
        T_base_end (np.ndarray): 从机械臂末端到基座的 4*4 齐次变换矩阵
    Returns:
        (Dict[str, Any]): 包含 xyz、rz(rad)、rz_deg(deg)、pose4d 与 z_tilt_deg 的字典
    """

    x, y, z = [float(v) for v in T_base_end[:3, 3]]
    x_axis = T_base_end[:3, 0]
    z_axis = T_base_end[:3, 2]

    rz = float(np.arctan2(x_axis[1], x_axis[0])) if float(np.hypot(x_axis[0], x_axis[1])) > 1e-6 else 0.0

    z_norm = max(float(np.linalg.norm(z_axis)), 1e-9)
    cos_tilt = float(np.clip(np.dot(z_axis, np.array([0.0, 0.0, -1.0])) / z_norm, -1.0, 1.0))
    z_tilt_deg = float(np.degrees(np.arccos(cos_tilt)))

    return {
        "xyz": [round(x, 5), round(y, 5), round(z, 5)],
        "rz": round(rz, 5),
        "rz_deg": round(float(np.degrees(rz)), 2),
        "pose4d": [round(x, 5), round(y, 5), round(z, 5), round(rz, 5)],
        "z_tilt_deg": round(z_tilt_deg, 2),
    }
# end def matrix_to_pose4d


def parse_pose_to_matrix(pose_spec: Any) -> np.ndarray:
    """
    将多种格式的笛卡尔位姿描述统一转换为 4*4 齐次变换矩阵 T_base_end (兼容不同机械臂构型):
        - 长度 3 列表 [x, y, z]: 末端 Z 轴竖直向下, rz 取 XY 投影方向
        - 长度 4 列表 [x, y, z, rz]: 末端 Z 轴竖直向下, 指定 rz (单位: rad)
        - 长度 7 列表 [tx, ty, tz, qx, qy, qz, qw]: 完整 6DoF 位姿 (位移 + 四元数)
        - 4*4 二维列表/数组: 直接作为齐次变换矩阵
    Args:
        pose_spec (Any): 位姿列表或数组
    Returns:
        (np.ndarray): 4*4 齐次变换矩阵 T_base_end (float64)
    """

    arr = np.asarray(pose_spec, dtype=np.float64)

    if arr.ndim == 2 and arr.shape == (4, 4):
        return arr.copy()
    # end if

    if arr.ndim != 1:
        raise ValueError(f"Unsupported pose format with shape {arr.shape}: {pose_spec}")
    # end if

    if len(arr) == 3:
        T, _ = pose4d_to_matrix(arr[0], arr[1], arr[2], rz=None)
        return T
    # end if

    if len(arr) == 4:
        T, _ = pose4d_to_matrix(arr[0], arr[1], arr[2], rz=float(arr[3]))
        return T
    # end if

    if len(arr) == 7:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = arr[:3]
        qw, qx, qy, qz = arr[6], arr[3], arr[4], arr[5]
        T[:3, :3] = transforms3d.quaternions.quat2mat([qw, qx, qy, qz])
        return T
    # end if

    raise ValueError(
        f"Pose list length must be 3 ([x,y,z]), 4 ([x,y,z,rz]), 7 ([tx,ty,tz,qx,qy,qz,qw]), or 4x4 matrix; got len={len(arr)}"
    )
# end def parse_pose_to_matrix


def validate_target_xyz(x: float,
                        y: float,
                        z: float,
                        min_z_end: float = 0.22,
                        max_z_end: float = 0.46,
                        min_xy_radius: float = 0.10,
                        max_xy_radius: float = 0.45,
                        label: str = "target") -> None:
    """
    校验目标末端位置是否处于安全工作空间与防撞高度下限之上, 越界时抛出 ValueError
    Args:
        x (float): 目标末端 X 坐标, 单位: m
        y (float): 目标末端 Y 坐标, 单位: m
        z (float): 目标末端 Z 坐标, 单位: m
        min_z_end (float): 末端法兰防撞最低高度下限, 单位: m
        max_z_end (float): 末端法兰最高高度上限, 单位: m
        min_xy_radius (float): 距基座 Z 轴的最小水平半径, 单位: m
        max_xy_radius (float): 距基座 Z 轴的最大水平半径, 单位: m
        label (str): 校验阶段名称, 用于错误诊断输出
    """

    r_xy = float(np.hypot(x, y))

    if z < min_z_end:
        raise ValueError(
            f"[{label}] target z={z:.4f}m is below safety floor min_z_end={min_z_end:.4f}m "
            f"(adjust MIN_Z_END in config.sh / --min_z_end if lower height is intended)."
        )
    # end if

    if z > max_z_end:
        raise ValueError(f"[{label}] target z={z:.4f}m exceeds max_z_end={max_z_end:.4f}m.")
    # end if

    if r_xy < min_xy_radius:
        raise ValueError(f"[{label}] target xy radius={r_xy:.4f}m is too close to base (< {min_xy_radius:.4f}m).")
    # end if

    if r_xy > max_xy_radius:
        raise ValueError(f"[{label}] target xy radius={r_xy:.4f}m exceeds max reach (> {max_xy_radius:.4f}m).")
    # end if
# end def validate_target_xyz


def read_arm_state(arm: Any) -> Dict[str, Any]:
    """
    读取机械臂当前完整状态 (4D 位姿、6 轴关节角、夹爪距离、4*4 齐次矩阵)
    Args:
        arm (ArmWrapper): 已连接的机械臂封装实例
    Returns:
        (Dict[str, Any]): 机械臂当前状态字典
    """

    T = arm.get_pose()
    p4d = matrix_to_pose4d(T)
    joints = [round(float(v), 5) for v in arm.get_joints()]
    gripper_dist = round(float(arm.get_gripper_dist()), 5)

    return {
        **p4d,
        "gripper_dist": gripper_dist,
        "joints": joints,
        "T_base_end": np.round(T, 6).tolist(),
    }
# end def read_arm_state


######################################################### 标定与手眼几何类定义 #########################################################


class CalibBundle:
    """
    相机内参、手眼标定 T_end_cam 与夹爪几何标定 GripperBody (T_cam_gripper) 的统一管理类
    """

    def __init__(self,
                 cam_params_path: str,
                 calib_handeye_path: str,
                 calib_gripper_path: Optional[str] = None) -> None:
        """
        构造函数: 加载 RGB-D 相机参数、眼在手标定文件及夹爪标定文件
        Args:
            cam_params_path (str): 相机内参 JSON 文件路径
            calib_handeye_path (str): 手眼标定 JSON 文件路径 (需包含 T_armend_cam)
            calib_gripper_path (Optional[str]): 夹爪几何标定 JSON 文件路径 (含 T_cam_gripper)
        """

        self.cam_params_path = os.path.normpath(cam_params_path)
        self.calib_handeye_path = os.path.normpath(calib_handeye_path)
        self.calib_gripper_path = os.path.normpath(calib_gripper_path) if calib_gripper_path else None

        intrinsic, distortion, depth_scale = read_rgbd_params(self.cam_params_path)
        if intrinsic is None or depth_scale is None:
            raise RuntimeError(f"Failed to load camera params from: {self.cam_params_path}")
        # end if

        self.intrinsic: List[float] = [float(v) for v in intrinsic]
        self.distortion: Optional[List[float]] = [float(v) for v in distortion] if distortion else None
        self.depth_scale: float = float(depth_scale)

        with open(self.cam_params_path, "r") as f:
            raw_cam = json.load(f)
        # end with

        res = raw_cam.get("resolution", [640, 480])
        self.img_w: int = int(res[0])
        self.img_h: int = int(res[1])

        self.K = np.array(
            [
                [self.intrinsic[0], 0.0, self.intrinsic[2]],
                [0.0, self.intrinsic[1], self.intrinsic[3]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.D: Optional[np.ndarray] = None
        if self.distortion and any(abs(v) > 1e-9 for v in self.distortion):
            self.D = np.array(self.distortion, dtype=np.float64)
        # end if

        self._undistort_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._undistort_size: Optional[Tuple[int, int]] = None

        T_end_cam, eye_in_hand = read_calib_handeye(self.calib_handeye_path)
        if T_end_cam is None:
            raise RuntimeError(f"Failed to load hand-eye calibration from: {self.calib_handeye_path}")
        # end if

        if not eye_in_hand:
            raise RuntimeError(f"Expected eye-in-hand calibration (T_armend_cam) in: {self.calib_handeye_path}")
        # end if

        self.T_end_cam: np.ndarray = T_end_cam.astype(np.float64)

        self.gripper_body = GripperBody()
        self.has_gripper_calib = False
        if self.calib_gripper_path and os.path.exists(self.calib_gripper_path):
            if not self.gripper_body.read(self.calib_gripper_path):
                raise RuntimeError(f"Failed to load gripper calibration from: {self.calib_gripper_path}")
            # end if

            self.has_gripper_calib = True
            self.T_end_gripper: np.ndarray = self.T_end_cam @ self.gripper_body.T_cam_gripper.astype(np.float64)
        else:
            logger.warning("No gripper_body.json provided/found; using default T_end_gripper (z=0.180m, open=+Y_end).")
            self.T_end_gripper = np.eye(4, dtype=np.float64)
            self.T_end_gripper[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            self.T_end_gripper[:3, 3] = [0.0, 0.0, 0.180]
            self.gripper_body.T_cam_gripper = (inv_tf(self.T_end_cam) @ self.T_end_gripper).astype(np.float32)
        # end if
    # end def __init__

    @property
    def gripper_tip_z_in_end(self) -> float:
        """
        获取夹爪尖端中心在末端法兰坐标系下的 Z 轴距离 (单位: m, 例如 g305 约为 0.180 m)
        """

        return float(self.T_end_gripper[2, 3])
    # end def gripper_tip_z_in_end

    @property
    def gripper_open_angle_in_end(self) -> float:
        """
        获取夹爪张开方向 (GripperBody 的 X 轴) 在末端坐标系 X-Y 平面内的方位角 phi_open_end (单位: rad)
            - 若夹爪张开方向沿末端 +Y 轴 (如 g305), phi_open_end ≈ +pi/2, 此时末端 X 轴对齐物体长边
            - 若夹爪张开方向沿末端 +X 轴, phi_open_end ≈ 0, 此时末端 X 轴对齐物体短边
        """

        v_open_end = self.T_end_gripper[:3, 0]
        if float(np.hypot(v_open_end[0], v_open_end[1])) < 1e-3:
            raise ValueError(f"Invalid gripper calibration: jaw opening axis is nearly vertical in end frame: {v_open_end}")
        # end if

        return float(np.arctan2(v_open_end[1], v_open_end[0]))
    # end def gripper_open_angle_in_end

    def compute_grasp_rz_from_short_edge(self,
                                         short_edge_dir_xy: np.ndarray,
                                         ref_xy: Optional[Tuple[float, float]] = None) -> float:
        """
        根据物体最小外接矩形的短边方向 (基座 X-Y 平面向量) 与夹爪标定参数计算末端抓取旋转角 rz,
        确保夹爪两指张开方向对齐物体短边, 并利用二指夹爪的 180° 对称性选取最接近自然径向的 rz
        Args:
            short_edge_dir_xy (np.ndarray): 物体短边在基座 X-Y 平面内的方向向量, 形状为 (2,)
            ref_xy (Optional[Tuple[float, float]]): 物体在基座 X-Y 平面内的参考坐标 (x, y), 用于选择最顺手的对称解
        Returns:
            (float): 末端旋转角 rz, 单位: rad
        """

        theta_short = float(np.arctan2(short_edge_dir_xy[1], short_edge_dir_xy[0]))

        # R_base_end(rz) 将末端平面方位角 phi 映射为基座平面角 (rz - phi), 令 rz - phi_open_end = theta_short
        rz_raw = theta_short + self.gripper_open_angle_in_end
        ref_rz = default_rz_from_xy(ref_xy[0], ref_xy[1]) if ref_xy is not None else 0.0
        rz_sym = ref_rz + ((rz_raw - ref_rz + 0.5 * np.pi) % np.pi - 0.5 * np.pi)

        return wrap_angle_pi(rz_sym)
    # end def compute_grasp_rz_from_short_edge

    def _ensure_undistort_maps(self,
                               img_w: int,
                               img_h: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        按图像尺寸初始化并缓存去畸变映射表
        """

        if self._undistort_maps is None or self._undistort_size != (img_w, img_h):
            map1, map2 = cv2.initUndistortRectifyMap(
                cameraMatrix=self.K,
                distCoeffs=self.D,
                R=None,
                newCameraMatrix=self.K,
                size=(img_w, img_h),
                m1type=cv2.CV_16SC2,
            )
            self._undistort_maps = (map1, map2)
            self._undistort_size = (img_w, img_h)
        # end if

        return self._undistort_maps
    # end def _ensure_undistort_maps

    def undistort_bgr(self,
                      bgr_img: np.ndarray) -> np.ndarray:
        """
        对 BGR 彩色图进行畸变矫正 (无畸变参数时直接返回原图; 深度图默认无畸变, 无需去畸变)
        Args:
            bgr_img (np.ndarray): 输入彩色图 CV_8UC3
        Returns:
            (np.ndarray): 去畸变后的彩色图 CV_8UC3
        """

        if self.D is None:
            return bgr_img
        # end if

        map1, map2 = self._ensure_undistort_maps(bgr_img.shape[1], bgr_img.shape[0])
        return cv2.remap(bgr_img, map1, map2, interpolation=cv2.INTER_LINEAR)
    # end def undistort_bgr

    def project_cam_points(self,
                           pts_cam: np.ndarray) -> np.ndarray:
        """
        将相机坐标系下的 3D 点投影为图像像素坐标 (要求输入点位于相机前方 z > 0)
        Args:
            pts_cam (np.ndarray): 相机系 3D 点坐标, 形状为 (N, 3) 或 (3,)
        Returns:
            (np.ndarray): 像素坐标数组 (N, 2), 每行为 [u, v]
        """

        fx, fy, cx, cy = self.intrinsic
        pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
        if np.any(pts[:, 2] <= 1e-6):
            raise ValueError("Cannot project 3D points with Z_cam <= 0 onto image plane.")
        # end if

        u = pts[:, 0] * fx / pts[:, 2] + cx
        v = pts[:, 1] * fy / pts[:, 2] + cy

        return np.column_stack((u, v))
    # end def project_cam_points

    def get_gripper_image_geometry(self,
                                   open_gripper_dist: float = 0.07) -> Dict[str, Any]:
        """
        基于 T_cam_gripper 分析夹爪在相机画面中的伸出方向与遮挡前缘, 计算推荐的无遮挡二次观测目标像素点:
            - 利用夹爪轴向射线 p(s) = p_tip + s * axis_z_gripper 在 s=0 处的透视投影切向量解析求解伸出方向 d_uv,
              避免向后采样落入相机后方 (Z_cam <= 0) 引发投影奇异
            - 沿 d_uv 方向在夹爪前缘与图像安全边界之间取中点作为无遮挡观测像素点 target_uv
        Args:
            open_gripper_dist (float): 观测状态下夹爪张开距离, 单位: m
        Returns:
            (Dict[str, Any]): 包含 uv_tip、uv_front、extend_dir_uv 与 target_uv 的几何信息字典
        """

        T_cg = self.gripper_body.T_cam_gripper.astype(np.float64)
        p_tip = T_cg[:3, 3]
        axis_z_cam = T_cg[:3, 2]

        fx, fy = self.intrinsic[0], self.intrinsic[1]
        X, Y, Z = float(p_tip[0]), float(p_tip[1]), max(float(p_tip[2]), 1e-3)
        du_ds = fx * (axis_z_cam[0] * Z - X * axis_z_cam[2]) / (Z * Z)
        dv_ds = fy * (axis_z_cam[1] * Z - Y * axis_z_cam[2]) / (Z * Z)
        tangent = np.array([du_ds, dv_ds], dtype=np.float64)

        norm_t = float(np.linalg.norm(tangent))
        d_uv = tangent / norm_t if norm_t > 1e-6 else np.array([-1.0, 0.0], dtype=np.float64)

        uv_tip = self.project_cam_points(p_tip)[0]

        # 计算张开状态下两片夹爪 8 个角点在相机画面中沿伸出方向的最前缘位置
        rects_cam = self.gripper_body.get_rects_3d(open_gripper_dist, np.eye(4)).astype(np.float64)
        valid_rects = rects_cam[rects_cam[:, 2] > 0.02]
        if len(valid_rects) > 0:
            rects_uv = self.project_cam_points(valid_rects)
            projs = (rects_uv - uv_tip) @ d_uv
            uv_front = uv_tip + max(0.0, float(np.max(projs))) * d_uv
        else:
            uv_front = uv_tip
            rects_uv = np.empty((0, 2), dtype=np.float64)
        # end if

        # 沿 d_uv 从夹爪前缘走向图像安全内框边界, 取无遮挡区间中点作为目标像素点
        border_margin = 70.0
        gripper_clearance = 40.0
        u_min, u_max = border_margin, float(self.img_w) - border_margin
        v_min, v_max = border_margin, float(self.img_h) - border_margin

        t_candidates = []
        if abs(d_uv[0]) > 1e-6:
            t_u = ((u_max if d_uv[0] > 0 else u_min) - uv_front[0]) / d_uv[0]
            if t_u > 0:
                t_candidates.append(t_u)
            # end if
        # end if

        if abs(d_uv[1]) > 1e-6:
            t_v = ((v_max if d_uv[1] > 0 else v_min) - uv_front[1]) / d_uv[1]
            if t_v > 0:
                t_candidates.append(t_v)
            # end if
        # end if

        t_max = min(t_candidates) if t_candidates else 120.0
        t_target = 0.5 * (min(gripper_clearance, t_max) + t_max) if t_max > 0 else 0.0

        target_uv = uv_front + t_target * d_uv
        target_uv[0] = float(np.clip(target_uv[0], u_min, u_max))
        target_uv[1] = float(np.clip(target_uv[1], v_min, v_max))

        return {
            "uv_tip": uv_tip.tolist(),
            "uv_front": uv_front.tolist(),
            "extend_dir_uv": d_uv.tolist(),
            "target_uv": target_uv.tolist(),
            "gripper_rects_uv": rects_uv.tolist(),
        }
    # end def get_gripper_image_geometry
# end class CalibBundle


######################################################### 二次定位几何与 3D 物体定位函数 #########################################################


def compute_observe_pose(obj_xyz: List[float],
                         rz: float,
                         calib: CalibBundle,
                         obs_z_offset: float = 0.15,
                         min_z_end: float = 0.22,
                         open_gripper_dist: float = 0.07,
                         custom_target_uv: Optional[List[float]] = None) -> Dict[str, Any]:
    """
    计算二次定位观测位姿:
        - 末端保持姿态 rz 不变 (Z 轴竖直向下)
        - 高度: 爪尖位于物体顶面正上方 obs_z_offset (默认 0.15m) 处, 并满足防撞下限 min_z_end
        - 横向 XY 偏移: 通过手眼标定与夹爪几何反解, 使物体中心精确投影在远离夹爪遮挡的视野像素 target_uv
    Args:
        obj_xyz (List[float]): 粗定位得到的物体基座坐标 [x, y, z], 单位: m
        rz (float): 末端旋转角, 单位: rad
        calib (CalibBundle): 标定参数对象
        obs_z_offset (float): 观测时爪尖高出物体顶面的距离, 单位: m
        min_z_end (float): 末端法兰防撞最低高度, 单位: m
        open_gripper_dist (float): 观测时夹爪张开宽度, 单位: m
        custom_target_uv (Optional[List[float]]): 可选手动指定的目标图像像素 [u, v]
    Returns:
        (Dict[str, Any]): 包含 T_base_end_obs、obs_xyz、xy_offset、target_uv 等信息的规划字典
    """

    geom = calib.get_gripper_image_geometry(open_gripper_dist=open_gripper_dist)
    u_des, v_des = custom_target_uv if custom_target_uv is not None else geom["target_uv"]

    fx, fy, cx, cy = calib.intrinsic
    nx = (float(u_des) - cx) / fx
    ny = (float(v_des) - cy) / fy
    r_cam = np.array([nx, ny, 1.0], dtype=np.float64)

    R_base_end = compute_R_base_end(rz)
    R_base_cam = R_base_end @ calib.T_end_cam[:3, :3]
    t_end_cam_in_base = R_base_end @ calib.T_end_cam[:3, 3]

    z_obj = float(obj_xyz[2])
    z_end_obs = max(z_obj + calib.gripper_tip_z_in_end + float(obs_z_offset), float(min_z_end))
    z_cam_base = z_end_obs + float(t_end_cam_in_base[2])

    r_base = R_base_cam @ r_cam
    if r_base[2] >= -1e-4:
        raise RuntimeError(f"Camera observation ray does not point downward toward table: r_base={r_base.tolist()}")
    # end if

    ray_scale = (z_obj - z_cam_base) / float(r_base[2])
    if ray_scale <= 0.05:
        raise RuntimeError(
            f"Invalid camera observation depth ray_scale={ray_scale:.4f}m (z_obj={z_obj:.4f}, z_cam={z_cam_base:.4f})."
        )
    # end if

    xy_obj = np.array([float(obj_xyz[0]), float(obj_xyz[1])], dtype=np.float64)
    xy_cam_base = xy_obj - ray_scale * r_base[:2]
    xy_end_obs = xy_cam_base - t_end_cam_in_base[:2]
    xy_offset = xy_end_obs - xy_obj

    T_base_end_obs = np.eye(4, dtype=np.float64)
    T_base_end_obs[:3, :3] = R_base_end
    T_base_end_obs[:3, 3] = [xy_end_obs[0], xy_end_obs[1], z_end_obs]

    return {
        "T_base_end_obs": T_base_end_obs,
        "obs_xyz": [float(xy_end_obs[0]), float(xy_end_obs[1]), float(z_end_obs)],
        "obs_rz": float(rz),
        "xy_offset": [float(xy_offset[0]), float(xy_offset[1])],
        "expected_cam_depth_m": round(float(ray_scale), 4),
        "target_uv": [round(float(u_des), 1), round(float(v_des), 1)],
        "gripper_geom": geom,
    }
# end def compute_observe_pose


def project_object_prompt_box(obj_info: Dict[str, Any],
                              T_base_end_obs: np.ndarray,
                              calib: CalibBundle,
                              padding_m: float = 0.018,
                              default_size_m: float = 0.06,
                              open_gripper_dist: float = 0.07,
                              img_shape: Optional[Tuple[int, int]] = None) -> List[int]:
    """
    根据首次定位的物体 3D 轮廓点集或外接矩形与实测高度范围重投影到二次观测相机画面,
    再按相机距离将水平误差余量 padding_m 换算为像素外扩生成紧致 2D 提示框 [x1, y1, x2, y2] (避免外扩角点叠加棱柱顶面造成双重透视膨胀)
    Args:
        obj_info (Dict[str, Any]): 首次定位的物体信息字典 (含 xyz_base、contour_pts_3d_base/rect_pts_3d_base、size_xy 等)
        T_base_end_obs (np.ndarray): 二次观测位下末端位姿矩阵, 4*4
        calib (CalibBundle): 标定参数对象
        padding_m (float): 水平四边向外扩展的手眼标定误差余量, 单位: m, 默认 0.018 m (1.8 cm)
        default_size_m (float): 缺少尺寸信息时的默认物体边长, 单位: m
        open_gripper_dist (float): 当前夹爪张开宽度, 用于防止提示框覆盖夹爪手指, 单位: m
        img_shape (Optional[Tuple[int, int]]): 图像尺寸 (img_h, img_w), 为 None 时使用标定分辨率
    Returns:
        (List[int]): 图像坐标系下的矩形提示框 [x1, y1, x2, y2]
    """

    img_h, img_w = img_shape if img_shape is not None else (calib.img_h, calib.img_w)
    T_base_cam = T_base_end_obs @ calib.T_end_cam
    T_cam_base = inv_tf(T_base_cam)

    center = np.asarray(obj_info.get("xyz_base") or obj_info["grasp_pt_3d_base"], dtype=np.float64).reshape(3)
    contour_3d = obj_info.get("contour_pts_3d_base")
    rect_pts = obj_info.get("rect_pts_3d_base")

    if contour_3d is not None and len(contour_3d) >= 4:
        body_xy = np.asarray(contour_3d, dtype=np.float64)[:, :2]
    elif rect_pts is not None and len(rect_pts) == 4:
        body_xy = np.asarray(rect_pts, dtype=np.float64)[:, :2]
    else:
        size_xy = obj_info.get("size_xy", [default_size_m, default_size_m])
        h_long = 0.5 * float(size_xy[0])
        h_short = 0.5 * float(size_xy[1])

        rz = float(obj_info.get("rz", obj_info.get("angle", 0.0)))
        theta_short = rz - calib.gripper_open_angle_in_end
        short_axis = np.array([np.cos(theta_short), np.sin(theta_short)], dtype=np.float64)
        long_axis = np.array([-short_axis[1], short_axis[0]], dtype=np.float64)

        body_xy = np.array(
            [
                center[:2] - h_long * long_axis - h_short * short_axis,
                center[:2] + h_long * long_axis - h_short * short_axis,
                center[:2] + h_long * long_axis + h_short * short_axis,
                center[:2] - h_long * long_axis + h_short * short_axis,
            ],
            dtype=np.float64,
        )
    # end if

    # 仅对未外扩的物体真实底面与顶面做三维投影, 消除高棱柱在视野边缘的二次透视放大
    z_top = float(obj_info.get("z_top", center[2]))
    z_bottom = float(obj_info.get("z_bottom", max(0.0, z_top - 0.025)))
    z_low = min(z_bottom, z_top)
    z_high = z_top

    pts_base_3d = []
    for z_val in (z_low, z_high):
        for xy in body_xy:
            pts_base_3d.append([xy[0], xy[1], z_val, 1.0])
        # end for
    # end for

    pts_cam = (T_cam_base @ np.asarray(pts_base_3d, dtype=np.float64).T).T[:, :3]
    valid = pts_cam[pts_cam[:, 2] > 0.02]
    if len(valid) == 0:
        raise RuntimeError("Projected 3D object prior lies behind the camera.")
    # end if

    center_cam = (T_cam_base @ np.append(center, 1.0))[:3]
    ref_depth = float(center_cam[2]) if center_cam[2] > 0.05 else float(np.median(valid[:, 2]))
    fx, fy = calib.intrinsic[0], calib.intrinsic[1]
    pad_px_x = float(padding_m) * fx / ref_depth
    pad_px_y = float(padding_m) * fy / ref_depth

    uvs = calib.project_cam_points(valid)
    x1 = int(np.clip(np.floor(np.min(uvs[:, 0]) - pad_px_x), 0, img_w - 2))
    y1 = int(np.clip(np.floor(np.min(uvs[:, 1]) - pad_px_y), 0, img_h - 2))
    x2 = int(np.clip(np.ceil(np.max(uvs[:, 0]) + pad_px_x), x1 + 1, img_w - 1))
    y2 = int(np.clip(np.ceil(np.max(uvs[:, 1]) + pad_px_y), y1 + 1, img_h - 1))

    # 若物体中心位于无遮挡侧, 裁剪提示框使其不跨过夹爪前缘覆盖黑色夹爪手指
    if center_cam[2] > 0.02:
        center_uv = calib.project_cam_points(center_cam)[0]
        geom = calib.get_gripper_image_geometry(open_gripper_dist=open_gripper_dist)
        d_uv = np.asarray(geom["extend_dir_uv"], dtype=np.float64)
        uv_front = np.asarray(geom["uv_front"], dtype=np.float64)

        if d_uv[0] < -0.85 and center_uv[0] < uv_front[0] - 15.0:
            clipped_x2 = min(x2, int(np.floor(uv_front[0] - 5.0)))
            if clipped_x2 - x1 >= 20:
                x2 = clipped_x2
            # end if
        elif d_uv[0] > 0.85 and center_uv[0] > uv_front[0] + 15.0:
            clipped_x1 = max(x1, int(np.ceil(uv_front[0] + 5.0)))
            if x2 - clipped_x1 >= 20:
                x1 = clipped_x1
            # end if
        # end if
    # end if

    return [x1, y1, x2, y2]
# end def project_object_prompt_box


def build_relocalize_prompts(depth_img: np.ndarray,
                             T_base_end_obs: np.ndarray,
                             target_info: Dict[str, Any],
                             calib: CalibBundle,
                             padding_m: float = 0.018,
                             open_gripper_dist: float = 0.07) -> Dict[str, Any]:
    """
    结合二次观测位实时深度图与首次定位 3D 先验, 构建高区分度的多组 SAM2 联合提示 (Box + 前景脊线正样本点 + 桌面背景负样本点):
        1) 计算几何重投影框 geom_box 与粗定位中心投影像素 center_uv
        2) 在搜索窗口内将深度图转换为基座系高度图 Z_base, 估计当前视角下的局部桌面高度 z_table_obs
        3) 提取高出桌面且靠近 center_uv 的目标 3D 凸起连通域 (自动断开相邻苹果/木块等干扰物):
           - 生成紧贴目标实体的 depth_box
           - 基于距离变换骨架 (Distance Transform) 提取 1~3 个肯定位于实体内部的正样本点 (适配香蕉等弯曲细长物体)
           - 从连通域外围平坦桌面区域四象限提取最多 4 个背景负样本点 (明确排除框内桌面木纹)
        4) 若目标为极薄贴桌纸片无明显深度凸起, 自动平滑回退为紧致几何框 + 中心正样本点
    Args:
        depth_img (np.ndarray): 二次观测位深度图
        T_base_end_obs (np.ndarray): 二次观测位末端位姿矩阵, 4*4
        target_info (Dict[str, Any]): 首次定位目标信息字典
        calib (CalibBundle): 标定参数对象
        padding_m (float): 几何投影外扩余量, 单位: m
        open_gripper_dist (float): 当前夹爪张开宽度, 单位: m
    Returns:
        (Dict[str, Any]): 包含 prompts 列表、geom_box、depth_box、pos_points、neg_points、fg_mask_full 等信息的字典
    """

    img_h, img_w = depth_img.shape[:2]
    label = str(target_info.get("label", "target"))

    geom_box = project_object_prompt_box(
        obj_info=target_info,
        T_base_end_obs=T_base_end_obs,
        calib=calib,
        padding_m=padding_m,
        open_gripper_dist=open_gripper_dist,
        img_shape=(img_h, img_w),
    )
    tight_geom_box = project_object_prompt_box(
        obj_info=target_info,
        T_base_end_obs=T_base_end_obs,
        calib=calib,
        padding_m=max(0.008, 0.45 * float(padding_m)),
        open_gripper_dist=open_gripper_dist,
        img_shape=(img_h, img_w),
    )

    T_base_cam = T_base_end_obs @ calib.T_end_cam
    T_cam_base = inv_tf(T_base_cam)
    coarse_xyz = np.asarray(target_info.get("coarse_xyz") or target_info["xyz_base"], dtype=np.float64).reshape(3)
    coarse_cam = (T_cam_base @ np.append(coarse_xyz, 1.0))[:3]

    if coarse_cam[2] > 0.02:
        c_uv = calib.project_cam_points(coarse_cam)[0]
        u_c = int(np.clip(round(float(c_uv[0])), geom_box[0], geom_box[2]))
        v_c = int(np.clip(round(float(c_uv[1])), geom_box[1], geom_box[3]))
    else:
        u_c = (geom_box[0] + geom_box[2]) // 2
        v_c = (geom_box[1] + geom_box[3]) // 2
    # end if

    # 确定避开夹爪前缘的深度分析 ROI
    geom_info = calib.get_gripper_image_geometry(open_gripper_dist=open_gripper_dist)
    d_uv = np.asarray(geom_info["extend_dir_uv"], dtype=np.float64)
    uv_front = np.asarray(geom_info["uv_front"], dtype=np.float64)

    sx1 = max(0, geom_box[0] - 24)
    sy1 = max(0, geom_box[1] - 24)
    sx2 = min(img_w - 1, geom_box[2] + 24)
    sy2 = min(img_h - 1, geom_box[3] + 24)
    if d_uv[0] < -0.85 and u_c < uv_front[0] - 15.0:
        sx2 = min(sx2, int(np.floor(uv_front[0] - 5.0)))
    elif d_uv[0] > 0.85 and u_c > uv_front[0] + 15.0:
        sx1 = max(sx1, int(np.ceil(uv_front[0] + 5.0)))
    # end if

    scale = 1.0 if depth_img.dtype in (np.float32, np.float64) else calib.depth_scale
    roi_depth = depth_img[sy1 : sy2 + 1, sx1 : sx2 + 1]
    roi_h, roi_w = roi_depth.shape[:2]

    depth_box: Optional[List[int]] = None
    pos_pts: List[List[int]] = []
    neg_pts: List[List[int]] = []
    fg_mask_full = np.zeros((img_h, img_w), dtype=np.uint8)
    z_table_obs: Optional[float] = None

    vs_r, us_r = np.where(roi_depth > 0)
    if len(us_r) >= 60:
        zc = roi_depth[vs_r, us_r].astype(np.float64) * scale
        valid_d = (zc >= 0.05) & (zc <= 1.20)
        if np.count_nonzero(valid_d) >= 60:
            us_v = us_r[valid_d]
            vs_v = vs_r[valid_d]
            zc_v = zc[valid_d]

            fx, fy, cx, cy = calib.intrinsic
            R_bc = T_base_cam[:3, :3]
            t_bc = T_base_cam[:3, 3]

            xc_v = (us_v.astype(np.float64) + sx1 - cx) * zc_v / fx
            yc_v = (vs_v.astype(np.float64) + sy1 - cy) * zc_v / fy
            zb_v = xc_v * R_bc[2, 0] + yc_v * R_bc[2, 1] + zc_v * R_bc[2, 2] + t_bc[2]

            z_map = np.full((roi_h, roi_w), np.nan, dtype=np.float64)
            z_map[vs_v, us_v] = zb_v

            z_top_prior = float(target_info.get("z_top", coarse_xyz[2]))
            plausible = zb_v[(zb_v >= z_top_prior - 0.25) & (zb_v <= z_top_prior + 0.12)]
            if len(plausible) >= 40:
                z_table_obs = float(np.percentile(plausible, 20))
                prior_h = float(target_info.get("height_m", 0.025))
                elev_th = float(np.clip(0.28 * prior_h, 0.0055, 0.012))
                max_h_cap = max(0.25, prior_h * 2.2 + 0.04)

                raw_fg = ((z_map >= z_table_obs + elev_th) & (z_map <= z_table_obs + max_h_cap)).astype(np.uint8)
                fg_clean = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

                num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)

                uc_roi = int(np.clip(u_c - sx1, 0, roi_w - 1))
                vc_roi = int(np.clip(v_c - sy1, 0, roi_h - 1))

                ref_d = max(0.12, float(coarse_cam[2])) if coarse_cam[2] > 0.05 else 0.25
                prior_size = target_info.get("size_xy", [0.08, 0.05])
                exp_area_px = (float(prior_size[0]) * fx / ref_d) * (float(prior_size[1]) * fy / ref_d)
                max_dist_px = max(45.0, 0.35 * max(geom_box[2] - geom_box[0], geom_box[3] - geom_box[1]))

                best_cc_id = -1
                best_cc_key = (1e9, 0.0)
                tgx1, tgy1 = max(0, tight_geom_box[0] - sx1), max(0, tight_geom_box[1] - sy1)
                tgx2, tgy2 = min(roi_w, tight_geom_box[2] - sx1 + 1), min(roi_h, tight_geom_box[3] - sy1 + 1)

                for cc_id in range(1, num_cc):
                    area = int(stats[cc_id, cv2.CC_STAT_AREA])
                    if area < 45:
                        continue
                    # end if

                    bx = int(stats[cc_id, cv2.CC_STAT_LEFT])
                    by = int(stats[cc_id, cv2.CC_STAT_TOP])
                    bw = int(stats[cc_id, cv2.CC_STAT_WIDTH])
                    bh = int(stats[cc_id, cv2.CC_STAT_HEIGHT])
                    touches_outer = (bx <= 1) or (by <= 1) or (bx + bw >= roi_w - 1) or (by + bh >= roi_h - 1)
                    if touches_outer and area > 2.4 * max(exp_area_px, 2500.0):
                        continue
                    # end if

                    cc_mask = cc_labels == cc_id
                    if cc_mask[vc_roi, uc_roi]:
                        dist_c = 0.0
                    else:
                        cy_pts, cx_pts = np.where(cc_mask)
                        dist_c = float(np.min(np.hypot(cx_pts - uc_roi, cy_pts - vc_roi)))
                    # end if

                    if dist_c > max_dist_px:
                        continue
                    # end if

                    overlap = float(np.count_nonzero(cc_mask[tgy1:tgy2, tgx1:tgx2]))
                    cand_key = (round(dist_c, 1), -overlap)
                    if cand_key < best_cc_key:
                        best_cc_key = cand_key
                        best_cc_id = cc_id
                    # end if
                # end for

                if best_cc_id > 0:
                    target_cc = (cc_labels == best_cc_id).astype(np.uint8)
                    fg_mask_full[sy1 : sy2 + 1, sx1 : sx2 + 1] = target_cc

                    bx = int(stats[best_cc_id, cv2.CC_STAT_LEFT])
                    by = int(stats[best_cc_id, cv2.CC_STAT_TOP])
                    bw = int(stats[best_cc_id, cv2.CC_STAT_WIDTH])
                    bh = int(stats[best_cc_id, cv2.CC_STAT_HEIGHT])

                    dx1 = int(np.clip(sx1 + bx - 10, 0, img_w - 2))
                    dy1 = int(np.clip(sy1 + by - 10, 0, img_h - 2))
                    dx2 = int(np.clip(sx1 + bx + bw + 10, dx1 + 1, sx2))
                    dy2 = int(np.clip(sy1 + by + bh + 10, dy1 + 1, img_h - 1))
                    depth_box = [dx1, dy1, dx2, dy2]

                    # 利用距离变换提取目标实体内部脊线上的 1~3 个正样本点 (天然适配香蕉等弯曲细长物体)
                    dt = cv2.distanceTransform(target_cc, cv2.DIST_L2, 5)
                    dt_work = dt.copy()
                    dt_max = float(np.max(dt_work))
                    suppress_r = max(14, int(0.24 * max(bw, bh)))

                    for _ in range(3):
                        cur_max = float(np.max(dt_work))
                        if cur_max < max(2.0, 0.32 * dt_max):
                            break
                        # end if
                        py, px = np.unravel_index(int(np.argmax(dt_work)), dt_work.shape)
                        pos_pts.append([int(sx1 + px), int(sy1 + py)])
                        cv2.circle(dt_work, (int(px), int(py)), suppress_r, 0.0, -1)
                    # end for

                    # 从目标连通域外围已确认的平坦桌面像素中按四象限各取 1 个背景负样本点
                    safe_dilate = cv2.dilate(target_cc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
                    flat_bg = (np.abs(z_map - z_table_obs) <= 0.0045) & (safe_dilate == 0)

                    qx_mid = bx + bw // 2
                    qy_mid = by + bh // 2
                    quads = [
                        (max(0, bx - 12), max(0, by - 12), qx_mid, qy_mid),
                        (qx_mid, max(0, by - 12), min(roi_w, bx + bw + 12), qy_mid),
                        (max(0, bx - 12), qy_mid, qx_mid, min(roi_h, by + bh + 12)),
                        (qx_mid, qy_mid, min(roi_w, bx + bw + 12), min(roi_h, by + bh + 12)),
                    ]
                    for qx1, qy1, qx2, qy2 in quads:
                        if qx2 <= qx1 or qy2 <= qy1:
                            continue
                        # end if
                        sub_bg = flat_bg[qy1:qy2, qx1:qx2]
                        by_pts, bx_pts = np.where(sub_bg)
                        if len(bx_pts) >= 5:
                            mid_idx = len(bx_pts) // 2
                            neg_pts.append([int(sx1 + qx1 + bx_pts[mid_idx]), int(sy1 + qy1 + by_pts[mid_idx])])
                        # end if
                    # end for
                # end if
            # end if
        # end if
    # end if

    if not pos_pts:
        pos_pts = [[u_c, v_c]]
    # end if

    prompts: List[Dict[str, Any]] = []
    if depth_box is not None:
        if neg_pts:
            prompts.append(
                {
                    "label": label,
                    "box": depth_box,
                    "points": pos_pts + neg_pts,
                    "point_labels": [1] * len(pos_pts) + [0] * len(neg_pts),
                }
            )
        # end if
        prompts.append(
            {
                "label": label,
                "box": depth_box,
                "points": pos_pts,
                "point_labels": [1] * len(pos_pts),
            }
        )
        prompts.append(
            {
                "label": label,
                "box": geom_box,
                "points": pos_pts + neg_pts,
                "point_labels": [1] * len(pos_pts) + [0] * len(neg_pts),
            }
        )
    else:
        prompts.append(
            {
                "label": label,
                "box": tight_geom_box,
                "points": pos_pts,
                "point_labels": [1] * len(pos_pts),
            }
        )
        prompts.append(
            {
                "label": label,
                "box": geom_box,
                "points": pos_pts,
                "point_labels": [1] * len(pos_pts),
            }
        )
        prompts.append({"label": label, "box": tight_geom_box})
    # end if

    return {
        "prompts": prompts,
        "active_box": depth_box if depth_box is not None else tight_geom_box,
        "geom_box": geom_box,
        "depth_box": depth_box,
        "center_uv": [u_c, v_c],
        "pos_points": pos_pts,
        "neg_points": neg_pts,
        "has_depth_foreground": depth_box is not None,
        "z_table_obs": round(z_table_obs, 5) if z_table_obs is not None else None,
        "fg_mask_full": fg_mask_full,
    }
# end def build_relocalize_prompts


def compute_contour_width_at_grasp(polygon: List[List[int]],
                                   grasp_pt_base: np.ndarray,
                                   rz: float,
                                   T_base_cam: np.ndarray,
                                   calib: CalibBundle,
                                   work_pts_xy: np.ndarray,
                                   fallback_width: float) -> float:
    """
    计算抓取点处沿夹爪两指闭合方向 (X_gripper) 的物体轮廓真实宽度:
        1) 将 2D 分割轮廓多边形顶点射线与水平抓取平面 Z_base = grasp_pt_base[2] 求交, 得到基座 X-Y 平面米制多边形轮廓
        2) 过抓取点 grasp_xy 沿夹爪开合轴向 d_jaw 作直线与多边形各边求交:
           取离抓取点最近的正负两侧交点距离 (min(t>0) - max(t<0)), 即使面对 U 形/带柄凹形物体也能精确测得被夹持分支的局部宽度
        3) 结合顶部 3D 点云在夹爪指宽范围内的实测跨度做上界校验, 防止倾斜视角下高立柱侧面轮廓投影拉宽
    Args:
        polygon (List[List[int]]): 图像分割多边形顶点 [[u, v], ...]
        grasp_pt_base (np.ndarray): 基座系 3D 抓取点 [x, y, z], 单位: m
        rz (float): 末端旋转角, 单位: rad
        T_base_cam (np.ndarray): 相机到基座的 4*4 齐次变换矩阵
        calib (CalibBundle): 标定参数对象
        work_pts_xy (np.ndarray): 物体顶部截面 3D 点云的 X-Y 坐标, (N, 2)
        fallback_width (float): 退化情况下的回退宽度 (外接矩形短边), 单位: m
    Returns:
        (float): 抓取点处沿夹爪闭合方向的物体宽度, 单位: m
    """

    theta_jaw = float(rz) - calib.gripper_open_angle_in_end
    d_jaw = np.array([np.cos(theta_jaw), np.sin(theta_jaw)], dtype=np.float64)
    d_perp = np.array([-d_jaw[1], d_jaw[0]], dtype=np.float64)
    grasp_xy = grasp_pt_base[:2]
    z_plane = float(grasp_pt_base[2])

    # 1. 将 2D 轮廓射线投射到水平抓取平面 Z_base = z_plane
    fx, fy, cx, cy = calib.intrinsic
    R_bc = T_base_cam[:3, :3]
    t_bc = T_base_cam[:3, 3]

    pts_px = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    rays_cam = np.column_stack(((pts_px[:, 0] - cx) / fx, (pts_px[:, 1] - cy) / fy, np.ones(len(pts_px), dtype=np.float64)))
    rays_base = rays_cam @ R_bc.T

    valid_rays = rays_base[:, 2] < -1e-4
    contour_width: Optional[float] = None

    if np.all(valid_rays) and len(pts_px) >= 3:
        scales = (z_plane - t_bc[2]) / rays_base[:, 2]
        if np.all(scales > 0.02):
            poly_xy = t_bc[:2] + scales[:, None] * rays_base[:, :2]

            # 2. 计算直线 L(t) = grasp_xy + t * d_jaw 与多边形各边的有向交点参数 t
            t_hits: List[float] = []
            eps = 1e-9
            num_v = len(poly_xy)
            for idx in range(num_v):
                p0 = poly_xy[idx]
                p1 = poly_xy[(idx + 1) % num_v]
                seg = p1 - p0
                denom = float(d_jaw[0] * seg[1] - d_jaw[1] * seg[0])
                if abs(denom) < eps:
                    continue
                # end if

                delta = p0 - grasp_xy
                t_val = float(delta[0] * seg[1] - delta[1] * seg[0]) / denom
                u_val = float(delta[0] * d_jaw[1] - delta[1] * d_jaw[0]) / denom
                if -1e-6 <= u_val <= 1.0 + 1e-6:
                    t_hits.append(t_val)
                # end if
            # end for

            pos_t = [t for t in t_hits if t > 1e-5]
            neg_t = [t for t in t_hits if t < -1e-5]
            if pos_t and neg_t:
                contour_width = float(min(pos_t) - max(neg_t))
            elif len(t_hits) >= 2:
                contour_width = float(max(t_hits) - min(t_hits))
            # end if
        # end if
    # end if

    # 3. 计算夹爪指宽邻域内 3D 点云在夹爪闭合方向上的实测跨度 (补偿约 2mm 的 1 像素边界腐蚀量)
    half_pad = max(0.006, 0.5 * float(calib.gripper_body.width))
    perp_dist = np.abs((work_pts_xy - grasp_xy) @ d_perp)
    pad_pts = work_pts_xy[perp_dist <= half_pad]
    pts_width: Optional[float] = None
    if len(pad_pts) >= 5:
        jaw_proj = (pad_pts - grasp_xy) @ d_jaw
        pts_width = float(np.percentile(jaw_proj, 98) - np.percentile(jaw_proj, 2)) + 0.002
    # end if

    if contour_width is not None and contour_width > 1e-3:
        if pts_width is not None and contour_width > pts_width + 0.008:
            # 倾斜视角下高物体底部轮廓投影可能超出顶部真实截面, 此时采用 3D 点云截面宽度保护
            width_m = pts_width
        else:
            width_m = contour_width
        # end if
    elif pts_width is not None and pts_width > 1e-3:
        width_m = pts_width
    else:
        width_m = float(fallback_width)
    # end if

    return max(0.002, float(width_m))
# end def compute_contour_width_at_grasp


def localize_polygon_3d(polygon: List[List[int]],
                        depth_img: np.ndarray,
                        T_base_cam: np.ndarray,
                        calib: CalibBundle,
                        fixed_rz: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """
    基于实例分割多边形掩码与深度图, 在基座坐标系下通过真实 3D 点云解算物体位置、尺寸与旋转角 rz:
        1) 构建多边形掩码并做轻度腐蚀以剔除物体边缘混合深度飞点 (若物体极细小则自动保留原掩码)
        2) 提取掩码内全部有效深度像素, 采用 MAD 鲁棒统计滤波剔除深度异常离群点
        3) 逐像素反投影至相机系 3D 点并变换到基座系点云 pts_base (消除倾斜视角下常数深度反投影导致的透视畸变与立柱拉长伪影)
        4) 对较高物体优先提取顶部水平截面点集, 在基座 X-Y 平面拟合真实物理尺度的最小外接旋转矩形
        5) 沿外接矩形短边方向穿过中心的窄带点集求两端分位数中点作为抓取点 (确保弯曲/凹形物体的抓取点仍落在实体内部)
    Args:
        polygon (List[List[int]]): 分割多边形顶点像素列表 [[u, v], ...]
        depth_img (np.ndarray): 与彩色图对齐的深度图 (CV_16UC1 原始深度或 CV_32FC1 米制深度)
        T_base_cam (np.ndarray): 当前帧从相机坐标系到机械臂基座坐标系的 4*4 齐次变换矩阵
        calib (CalibBundle): 标定参数对象
        fixed_rz (Optional[float]): 若非 None (二次精定位阶段), 保持该 rz 不更新, 仅更新三维位置与尺寸
    Returns:
        (Optional[Dict[str, Any]]): 定位结果字典; 若掩码退化或无有效深度则返回 None
    """

    if polygon is None or len(polygon) < 3:
        return None
    # end if

    h, w = depth_img.shape[:2]
    contour = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
    contour[:, 0] = np.clip(contour[:, 0], 0, w - 1)
    contour[:, 1] = np.clip(contour[:, 1], 0, h - 1)

    raw_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(raw_mask, [contour.reshape(-1, 1, 2)], 1)

    # 轻度腐蚀 1 像素 (8邻域矩形核) 以完整剥离分割边界及对角线处的桌面背景泄漏与深度飞点
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    eroded_mask = cv2.erode(raw_mask, kernel, iterations=1)

    scale = 1.0 if depth_img.dtype in (np.float32, np.float64) else calib.depth_scale

    vs, us = np.where((eroded_mask > 0) & (depth_img > 0))
    if len(us) < 16:
        vs, us = np.where((raw_mask > 0) & (depth_img > 0))
    # end if

    if len(us) < 5:
        return None
    # end if

    z_cam = depth_img[vs, us].astype(np.float64) * scale
    valid_range = (z_cam >= 0.05) & (z_cam <= 1.20)
    if np.count_nonzero(valid_range) < 5:
        return None
    # end if

    us = us[valid_range].astype(np.float64)
    vs = vs[valid_range].astype(np.float64)
    z_cam = z_cam[valid_range]

    # 基于中位数绝对偏差 (MAD) 过滤掩码空洞透出的远端背景或孤立深度噪点
    med_z = float(np.median(z_cam))
    mad_z = float(np.median(np.abs(z_cam - med_z)))
    tol_z = float(np.clip(3.5 * 1.4826 * mad_z, 0.025, 0.12))
    inlier_mask = np.abs(z_cam - med_z) <= tol_z
    if np.count_nonzero(inlier_mask) >= 5:
        us = us[inlier_mask]
        vs = vs[inlier_mask]
        z_cam = z_cam[inlier_mask]
    # end if

    # 逐像素反投影至相机系并变换到基座系 3D 点云
    fx, fy, cx, cy = calib.intrinsic
    x_cam = (us - cx) * z_cam / fx
    y_cam = (vs - cy) * z_cam / fy
    pts_cam = np.column_stack((x_cam, y_cam, z_cam))

    R_bc = T_base_cam[:3, :3]
    t_bc = T_base_cam[:3, 3]
    pts_base = pts_cam @ R_bc.T + t_bc

    z_vals = pts_base[:, 2]
    z_top = float(np.percentile(z_vals, 90))
    z_bottom_mask = float(np.percentile(z_vals, 5))

    # 利用掩码外围环形邻域提取局部支撑桌面高度 z_table, 使得即使俯视仅拍到扁平/立方体顶面时也能准确测得物体真实高度
    inner_ring = cv2.dilate(raw_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    outer_ring = cv2.dilate(raw_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)), iterations=1)
    r_vs, r_us = np.where((outer_ring > 0) & (inner_ring == 0) & (depth_img > 0))

    z_table: Optional[float] = None
    has_table_ref = False
    if len(r_us) >= 20:
        rz_cam = depth_img[r_vs, r_us].astype(np.float64) * scale
        r_valid = (rz_cam >= 0.05) & (rz_cam <= 1.20)
        if np.count_nonzero(r_valid) >= 20:
            rz_cam = rz_cam[r_valid]
            rx_cam = (r_us[r_valid].astype(np.float64) - cx) * rz_cam / fx
            ry_cam = (r_vs[r_valid].astype(np.float64) - cy) * rz_cam / fy
            ring_z_base = rx_cam * R_bc[2, 0] + ry_cam * R_bc[2, 1] + rz_cam * R_bc[2, 2] + t_bc[2]

            lower_ring_z = ring_z_base[(ring_z_base < z_top - 0.003) & (ring_z_base > z_top - 0.35)]
            if len(lower_ring_z) >= 20:
                z_table = float(np.percentile(lower_ring_z, 25))
                has_table_ref = True
            # end if
        # end if
    # end if

    if has_table_ref and z_table is not None:
        z_bottom = min(z_bottom_mask, z_table)
        height_m = max(0.004, z_top - z_table)
    else:
        z_bottom = z_bottom_mask
        height_m = max(0.005, z_top - z_bottom_mask)
    # end if

    # 优先提取顶部 1.5cm 高度带内的截面点集拟合水平轮廓:
    # 既能滤除即使占比较小 (<5%) 的边缘桌面泄漏点, 又能消除较高物体单侧立面点密度带来的中心偏移
    upper_sel = z_vals >= (z_top - 0.015)
    if np.count_nonzero(upper_sel) >= max(20, int(0.15 * len(pts_base))):
        work_pts = pts_base[upper_sel]
    else:
        work_pts = pts_base
    # end if

    xy_pts = work_pts[:, :2]
    rr_base = cv2.minAreaRect(xy_pts.astype(np.float32))
    box_xy = cv2.boxPoints(rr_base).astype(np.float64)

    e01 = box_xy[1] - box_xy[0]
    e12 = box_xy[2] - box_xy[1]
    len01 = float(np.linalg.norm(e01))
    len12 = float(np.linalg.norm(e12))

    if len01 <= len12:
        short_w, long_l = max(len01, 1e-3), max(len12, 1e-3)
        short_dir = e01 / len01 if len01 > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
    else:
        short_w, long_l = max(len12, 1e-3), max(len01, 1e-3)
        short_dir = e12 / len12 if len12 > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)
    # end if

    long_dir = np.array([-short_dir[1], short_dir[0]], dtype=np.float64)
    rect_center_xy = np.mean(box_xy, axis=0)

    # 沿过矩形中心的短边轴线截取窄带点集求中点, 保证香蕉/手柄等凹形物体的抓取点仍位于实体中心而非空腔
    band_half_width = max(0.005, 0.15 * long_l)
    long_offsets = np.abs((xy_pts - rect_center_xy) @ long_dir)
    band_pts = xy_pts[long_offsets <= band_half_width]
    if len(band_pts) >= 5:
        s_proj = (band_pts - rect_center_xy) @ short_dir
        s_mid = 0.5 * (float(np.percentile(s_proj, 5)) + float(np.percentile(s_proj, 95)))
        grasp_xy = rect_center_xy + s_mid * short_dir
    else:
        grasp_xy = rect_center_xy
    # end if

    # 取抓取平面点附近局部邻域的物体表面高度作为抓取点 Z 坐标
    local_dists = np.linalg.norm(work_pts[:, :2] - grasp_xy, axis=1)
    local_z = work_pts[local_dists <= 0.015, 2]
    grasp_z = float(np.percentile(local_z, 75)) if len(local_z) >= 3 else z_top

    grasp_pt_base = np.array([grasp_xy[0], grasp_xy[1], grasp_z], dtype=np.float64)
    rect_pts_base = np.column_stack((box_xy, np.full(4, grasp_z, dtype=np.float64)))

    # 将 3D 抓取点反投回当前图像像素坐标, 供可视化绘制与多视角视野中心距离权重比较
    T_cam_base = inv_tf(T_base_cam)
    grasp_pt_cam = (T_cam_base @ np.append(grasp_pt_base, 1.0))[:3]
    if grasp_pt_cam[2] > 1e-3:
        gp_uv = calib.project_cam_points(grasp_pt_cam)[0]
        u_gp = int(np.clip(round(float(gp_uv[0])), 0, w - 1))
        v_gp = int(np.clip(round(float(gp_uv[1])), 0, h - 1))
        depth_at_grasp = float(grasp_pt_cam[2])
    else:
        u_gp = int(np.clip(round(float(np.mean(us))), 0, w - 1))
        v_gp = int(np.clip(round(float(np.mean(vs))), 0, h - 1))
        depth_at_grasp = med_z
    # end if

    if fixed_rz is not None:
        rz = wrap_angle_pi(float(fixed_rz))
    else:
        rz = calib.compute_grasp_rz_from_short_edge(
            short_edge_dir_xy=short_dir,
            ref_xy=(float(grasp_pt_base[0]), float(grasp_pt_base[1])),
        )
    # end if

    grasp_width_m = compute_contour_width_at_grasp(
        polygon=polygon,
        grasp_pt_base=grasp_pt_base,
        rz=rz,
        T_base_cam=T_base_cam,
        calib=calib,
        work_pts_xy=xy_pts,
        fallback_width=short_w,
    )

    # 提取 3D 轮廓凸包/采样点 (最多 24 个顶点) 供二次定位重投影紧致提示框使用
    hull_xy = cv2.convexHull(xy_pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    if len(hull_xy) > 24:
        step_idx = np.linspace(0, len(hull_xy) - 1, 24, dtype=int)
        hull_xy = hull_xy[step_idx]
    # end if
    contour_pts_3d_base = np.column_stack((hull_xy, np.full(len(hull_xy), grasp_z, dtype=np.float64)))

    xyz_list = [round(float(v), 5) for v in grasp_pt_base]
    dist_xy = round(float(np.hypot(grasp_pt_base[0], grasp_pt_base[1])), 5)

    return {
        "grasp_pixel": [u_gp, v_gp],
        "xyz_base": xyz_list,
        "grasp_pt_3d_base": xyz_list,
        "z_top": round(z_top, 5),
        "z_bottom": round(z_bottom, 5),
        "z_table": round(z_table, 5) if z_table is not None else None,
        "has_table_ref": bool(has_table_ref),
        "height_m": round(height_m, 4),
        "grasp_width_m": round(grasp_width_m, 4),
        "rz": round(float(rz), 5),
        "angle": round(float(rz), 5),
        "rz_deg": round(float(np.degrees(rz)), 2),
        "distance_xy_from_base": dist_xy,
        "size_xy": [round(long_l, 4), round(short_w, 4)],
        "depth_m": round(depth_at_grasp, 4),
        "rect_pts_3d_base": np.round(rect_pts_base, 5).tolist(),
        "contour_pts_3d_base": np.round(contour_pts_3d_base, 5).tolist(),
    }
# end def localize_polygon_3d


######################################################### 机械臂连接与 ROS2 相机采集会话 #########################################################


def connect_arm(ip: str = "10.42.0.101",
                arm_index: int = 0,
                speed_level: int = 50,
                use_pf_mode: bool = True) -> Any:
    """
    延迟导入并初始化 CARM 机械臂封装类, 默认采用 PF (力位混合) 模式以防止碰撞损坏末端及夹爪
    Args:
        ip (str): 机械臂控制器 IP 地址
        arm_index (int): 机械臂索引号, 默认为 0
        speed_level (int): 运动速度等级, 范围 1~100
        use_pf_mode (bool): 是否使用 PF 力位混合模式 (默认 True; 为 False 时使用 POSITION 位置模式)
    Returns:
        (ArmWrapper): 已连接并完成模式配置的机械臂实例
    """

    from core.arm_wrapper import ArmWrapper

    mode = ArmWrapper.ControlMode.PF if use_pf_mode else ArmWrapper.ControlMode.POSITION
    arm = ArmWrapper(ip=ip, control_mode=mode, speed_level=speed_level, arm_index=arm_index)

    if not arm.is_connected():
        raise RuntimeError(f"Failed to connect to CARM at ip={ip}, arm_index={arm_index}")
    # end if

    if not arm.set_control_mode(mode):
        mode_name = "PF" if use_pf_mode else "POSITION"
        raise RuntimeError(f"Failed to switch CARM control mode to {mode_name} ({mode}).")
    # end if

    return arm
# end def connect_arm


class RgbdSession:
    """
    ROS2 CamNode 生命周期管理类, 用于同步采集 RGB-D 帧并执行多帧深度均值滤波与去畸变
    """

    def __init__(self,
                 color_topic: str,
                 depth_topic: str,
                 reliability: int = 1) -> None:
        """
        构造函数: 初始化 rclpy 与同步双话题订阅节点 CamNode
        Args:
            color_topic (str): 彩色图像 ROS2 话题名
            depth_topic (str): 对齐深度图 ROS2 话题名
            reliability (int): QoS 可靠性策略, 0=SYSTEM_DEFAULT, 1=RELIABLE, 2=BEST_EFFORT
        """

        import rclpy
        from core.cam_ros_utils import CamNode

        self._rclpy = rclpy
        self._owns_rclpy = not rclpy.ok()
        if self._owns_rclpy:
            rclpy.init()
        # end if

        self.cam_node = CamNode([color_topic, depth_topic], reliability=reliability)
    # end def __init__

    def capture(self,
                calib: Optional[CalibBundle] = None,
                timeout_sec: float = 5.0,
                filter_frames: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        连续采集多帧同步 RGB-D 图像, 对深度帧做均值滤波降噪并对 RGB 与 Depth 同步去畸变
        Args:
            calib (Optional[CalibBundle]): 标定参数对象, 非空时自动执行同步去畸变
            timeout_sec (float): 单次采图超时秒数
            filter_frames (int): 连续采集并参与深度均值滤波的帧数, 默认为 3
        Returns:
            (Tuple[np.ndarray, np.ndarray]): (bgr_img CV_8UC3, depth_img CV_16UC1/CV_32FC1)
        """

        from core.vision_utils import depth_mean_filter

        num = max(1, int(filter_frames))
        frames = self.cam_node.get_frames(frames_num=num, timeout_sec=timeout_sec, do_spin_once=True)
        if not frames:
            raise RuntimeError("Failed to capture synchronized RGB-D frames from ROS2 camera topics.")
        # end if

        rgb_or_bgr = frames[-1][0]
        if rgb_or_bgr.ndim == 3 and rgb_or_bgr.shape[2] == 3:
            bgr_img = cv2.cvtColor(rgb_or_bgr, cv2.COLOR_RGB2BGR)
        else:
            bgr_img = rgb_or_bgr
        # end if

        depth_list = [f[1] for f in frames]
        if len(depth_list) > 1 and depth_list[0].dtype == np.uint16:
            depth_img = depth_mean_filter(depth_list, obs_ratio=0.5)
        else:
            depth_img = depth_list[-1]
        # end if

        if calib is not None:
            bgr_img = calib.undistort_bgr(bgr_img)
        # end if

        return bgr_img, depth_img
    # end def capture

    def close(self) -> None:
        """
        销毁 ROS2 相机节点并在本会话初始化过 rclpy 时执行清理关闭
        """

        try:
            if self.cam_node is not None:
                self.cam_node.destroy_node()
                self.cam_node = None
            # end if
        finally:
            if self._owns_rclpy and self._rclpy.ok():
                self._rclpy.shutdown()
            # end if
        # end try
    # end def close

    def __enter__(self) -> "RgbdSession":
        return self
    # end def __enter__

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
    # end def __exit__
# end class RgbdSession
