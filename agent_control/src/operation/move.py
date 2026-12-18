# -*- coding: utf-8 -*-
"""
机械臂基础状态查询、4 自由度末端移动与夹爪控制模块

主要内容:
- 子操作模式 (--mode):
  - state   : 查询当前末端 4D 位姿 (x, y, z, rz)、6 轴关节角与夹爪距离
  - move    : 控制末端在 PF (力位混合) 模式下移动到指定 (x, y, z, [rz]) 位姿 (默认末端 Z 轴竖直向下,
              未指定 rz 时 X 轴沿基座 X-Y 平面投影方向), 或通过 --joints 移动到指定关节角
              (例如传入全零关节角 '[0,0,0,0,0,0]' 即可回零位); 可同时传入 --gripper_dist 控制夹爪
  - gripper : 单独控制夹爪张开/闭合距离 (0.0 ~ 0.08 m)

依赖:
  - NumPy
  - 本工程 core 模块、agent_control.src.operation.common
"""

import argparse
import logging
import os
import sys
import time
from typing import Any, Dict, Optional

import numpy as np

code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(os.path.join(code_dir, "../../../"))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from agent_control.src.operation.common import (
    connect_arm,
    emit_result,
    matrix_to_pose4d,
    parse_float_list,
    pose4d_to_matrix,
    read_arm_state,
    setup_logging,
    str_to_bool,
    validate_target_xyz,
)
from core.utils import PRINT_BLUE, PRINT_GREEN, PRINT_RED, PRINT_RESET

logger = logging.getLogger(__name__)


######################################################### 函数定义 #########################################################


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数
    Returns:
        (argparse.Namespace): 解析后的命令行参数对象
    """

    parser = argparse.ArgumentParser(description="CARM 4自由度末端移动、状态查询与夹爪控制 (PF 力位混合模式)")

    parser.add_argument(
        "--mode",
        type=str,
        default="move",
        choices=["state", "move", "gripper"],
        help="子操作模式: state(查询状态) / move(移动末端与可选夹爪) / gripper(仅控制夹爪)",
    )
    parser.add_argument("--ip", type=str, default="10.42.0.101", help="机械臂 IP 地址")
    parser.add_argument("--arm_index", type=int, default=0, help="机械臂索引号")
    parser.add_argument("--speed_level", type=int, default=50, help="机械臂速度等级 (1~100)")

    parser.add_argument("--xyz", type=str, default="", help="目标末端位置 '[x, y, z]' (单位: m)")
    parser.add_argument("--rz", type=float, default=None, help="绕竖直 Z 轴的旋转角 (单位: rad, 可选)")
    parser.add_argument("--rz_deg", type=float, default=None, help="绕竖直 Z 轴的旋转角 (单位: deg, 可选, 与 --rz 二选一)")
    parser.add_argument(
        "--joints",
        type=str,
        default="",
        help="直接指定关节角列表 (单位: rad), 例如传入 '[0, 0, 0, 0, 0, 0]' 即可回到零位",
    )

    parser.add_argument(
        "--move_line",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="是否使用笛卡尔直线插补移动 (0/1)",
    )
    parser.add_argument(
        "--approach_offset",
        type=float,
        default=0.0,
        help="可选上方接近偏移 (m), >0 时先移动到 z+approach_offset 再直线下降到 z",
    )

    parser.add_argument("--gripper_dist", type=float, default=None, help="目标夹爪张开距离 (0.0~0.08 m)")
    parser.add_argument("--grip_force", type=float, default=25.0, help="夹爪夹持力 (0~100 N)")

    # 安全工作空间参数 (可通过 config.sh 统一配置)
    parser.add_argument("--min_z_end", type=float, default=0.22, help="末端防撞最低 Z 高度下限 (单位: m)")
    parser.add_argument("--max_z_end", type=float, default=0.46, help="末端最高 Z 高度上限 (单位: m)")
    parser.add_argument("--min_xy_radius", type=float, default=0.10, help="基座平面最小水平半径 (单位: m)")
    parser.add_argument("--max_xy_radius", type=float, default=0.45, help="基座平面最大水平半径 (单位: m)")

    parser.add_argument(
        "--dry_run",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="仅校验参数并输出目标位姿, 不连接机械臂执行 (0/1)",
    )
    parser.add_argument(
        "--debug",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="开启调试日志 (0/1)",
    )

    return parser.parse_args()
# end def parse_args


def resolve_rz(args: argparse.Namespace) -> Optional[float]:
    """
    从命令行参数解析可选的旋转角 rz (统一转为弧度)
    Args:
        args (argparse.Namespace): 命令行参数对象
    Returns:
        (Optional[float]): 旋转角 rz (单位: rad); 未指定时返回 None
    """

    if args.rz is not None and args.rz_deg is not None:
        raise ValueError("Specify at most one of --rz (rad) and --rz_deg (deg).")
    # end if

    if args.rz is not None:
        return float(args.rz)
    # end if

    if args.rz_deg is not None:
        return float(np.radians(args.rz_deg))
    # end if

    return None
# end def resolve_rz


def run() -> None:
    """
    执行状态查询、末端移动或夹爪控制主流程
    """

    args = parse_args()
    setup_logging(args.debug)

    mode = args.mode
    rz_opt = resolve_rz(args)
    xyz = parse_float_list(args.xyz, expected_len=3, name="--xyz") if args.xyz.strip() else None
    joints = parse_float_list(args.joints, name="--joints") if args.joints.strip() else None

    if args.gripper_dist is not None and not (0.0 <= args.gripper_dist <= 0.085):
        raise ValueError(f"--gripper_dist={args.gripper_dist} out of valid range [0.0, 0.085] m.")
    # end if

    target_T: Optional[np.ndarray] = None
    rz_used: Optional[float] = None

    if mode == "move" and joints is None:
        if xyz is None and args.gripper_dist is not None:
            # 仅传入了 --gripper_dist 时自动切换为夹爪单步操作
            mode = "gripper"
        elif xyz is None:
            raise ValueError("In --mode move, provide --xyz '[x,y,z]', --joints '[...]', or --gripper_dist.")
        # end if
    # end if

    if xyz is not None:
        validate_target_xyz(
            xyz[0],
            xyz[1],
            xyz[2],
            min_z_end=args.min_z_end,
            max_z_end=args.max_z_end,
            min_xy_radius=args.min_xy_radius,
            max_xy_radius=args.max_xy_radius,
            label="move_xyz",
        )

        if args.approach_offset > 0:
            validate_target_xyz(
                xyz[0],
                xyz[1],
                xyz[2] + args.approach_offset,
                min_z_end=args.min_z_end,
                max_z_end=args.max_z_end,
                min_xy_radius=args.min_xy_radius,
                max_xy_radius=args.max_xy_radius,
                label="move_approach_xyz",
            )
        # end if

        target_T, rz_used = pose4d_to_matrix(xyz[0], xyz[1], xyz[2], rz=rz_opt)
    # end if

    if args.dry_run:
        info: Dict[str, Any] = {
            "ok": True,
            "operation": f"move:{mode}",
            "dry_run": True,
            "control_mode": "PF",
            "target_gripper_dist": args.gripper_dist,
        }

        if target_T is not None:
            info["target_pose"] = matrix_to_pose4d(target_T)
            info["target_T_base_end"] = np.round(target_T, 6).tolist()
        # end if

        if joints is not None:
            info["target_joints"] = joints
        # end if

        emit_result(info, exit_code=0)
    # end if

    # 连接机械臂并启用 PF 力位混合防撞模式
    arm = connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)

    # 1. 状态查询模式
    if mode == "state":
        state = read_arm_state(arm)
        logger.info(
            f"Arm state: xyz={PRINT_GREEN}{state['xyz']}{PRINT_RESET}, "
            f"rz={PRINT_GREEN}{state['rz']:.4f} rad ({state['rz_deg']:.1f} deg){PRINT_RESET}, "
            f"gripper={PRINT_GREEN}{state['gripper_dist']:.4f} m{PRINT_RESET}"
        )
        emit_result({"ok": True, "operation": "move:state", "arm_state": state}, exit_code=0)
    # end if

    # 2. 单独夹爪控制模式
    if mode == "gripper":
        if args.gripper_dist is None:
            raise ValueError("--gripper_dist is required when --mode gripper.")
        # end if

        logger.info(f"{PRINT_BLUE}Setting gripper_dist={args.gripper_dist:.4f} m ...{PRINT_RESET}")
        if not arm.set_gripper_dist(float(args.gripper_dist), grip_force=float(args.grip_force)):
            raise RuntimeError(f"Failed to set gripper distance to {args.gripper_dist:.4f} m.")
        # end if

        time.sleep(0.4)
        emit_result(
            {
                "ok": True,
                "operation": "move:gripper",
                "target_gripper_dist": args.gripper_dist,
                "arm_state": read_arm_state(arm),
            },
            exit_code=0,
        )
    # end if

    # 3. 末端移动模式 (关节角或笛卡尔 4D 位姿)
    if joints is not None:
        logger.info(f"{PRINT_BLUE}Moving arm to target joints={joints} ...{PRINT_RESET}")
        if not arm.set_joints(joints, move_line=args.move_line):
            raise RuntimeError(f"Failed to move arm to joints={joints}.")
        # end if
    elif target_T is not None:
        assert xyz is not None and rz_used is not None
        logger.info(
            f"{PRINT_BLUE}Moving arm to xyz={xyz}, rz={rz_used:.4f} rad ({np.degrees(rz_used):.1f} deg) ...{PRINT_RESET}"
        )

        if args.approach_offset > 0:
            approach_T = target_T.copy()
            approach_T[2, 3] += float(args.approach_offset)

            if not arm.set_pose(approach_T, move_line=False):
                raise RuntimeError("Failed to move arm to approach pose above target.")
            # end if

            if not arm.set_pose(target_T, move_line=True):
                raise RuntimeError("Failed to descend linearly from approach pose to target pose.")
            # end if
        else:
            if not arm.set_pose(target_T, move_line=args.move_line):
                raise RuntimeError("Failed to move arm to specified 4D pose.")
            # end if
        # end if
    # end if

    if args.gripper_dist is not None:
        logger.info(f"{PRINT_BLUE}Setting gripper_dist={args.gripper_dist:.4f} m ...{PRINT_RESET}")
        if not arm.set_gripper_dist(float(args.gripper_dist), grip_force=float(args.grip_force)):
            raise RuntimeError(f"Failed to set gripper distance to {args.gripper_dist:.4f} m.")
        # end if

        time.sleep(0.4)
    # end if

    emit_result(
        {
            "ok": True,
            "operation": "move:move",
            "control_mode": "PF",
            "target_xyz": xyz,
            "target_rz": round(rz_used, 5) if rz_used is not None else None,
            "target_joints": joints,
            "target_gripper_dist": args.gripper_dist,
            "arm_state": read_arm_state(arm),
        },
        exit_code=0,
    )
# end def run


######################################################### 主函数 #########################################################


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        logger.error(f"{PRINT_RED}{exc}{PRINT_RESET}")
        emit_result({"ok": False, "operation": "move", "error": str(exc)}, exit_code=1)
    # end try
# end if
