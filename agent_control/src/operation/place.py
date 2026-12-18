# -*- coding: utf-8 -*-
"""
物体安全放置操作模块

主要内容:
- 在 PF (力位混合) 模式下运行, 防止放置接触桌面或障碍时损坏末端与夹爪
- 支持传入目标末端放置位置 --xyz '[x, y, z]' (或仅传平面坐标 --place_xy '[x, y]' 配合默认放置高度 --place_z_end)
  及可选旋转角 --rz / --rz_deg (未指定时默认 X 轴沿基座 X-Y 平面投影方向, 或通过 --keep_current_rz 保持当前夹持朝向)
- 五步防扫碰执行序列:
  1) 若当前高度较低, 先原地竖直抬升到安全转运高度
  2) 平移到目标放置点正上方 (z_place + approach_z_offset)
  3) 竖直直线下降到放置高度 z_place
  4) 张开夹爪释放物体
  5) 竖直直线抬升撤离

依赖:
  - NumPy
  - 本工程 core 模块、agent_control.src.operation.common
"""

import argparse
import logging
import os
import sys
import time
from typing import Optional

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
from core.utils import PRINT_BLUE, PRINT_RED, PRINT_RESET

logger = logging.getLogger(__name__)


######################################################### 函数定义 #########################################################


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数
    Returns:
        (argparse.Namespace): 解析后的参数对象
    """

    parser = argparse.ArgumentParser(description="CARM 4自由度物体安全放置操作 (PF 力位混合模式)")

    parser.add_argument("--ip", type=str, default="10.42.0.101", help="机械臂 IP 地址")
    parser.add_argument("--arm_index", type=int, default=0, help="机械臂索引")
    parser.add_argument("--speed_level", type=int, default=50, help="机械臂速度等级 (1~100)")

    parser.add_argument("--xyz", type=str, default="", help="目标放置末端位置 '[x, y, z]' (单位: m)")
    parser.add_argument("--place_xy", type=str, default="", help="可选: 仅指定放置平面位置 '[x, y]' (m), Z 使用 --place_z_end")
    parser.add_argument("--place_z_end", type=float, default=0.23, help="配合 --place_xy 使用的末端放置 Z 高度 (m)")

    parser.add_argument("--rz", type=float, default=None, help="目标放置旋转角 rz (rad, 可选)")
    parser.add_argument("--rz_deg", type=float, default=None, help="目标放置旋转角 rz (deg, 可选)")
    parser.add_argument(
        "--keep_current_rz",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="保持当前夹持朝向 rz 不旋转 (0/1)",
    )

    parser.add_argument("--approach_z_offset", type=float, default=0.10, help="放置点正上方预接近高度偏移 (m)")
    parser.add_argument("--retreat_z_offset", type=float, default=0.10, help="松开夹爪后的竖直撤离高度偏移 (m)")
    parser.add_argument("--open_gripper_dist", type=float, default=0.070, help="释放物体时的夹爪张开距离 (m)")
    parser.add_argument("--grip_force", type=float, default=25.0, help="夹爪控制力 (N)")

    # 安全工作空间参数
    parser.add_argument("--min_z_end", type=float, default=0.22, help="末端防撞最低 Z 高度下限 (m)")
    parser.add_argument("--max_z_end", type=float, default=0.46, help="末端最高 Z 高度上限 (m)")
    parser.add_argument("--min_xy_radius", type=float, default=0.10, help="最小水平半径 (m)")
    parser.add_argument("--max_xy_radius", type=float, default=0.45, help="最大水平半径 (m)")

    parser.add_argument(
        "--dry_run",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="仅做安全与运动规划校验, 不连接机械臂 (0/1)",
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
    从命令行参数解析可选的目标旋转角 rz (统一转为弧度)
    Args:
        args (argparse.Namespace): 命令行参数对象
    Returns:
        (Optional[float]): 旋转角 rz (单位: rad); 未指定时返回 None
    """

    if args.rz is not None and args.rz_deg is not None:
        raise ValueError("Specify at most one of --rz and --rz_deg.")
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
    执行安全抬升、平移、直线下放、释放与撤离主流程
    """

    args = parse_args()
    setup_logging(args.debug)

    if args.xyz.strip():
        vals = parse_float_list(args.xyz, name="--xyz")
        assert vals is not None
        if len(vals) == 2:
            px, py, pz = vals[0], vals[1], max(float(args.place_z_end), float(args.min_z_end))
        elif len(vals) == 3:
            px, py, pz = vals[0], vals[1], vals[2]
        else:
            raise ValueError(f"--xyz expects 3 floats '[x,y,z]' (or 2 floats '[x,y]'), got: {args.xyz}")
        # end if
    elif args.place_xy.strip():
        xy = parse_float_list(args.place_xy, expected_len=2, name="--place_xy")
        assert xy is not None
        px, py = xy[0], xy[1]
        pz = max(float(args.place_z_end), float(args.min_z_end))
    else:
        raise ValueError("Provide --xyz '[x, y, z]' or --place_xy '[x, y]' for placement.")
    # end if

    z_approach = min(pz + float(args.approach_z_offset), float(args.max_z_end) - 0.01)
    z_retreat = min(pz + float(args.retreat_z_offset), float(args.max_z_end) - 0.01)

    validate_target_xyz(
        px, py, pz, args.min_z_end, args.max_z_end, args.min_xy_radius, args.max_xy_radius, label="place_pose"
    )
    validate_target_xyz(
        px,
        py,
        z_approach,
        args.min_z_end,
        args.max_z_end,
        args.min_xy_radius,
        args.max_xy_radius,
        label="place_approach_pose",
    )

    rz_opt = resolve_rz(args)

    if args.dry_run:
        T_place, _ = pose4d_to_matrix(px, py, pz, rz=rz_opt)
        emit_result(
            {
                "ok": True,
                "operation": "place",
                "dry_run": True,
                "control_mode": "PF",
                "place_pose": matrix_to_pose4d(T_place),
                "approach_z": round(z_approach, 5),
                "retreat_z": round(z_retreat, 5),
                "open_gripper_dist": args.open_gripper_dist,
            },
            exit_code=0,
        )
    # end if

    arm = connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)
    curr_T = arm.get_pose()
    curr_pose4d = matrix_to_pose4d(curr_T)

    if rz_opt is None and args.keep_current_rz:
        rz_opt = float(curr_pose4d["rz"])
    # end if

    T_approach, rz_used = pose4d_to_matrix(px, py, z_approach, rz=rz_opt)
    T_place, _ = pose4d_to_matrix(px, py, pz, rz=rz_used)
    T_retreat, _ = pose4d_to_matrix(px, py, z_retreat, rz=rz_used)

    # 1. 若当前高度低于安全转运高度, 先原地竖直抬升避免抓着物体横向扫碰其他桌面物体
    curr_z = float(curr_T[2, 3])
    if curr_z < z_approach - 0.01:
        T_safe_lift = curr_T.copy()
        T_safe_lift[2, 3] = z_approach
        logger.info(
            f"{PRINT_BLUE}[Place 1/5] Lifting vertically at current XY to safe transit z={z_approach:.4f} m ...{PRINT_RESET}"
        )
        if not arm.set_pose(T_safe_lift, move_line=True):
            raise RuntimeError("Failed to lift vertically to safe transit height before placement.")
        # end if
    # end if

    # 2. 移动到放置点正上方
    logger.info(
        f"{PRINT_BLUE}[Place 2/5] Moving above place target: xyz=[{px:.4f}, {py:.4f}, {z_approach:.4f}], "
        f"rz={np.degrees(rz_used):.1f} deg ...{PRINT_RESET}"
    )
    if not arm.set_pose(T_approach, move_line=False):
        raise RuntimeError("Failed to move above target placement pose.")
    # end if

    # 3. 竖直直线下降到放置位
    logger.info(f"{PRINT_BLUE}[Place 3/5] Descending vertically to place pose z={pz:.4f} m ...{PRINT_RESET}")
    if not arm.set_pose(T_place, move_line=True):
        raise RuntimeError("Failed to descend linearly to placement height.")
    # end if

    # 4. 张开夹爪释放
    logger.info(
        f"{PRINT_BLUE}[Place 4/5] Opening gripper to {args.open_gripper_dist:.4f} m to release object ...{PRINT_RESET}"
    )
    if not arm.set_gripper_dist(float(args.open_gripper_dist), grip_force=float(args.grip_force)):
        raise RuntimeError("Failed to open gripper during placement.")
    # end if
    time.sleep(0.5)

    # 5. 竖直直线抬升撤离
    logger.info(f"{PRINT_BLUE}[Place 5/5] Retreating vertically to z={z_retreat:.4f} m ...{PRINT_RESET}")
    if not arm.set_pose(T_retreat, move_line=True):
        raise RuntimeError("Failed to retreat vertically after releasing object.")
    # end if

    emit_result(
        {
            "ok": True,
            "operation": "place",
            "control_mode": "PF",
            "place_xyz": [round(px, 5), round(py, 5), round(pz, 5)],
            "rz": round(rz_used, 5),
            "rz_deg": round(float(np.degrees(rz_used)), 2),
            "approach_z": round(z_approach, 5),
            "retreat_z": round(z_retreat, 5),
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
        emit_result({"ok": False, "operation": "place", "error": str(exc)}, exit_code=1)
    # end try
# end if
