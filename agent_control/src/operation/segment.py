# -*- coding: utf-8 -*-
"""
桌面物体识别、实例分割与多视角 3D 定位融合模块

主要内容:
- 采用构型无关的笛卡尔检测位姿列表 DETECT_POSE_LIST (支持 [x,y,z]、[x,y,z,rz] 或 [tx,ty,tz,qx,qy,qz,qw]),
  兼容不同机械臂构型, 在 PF 力位混合模式下执行巡检
- 子操作模式 (--mode):
  - capture : 采集当前视角下经过滤波与去畸变的 RGB-D 帧并保存当下机械臂/相机位姿
  - single  : 在当前单视角下 (或基于离线保存的 RGB-D 图像) 调用分割服务端识别物体并解算基座系 3D 位姿
  - scan    : 控制机械臂依次前往 DETECT_POSE_LIST 各笛卡尔位姿识别物体, 按空间距离与图像中心优先融合, 输出 scene_objects.json

依赖:
  - OpenCV、NumPy、ROS2 (rclpy)
  - 本工程 core 模块、agent_control.src.segment.lm_segmentor_client
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(os.path.join(code_dir, "../../../"))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from agent_control.src.operation.common import (
    CalibBundle,
    RgbdSession,
    connect_arm,
    emit_result,
    localize_polygon_3d,
    parse_pose_to_matrix,
    pose4d_to_matrix,
    read_arm_state,
    setup_logging,
    str_to_bool,
    to_jsonable,
    validate_target_xyz,
)
from agent_control.src.segment.lm_segmentor_client import LmSegmentorClient
from agent_control.src.segment.sam_with_bbox import draw_label, make_palette
from core.utils import PRINT_BLUE, PRINT_GREEN, PRINT_RED, PRINT_RESET

logger = logging.getLogger(__name__)


######################################################### 全局常量 #########################################################

DEFAULT_DETECT_POSE_LIST = [
    [0.18, 0.16, 0.38],
    [0.22, 0.00, 0.38],
    [0.18, -0.16, 0.38],
]
"""默认的左/中/右三个高位俯视笛卡尔检测位姿 [x, y, z] (单位: m, 末端 Z 轴竖直向下, rz 自动沿径向投影), 兼容不同机械臂构型"""


######################################################### 函数定义 #########################################################


def draw_detections_3d(bgr_img: np.ndarray,
                       objects: List[Dict[str, Any]],
                       alpha: float = 0.4) -> np.ndarray:
    """
    在图像上叠加绘制分割掩码、检测框、抓取像素中心点及基座系 3D 位置与角度标注
    Args:
        bgr_img (np.ndarray): 输入 BGR 图像, CV_8UC3
        objects (List[Dict[str, Any]]): 已完成 3D 定位的物体结果列表
        alpha (float): 掩码半透明叠加系数, 范围 [0.0, 1.0]
    Returns:
        (np.ndarray): 绘制完成的可视化图像, CV_8UC3
    """

    img_h, img_w = bgr_img.shape[:2]
    palette = make_palette(max(len(objects), 1))
    overlay = bgr_img.copy()

    for obj, color in zip(objects, palette):
        poly = obj.get("polygon", [])
        if len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], color)
        # end if
    # end for

    blend_alpha = float(np.clip(alpha, 0.0, 1.0))
    vis = cv2.addWeighted(overlay, blend_alpha, bgr_img, 1.0 - blend_alpha, 0.0)

    for idx, (obj, color) in enumerate(zip(objects, palette)):
        poly = obj.get("polygon", [])
        if len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
            cv2.drawContours(vis, [pts], -1, (0, 255, 0), 2)
        # end if

        box = obj.get("box", [])
        if len(box) == 4:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
        # end if

        gp = obj.get("grasp_pixel")
        if gp and len(gp) == 2:
            cv2.circle(vis, (int(gp[0]), int(gp[1])), 5, (0, 0, 255), -1)
            cv2.circle(vis, (int(gp[0]), int(gp[1])), 7, (255, 255, 255), 1)
        # end if

        xyz = obj.get("xyz_base")
        label = obj.get("label", "unknown")
        rz_deg = obj.get("rz_deg", 0.0)
        text = f"{label} ({xyz[0]:.2f},{xyz[1]:.2f},{xyz[2]:.2f}m, {rz_deg:.0f}d)" if xyz else label

        anchor = (int(box[0]), int(box[1])) if len(box) == 4 else (10, 25 + idx * 22)
        anchor = (int(np.clip(anchor[0], 2, max(2, img_w - 220))), int(np.clip(anchor[1], 18, img_h - 6)))
        draw_label(vis, text, anchor, color)
    # end for

    return vis
# end def draw_detections_3d


def detect_and_localize_frame(bgr_img: np.ndarray,
                              depth_img: np.ndarray,
                              T_base_end: np.ndarray,
                              calib: CalibBundle,
                              client: LmSegmentorClient,
                              view_idx: int = 0) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    对单帧去畸变后的 RGB-D 图像请求服务端分割, 并解算所有有效物体在基座坐标系下的 3D 位置与抓取角 rz
    Args:
        bgr_img (np.ndarray): 去畸变后的 BGR 彩色图, CV_8UC3
        depth_img (np.ndarray): 与彩色图对齐去畸变后的深度图, CV_16UC1/CV_32FC1
        T_base_end (np.ndarray): 拍摄该帧时的机械臂末端位姿矩阵, 4*4
        calib (CalibBundle): 相机与手眼标定参数对象
        client (LmSegmentorClient): 分割服务 WebSocket 客户端
        view_idx (int): 当前观测视角索引号
    Returns:
        (Tuple[List[Dict[str, Any]], np.ndarray]): (定位成功的物体字典列表, 可视化标注图像)
    """

    seg_res = client.segment(bgr_img)
    raw_objects = seg_res.get("objects", [])
    T_base_cam = T_base_end @ calib.T_end_cam

    localized: List[Dict[str, Any]] = []
    for obj in raw_objects:
        polygon = obj.get("polygon", [])
        loc = localize_polygon_3d(polygon=polygon, depth_img=depth_img, T_base_cam=T_base_cam, calib=calib)
        if loc is None:
            logger.warning(f"Skip object '{obj.get('label')}' due to invalid depth or degenerate polygon.")
            continue
        # end if

        localized.append(
            {
                "label": obj.get("label", "unknown"),
                "score": round(float(obj.get("score", 1.0)), 4),
                "box": [int(v) for v in obj.get("box", [])],
                "polygon": polygon,
                "view_idx": int(view_idx),
                **loc,
            }
        )
    # end for

    vis_img = draw_detections_3d(bgr_img, localized)
    return localized, vis_img
# end def detect_and_localize_frame


def merge_multi_view_objects(total_list: List[Dict[str, Any]],
                             new_list: List[Dict[str, Any]],
                             img_size_wh: Tuple[int, int],
                             merge_dist_m: float = 0.05) -> None:
    """
    将新视角的 3D 检测结果合并入全局列表:
        - 基座系三维距离小于 merge_dist_m 的结果视为同一物体重复观测
        - 重复观测中保留抓取像素点更靠近相机图像光学中心的结果 (透视与边缘深度误差更小)
    Args:
        total_list (List[Dict[str, Any]]): 全局累积物体结果列表 (原地更新)
        new_list (List[Dict[str, Any]]): 当前视角新增物体列表
        img_size_wh (Tuple[int, int]): 图像分辨率 (width, height)
        merge_dist_m (float): 同一物体空间合并距离阈值, 单位: m
    """

    img_center = np.array([img_size_wh[0] * 0.5, img_size_wh[1] * 0.5], dtype=np.float64)

    for new_obj in new_list:
        if not new_obj:
            continue
        # end if

        new_xyz = np.asarray(new_obj["xyz_base"], dtype=np.float64)
        is_dup = False

        for idx, exist_obj in enumerate(total_list):
            exist_xyz = np.asarray(exist_obj["xyz_base"], dtype=np.float64)
            if float(np.linalg.norm(new_xyz - exist_xyz)) < float(merge_dist_m):
                is_dup = True
                new_d = float(np.linalg.norm(np.asarray(new_obj["grasp_pixel"], dtype=np.float64) - img_center))
                old_d = float(np.linalg.norm(np.asarray(exist_obj["grasp_pixel"], dtype=np.float64) - img_center))
                if new_d < old_d:
                    total_list[idx] = new_obj
                # end if
                break
            # end if
        # end for

        if not is_dup:
            total_list.append(new_obj)
        # end if
    # end for
# end def merge_multi_view_objects


def summarize_objects(objects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    提取精简版物体定位摘要供终端 JSON 打印与 Agent 快速读取 (完整多边形点列保留在 scene_objects.json 中)
    Args:
        objects (List[Dict[str, Any]]): 完整物体结果列表
    Returns:
        (List[Dict[str, Any]]): 剔除冗长 polygon 字段后的物体摘要列表
    """

    summary = []
    for obj in objects:
        summary.append(
            {
                "object_id": obj.get("object_id"),
                "label": obj.get("label"),
                "xyz_base": obj.get("xyz_base"),
                "rz": obj.get("rz"),
                "rz_deg": obj.get("rz_deg"),
                "size_xy": obj.get("size_xy"),
                "grasp_width_m": obj.get("grasp_width_m"),
                "height_m": obj.get("height_m"),
                "distance_xy_from_base": obj.get("distance_xy_from_base"),
                "score": obj.get("score"),
                "view_idx": obj.get("view_idx"),
            }
        )
    # end for

    return summary
# end def summarize_objects


def save_scene_json(objects: List[Dict[str, Any]],
                    scene_path: str) -> None:
    """
    为物体分配递增 object_id 并保存桌面物体清单至 JSON 文件
    Args:
        objects (List[Dict[str, Any]]): 物体定位结果列表
        scene_path (str): 输出 JSON 文件路径
    """

    for idx, obj in enumerate(objects):
        obj["object_id"] = idx
    # end for

    os.makedirs(os.path.dirname(scene_path), exist_ok=True)
    payload = {
        "valid": True,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(objects),
        "objects": to_jsonable(objects),
    }

    with open(scene_path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    # end with

    logger.info(f"Saved {len(objects)} objects to: {PRINT_GREEN}{scene_path}{PRINT_RESET}")
# end def save_scene_json


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数
    Returns:
        (argparse.Namespace): 解析后的参数对象
    """

    parser = argparse.ArgumentParser(description="桌面物体多视角识别、实例分割与 3D 定位融合 (PF 模式 + DETECT_POSE_LIST)")

    parser.add_argument(
        "--mode",
        type=str,
        default="scan",
        choices=["capture", "single", "scan"],
        help="子操作模式: capture(仅拍RGBD帧与位姿) / single(单视角识别定位) / scan(多视角巡检融合)",
    )
    parser.add_argument("--ip", type=str, default="10.42.0.101", help="机械臂 IP 地址")
    parser.add_argument("--arm_index", type=int, default=0, help="机械臂索引")
    parser.add_argument("--speed_level", type=int, default=50, help="机械臂速度等级 (1~100)")

    # Gemini 305 默认话题与标定文件路径
    parser.add_argument("--color_img_topic", type=str, default="/gemini305/color/image_raw", help="RGB 图像话题")
    parser.add_argument("--depth_img_topic", type=str, default="/gemini305/depth/image_raw", help="Depth 图像话题")
    parser.add_argument(
        "--cam_params_path",
        type=str,
        default=os.path.join(root_dir, "demo/data/calib/g305/cam_params.json"),
        help="RGB-D 相机内参 JSON 路径",
    )
    parser.add_argument(
        "--calib_handeye_path",
        type=str,
        default=os.path.join(root_dir, "demo/data/calib/g305/calib_handeye.json"),
        help="手眼标定 JSON 路径",
    )
    parser.add_argument(
        "--calib_gripper_path",
        type=str,
        default=os.path.join(root_dir, "demo/data/calib/g305/gripper_body.json"),
        help="夹爪几何标定 JSON 路径",
    )

    # 分割服务端连接参数
    parser.add_argument("--server_host", type=str, default="127.0.0.1", help="分割服务端地址")
    parser.add_argument("--server_port", type=int, default=8765, help="分割服务端端口")
    parser.add_argument("--timeout", type=float, default=60.0, help="分割请求超时秒数")

    # 构型无关的多视角笛卡尔位姿列表配置
    parser.add_argument(
        "--detect_pose_list",
        type=str,
        default="",
        help="多视角笛卡尔末端位姿 JSON 列表, 每项支持 [x,y,z]、[x,y,z,rz] 或 [tx,ty,tz,qx,qy,qz,qw]; 留空使用默认3视角",
    )
    parser.add_argument("--open_gripper_dist", type=float, default=0.075, help="巡检时夹爪张开距离 (m)")
    parser.add_argument("--settle_sec", type=float, default=0.6, help="机械臂到位后等待相机画面稳定的秒数")
    parser.add_argument("--merge_dist_m", type=float, default=0.05, help="多视角重复物体合并距离阈值 (m)")

    # 安全工作空间边界
    parser.add_argument("--min_z_end", type=float, default=0.22, help="末端防撞最低 Z 高度下限 (m)")
    parser.add_argument("--max_z_end", type=float, default=0.46, help="末端最高 Z 高度上限 (m)")
    parser.add_argument("--min_xy_radius", type=float, default=0.10, help="基座平面最小水平半径 (m)")
    parser.add_argument("--max_xy_radius", type=float, default=0.45, help="基座平面最大水平半径 (m)")

    # 离线输入参数 (供 single 模式免真机回放调试)
    parser.add_argument("--rgb_path", type=str, default="", help="离线模式: 输入彩色图路径")
    parser.add_argument("--depth_path", type=str, default="", help="离线模式: 输入深度图路径")
    parser.add_argument("--meta_path", type=str, default="", help="离线模式: capture_meta.json 路径 (含 T_base_end)")

    # 输出配置
    parser.add_argument(
        "--runtime_dir",
        type=str,
        default=os.path.join(root_dir, "agent_control/runtime"),
        help="运行输出目录 (保存可视化图与 scene_objects.json)",
    )
    parser.add_argument("--scene_json_path", type=str, default="", help="自定义物体清单 JSON 保存路径")
    parser.add_argument(
        "--show",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="人工调试时弹出 OpenCV 窗口显示图像 (0/1)",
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


def run() -> None:
    """
    执行单帧采集 (capture)、单视角识别定位 (single) 或多视角巡检融合 (scan) 主流程
    """

    args = parse_args()
    setup_logging(args.debug)

    os.makedirs(args.runtime_dir, exist_ok=True)
    scene_json_path = args.scene_json_path.strip() or os.path.join(args.runtime_dir, "scene_objects.json")

    calib = CalibBundle(
        cam_params_path=args.cam_params_path,
        calib_handeye_path=args.calib_handeye_path,
        calib_gripper_path=args.calib_gripper_path,
    )

    # 1. capture 子操作: 仅采集当前帧 RGB-D 与机械臂位姿
    if args.mode == "capture":
        arm = connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)
        state = read_arm_state(arm)
        T_base_end = arm.get_pose()

        with RgbdSession(args.color_img_topic, args.depth_img_topic) as cam:
            bgr_img, depth_img = cam.capture(calib=calib)
        # end with

        rgb_out = os.path.join(args.runtime_dir, "capture_color.png")
        depth_out = os.path.join(args.runtime_dir, "capture_depth.png")
        meta_out = os.path.join(args.runtime_dir, "capture_meta.json")

        cv2.imwrite(rgb_out, bgr_img)
        cv2.imwrite(depth_out, depth_img)

        meta = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "undistorted": True,
            "arm_state": state,
            "T_base_end": T_base_end.tolist(),
            "T_base_cam": (T_base_end @ calib.T_end_cam).tolist(),
            "rgb_path": rgb_out,
            "depth_path": depth_out,
        }
        with open(meta_out, "w") as f:
            json.dump(to_jsonable(meta), f, indent=2, ensure_ascii=False)
        # end with

        emit_result(
            {
                "ok": True,
                "operation": "segment:capture",
                "rgb_path": rgb_out,
                "depth_path": depth_out,
                "meta_path": meta_out,
                "arm_state": state,
            },
            exit_code=0,
        )
    # end if

    # 2. single 子操作: 当前单视角 (或离线保存帧) 识别与定位
    if args.mode == "single":
        offline = bool(args.rgb_path.strip() and args.depth_path.strip())
        arm_state = None

        if offline:
            bgr_img = cv2.imread(args.rgb_path, cv2.IMREAD_COLOR)
            depth_img = cv2.imread(args.depth_path, cv2.IMREAD_UNCHANGED)
            if bgr_img is None or depth_img is None:
                raise FileNotFoundError(f"Failed to read offline rgb/depth: {args.rgb_path}, {args.depth_path}")
            # end if

            already_undistorted = False
            if args.meta_path.strip() and os.path.exists(args.meta_path):
                with open(args.meta_path, "r") as f:
                    meta = json.load(f)
                # end with
                T_base_end = np.asarray(meta["T_base_end"], dtype=np.float64)
                already_undistorted = bool(meta.get("undistorted", False))
            else:
                T_base_end, _ = pose4d_to_matrix(0.24, 0.0, 0.35, rz=0.0)
            # end if

            if not already_undistorted:
                bgr_img = calib.undistort_bgr(bgr_img)
            # end if
        else:
            arm = connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)
            arm_state = read_arm_state(arm)
            T_base_end = arm.get_pose()

            with RgbdSession(args.color_img_topic, args.depth_img_topic) as cam:
                bgr_img, depth_img = cam.capture(calib=calib)
            # end with
        # end if

        with LmSegmentorClient(host=args.server_host, port=args.server_port, timeout=args.timeout, debug=args.debug) as client:
            objects, vis_img = detect_and_localize_frame(
                bgr_img=bgr_img,
                depth_img=depth_img,
                T_base_end=T_base_end,
                calib=calib,
                client=client,
                view_idx=0,
            )
        # end with

        vis_path = os.path.join(args.runtime_dir, "single_view_vis.png")
        cv2.imwrite(vis_path, vis_img)
        save_scene_json(objects, scene_json_path)

        if args.show:
            cv2.imshow("single_view_vis", vis_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        # end if

        emit_result(
            {
                "ok": True,
                "operation": "segment:single",
                "offline": offline,
                "count": len(objects),
                "objects": summarize_objects(objects),
                "scene_json_path": scene_json_path,
                "vis_image_path": vis_path,
                "arm_state": arm_state,
            },
            exit_code=0,
        )
    # end if

    # 3. scan 子操作: 按 DETECT_POSE_LIST 笛卡尔位姿列表巡检识别并融合
    pose_list = json.loads(args.detect_pose_list) if args.detect_pose_list.strip() else DEFAULT_DETECT_POSE_LIST
    if not isinstance(pose_list, list) or len(pose_list) == 0:
        raise ValueError("DETECT_POSE_LIST (--detect_pose_list) must be a non-empty JSON list of poses.")
    # end if

    # 预先解析并校验所有观测位姿安全性, 避免运动中途才发现配置越界
    T_view_list: List[np.ndarray] = []
    for view_idx, pose_spec in enumerate(pose_list):
        T_view = parse_pose_to_matrix(pose_spec)
        vx, vy, vz = [float(v) for v in T_view[:3, 3]]
        validate_target_xyz(
            vx,
            vy,
            vz,
            min_z_end=args.min_z_end,
            max_z_end=args.max_z_end,
            min_xy_radius=args.min_xy_radius,
            max_xy_radius=args.max_xy_radius,
            label=f"detect_pose_{view_idx}",
        )
        T_view_list.append(T_view)
    # end for

    arm = connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)
    arm.set_gripper_dist(float(args.open_gripper_dist))
    time.sleep(0.4)

    total_objects: List[Dict[str, Any]] = []
    vis_paths: List[str] = []

    with RgbdSession(args.color_img_topic, args.depth_img_topic) as cam, LmSegmentorClient(
        host=args.server_host, port=args.server_port, timeout=args.timeout, debug=args.debug
    ) as client:
        for view_idx, (pose_spec, T_view) in enumerate(zip(pose_list, T_view_list)):
            logger.info(f"{PRINT_BLUE}Moving to detect pose [{view_idx}]: {pose_spec} ...{PRINT_RESET}")
            if not arm.set_pose(T_view):
                raise RuntimeError(f"Failed to move arm to detect pose [{view_idx}]: {pose_spec}")
            # end if

            time.sleep(max(0.1, float(args.settle_sec)))
            T_base_end = arm.get_pose()
            bgr_img, depth_img = cam.capture(calib=calib)

            view_objs, vis_img = detect_and_localize_frame(
                bgr_img=bgr_img,
                depth_img=depth_img,
                T_base_end=T_base_end,
                calib=calib,
                client=client,
                view_idx=view_idx,
            )

            merge_multi_view_objects(
                total_list=total_objects,
                new_list=view_objs,
                img_size_wh=(bgr_img.shape[1], bgr_img.shape[0]),
                merge_dist_m=args.merge_dist_m,
            )

            vis_path = os.path.join(args.runtime_dir, f"scan_view_{view_idx}.png")
            cv2.imwrite(vis_path, vis_img)
            vis_paths.append(vis_path)

            logger.info(f"View [{view_idx}] found {len(view_objs)} objects, merged total = {len(total_objects)}.")
        # end for
    # end with

    save_scene_json(total_objects, scene_json_path)

    for obj in total_objects:
        logger.info(
            f"{PRINT_GREEN}[#{obj['object_id']}] {obj['label']}: "
            f"xyz={obj['xyz_base']} m, rz={obj['rz_deg']:.1f} deg, dist={obj['distance_xy_from_base']:.3f} m{PRINT_RESET}"
        )
    # end for

    emit_result(
        {
            "ok": True,
            "operation": "segment:scan",
            "control_mode": "PF",
            "views_scanned": len(T_view_list),
            "count": len(total_objects),
            "objects": summarize_objects(total_objects),
            "scene_json_path": scene_json_path,
            "vis_image_paths": vis_paths,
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
        emit_result({"ok": False, "operation": "segment", "error": str(exc)}, exit_code=1)
    # end try
# end if
