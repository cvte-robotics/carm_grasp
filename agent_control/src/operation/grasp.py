# -*- coding: utf-8 -*-
"""
两阶段闭环抓取模块 (粗定位选目标 -> 手眼无遮挡偏移观测 -> SAM2 提示框二次精定位 -> 平移下探抓取)

主要内容:
- 全程在 PF (力位混合) 模式下运行, 防止意外接触碰坏末端与夹爪
- 支持子操作模式 (--mode):
  - select     : 从 scene_objects.json 中按物体名筛选目标 (多个同名物体时: 指定 --approx_xy 选最近者,
                 未指定选距基座最远者), 并将选中目标写入 runtime/active_target.json
  - observe    : 读取目标粗定位, 计算“物体上方 15cm + 远离夹爪遮挡的 XY 偏移”观测位姿并控制末端前往
  - relocalize : 在观测位采集 RGB-D, 由粗定位与预估尺寸重投影生成 2D 提示框, 调用服务端 SAM2 (segment_bbox) 获取新轮廓,
                 结合深度图重新解算位置 (x', y', z') (严格保持 rz 不变), 保存可视化对比图 relocalize_vis.png
  - execute    : 读取定位结果, 执行: 张开夹爪 -> 平移到物体正上方 -> 竖直直线下探 -> 收拢夹爪 -> 竖直直线抬升
  - full       : (默认) 一键串联 select -> observe -> relocalize -> execute 完成完整闭环抓取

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
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(os.path.join(code_dir, "../../../"))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from agent_control.src.operation.common import (
    CalibBundle,
    RgbdSession,
    build_relocalize_prompts,
    compute_observe_pose,
    connect_arm,
    emit_result,
    localize_polygon_3d,
    parse_float_list,
    pose4d_to_matrix,
    project_object_prompt_box,
    read_arm_state,
    setup_logging,
    str_to_bool,
    to_jsonable,
    validate_target_xyz,
    wrap_angle_pi,
)
from agent_control.src.segment.lm_segmentor_client import LmSegmentorClient
from agent_control.src.segment.sam_with_bbox import draw_label
from core.utils import PRINT_BLUE, PRINT_GREEN, PRINT_RED, PRINT_RESET, PRINT_YELLOW, inv_tf

logger = logging.getLogger(__name__)


######################################################### 子操作核心函数 #########################################################


def load_scene_objects(scene_json_path: str) -> List[Dict[str, Any]]:
    """
    读取桌面检测结果 JSON 文件中的物体列表, 并校验结果是否仍处于有效状态 (执行过物理抓取后旧结果失效)
    Args:
        scene_json_path (str): scene_objects.json 文件路径
    Returns:
        (List[Dict[str, Any]]): 非空物体信息字典列表
    """

    if not os.path.exists(scene_json_path):
        raise FileNotFoundError(
            f"Scene detection file not found: {scene_json_path}. Run scan_scene.sh / segment.py first."
        )
    # end if

    with open(scene_json_path, "r") as f:
        data = json.load(f)
    # end with

    if isinstance(data, dict):
        if data.get("valid", True) is False:
            reason = data.get("invalidated_reason", "previous_grasp_executed")
            inv_time = data.get("invalidated_at", "unknown_time")
            raise RuntimeError(
                f"Previous scene detection results in {scene_json_path} are INVALIDATED "
                f"(reason: {reason}, at: {inv_time}) because grasping may cause collisions or shift objects. "
                f"Please re-run scan_scene.sh or detect_single.sh to recompute object positions first."
            )
        # end if
        objs = data.get("objects", [])
    elif isinstance(data, list):
        objs = data
    else:
        raise ValueError(f"Invalid JSON format in {scene_json_path}")
    # end if

    return [o for o in objs if o is not None]
# end def load_scene_objects


def invalidate_detection_results(scene_json_path: str,
                                 active_target_path: str,
                                 reason: str = "physical_grasp_executed") -> None:
    """
    一旦执行物理抓取动作 (无论成功或中途异常), 立即将过往的桌面检测定位结果与激活目标缓存标记为失效 (valid=False),
    防止抓取过程中发生碰撞移位后仍复用陈旧的定位数据
    Args:
        scene_json_path (str): 桌面物体清单 JSON 路径
        active_target_path (str): 当前激活目标缓存 JSON 路径
        reason (str): 失效原因标识
    """

    now_str = time.strftime("%Y-%m-%d %H:%M:%S")

    if os.path.exists(scene_json_path):
        try:
            with open(scene_json_path, "r") as f:
                scene_data = json.load(f)
            # end with

            if isinstance(scene_data, list):
                scene_data = {"objects": scene_data, "count": len(scene_data)}
            # end if

            if isinstance(scene_data, dict):
                scene_data["valid"] = False
                scene_data["invalidated_at"] = now_str
                scene_data["invalidated_reason"] = reason
                with open(scene_json_path, "w") as f:
                    json.dump(to_jsonable(scene_data), f, indent=2, ensure_ascii=False)
                # end with
            # end if
        except Exception as exc:
            logger.warning(f"Failed to mark {scene_json_path} invalid, removing it: {exc}")
            try:
                os.remove(scene_json_path)
            except OSError:
                pass
            # end try
        # end try
    # end if

    if os.path.exists(active_target_path):
        try:
            with open(active_target_path, "r") as f:
                target_data = json.load(f)
            # end with

            if isinstance(target_data, dict):
                target_data["valid"] = False
                target_data["invalidated_at"] = now_str
                target_data["invalidated_reason"] = reason
                with open(active_target_path, "w") as f:
                    json.dump(to_jsonable(target_data), f, indent=2, ensure_ascii=False)
                # end with
            # end if
        except Exception:
            try:
                os.remove(active_target_path)
            except OSError:
                pass
            # end try
        # end try
    # end if

    logger.info(f"{PRINT_YELLOW}Marked previous detection results as INVALIDATED ({reason}).{PRINT_RESET}")
# end def invalidate_detection_results


def select_target_object(objects: List[Dict[str, Any]],
                         label: str,
                         approx_xy: Optional[List[float]] = None) -> Tuple[Dict[str, Any], str]:
    """
    按名称从桌面物体清单中筛选目标物体:
        - 优先精确匹配标签名 (忽略大小写与首尾空格), 若无精确匹配则回退到包含匹配
        - 若匹配到多个同名物体:
          1) 指定了 approx_xy: 选择基座 X-Y 平面距离 approx_xy 最近的物体
          2) 未指定 approx_xy: 选择距离机械臂基座原点最远 (sqrt(x^2 + y^2) 最大) 的物体
    Args:
        objects (List[Dict[str, Any]]): 桌面物体列表
        label (str): 目标物体标签名称
        approx_xy (Optional[List[float]]): 可选的大致平面位置 [x, y], 单位: m
    Returns:
        (Tuple[Dict[str, Any], str]): (标准化后的选中目标字典, 筛选原因说明字符串)
    """

    query = label.strip().lower()
    if not query:
        raise ValueError("Target --label (--grasp_label) must not be empty.")
    # end if

    exact = [o for o in objects if str(o.get("label", "")).strip().lower() == query]
    candidates = exact if exact else [o for o in objects if query in str(o.get("label", "")).strip().lower()]

    if not candidates:
        available = sorted({str(o.get("label", "unknown")) for o in objects})
        raise ValueError(f"No object matching label='{label}' in scene. Available labels: {available}")
    # end if

    def get_xyz(item: Dict[str, Any]) -> np.ndarray:
        pts = item.get("xyz_base") or item.get("grasp_pt_3d_base")
        return np.asarray(pts, dtype=np.float64).reshape(3)
    # end def get_xyz

    if len(candidates) == 1:
        reason = "unique_match"
        chosen = candidates[0]
    elif approx_xy is not None:
        ref = np.array([float(approx_xy[0]), float(approx_xy[1])], dtype=np.float64)
        chosen = min(candidates, key=lambda o: float(np.linalg.norm(get_xyz(o)[:2] - ref)))
        reason = f"nearest_to_approx_xy({ref[0]:.3f},{ref[1]:.3f})_among_{len(candidates)}"
    else:
        chosen = max(candidates, key=lambda o: float(np.hypot(get_xyz(o)[0], get_xyz(o)[1])))
        reason = f"farthest_from_base_among_{len(candidates)}"
    # end if

    xyz = get_xyz(chosen).tolist()
    rz = float(chosen.get("rz", chosen.get("angle", 0.0)))

    normalized = {
        **chosen,
        "label": chosen.get("label", label),
        "coarse_xyz": [round(float(v), 5) for v in xyz],
        "xyz_base": [round(float(v), 5) for v in xyz],
        "rz": round(rz, 5),
        "rz_deg": round(float(np.degrees(rz)), 2),
        "selection_reason": reason,
    }

    return normalized, reason
# end def select_target_object


def plan_reachable_observe_pose(target_info: Dict[str, Any],
                                calib: CalibBundle,
                                obs_z_offset: float,
                                min_z_end: float,
                                max_z_end: float,
                                min_xy_radius: float,
                                max_xy_radius: float,
                                open_gripper_dist: float,
                                arm: Optional[Any] = None) -> Dict[str, Any]:
    """
    规划可达的无夹爪遮挡二次观测位姿:
    若首选 rz 下的横向偏移位姿超出工作空间或逆运动学无解, 自动利用平行二指夹爪的 180° 对称性尝试 rz + pi
    Args:
        target_info (Dict[str, Any]): 目标物体粗定位信息字典
        calib (CalibBundle): 标定参数对象
        obs_z_offset (float): 爪尖距物体顶面的观测抬升高度, 单位: m
        min_z_end (float): 末端防撞最低高度, 单位: m
        max_z_end (float): 末端最高高度上限, 单位: m
        min_xy_radius (float): 最小水平半径, 单位: m
        max_xy_radius (float): 最大水平半径, 单位: m
        open_gripper_dist (float): 观测状态下夹爪张开宽度, 单位: m
        arm (Optional[ArmWrapper]): 已连接的机械臂对象; 非空时同步检验逆运动学可行性
    Returns:
        (Dict[str, Any]): 可达的观测位姿规划字典
    """

    coarse_xyz = target_info.get("coarse_xyz") or target_info["xyz_base"]
    base_rz = float(target_info["rz"])

    last_err = ""
    for try_idx, cand_rz in enumerate([base_rz, wrap_angle_pi(base_rz + np.pi)]):
        try:
            obs = compute_observe_pose(
                obj_xyz=coarse_xyz,
                rz=cand_rz,
                calib=calib,
                obs_z_offset=obs_z_offset,
                min_z_end=min_z_end,
                open_gripper_dist=open_gripper_dist,
            )

            ox, oy, oz = obs["obs_xyz"]
            validate_target_xyz(
                ox,
                oy,
                oz,
                min_z_end=min_z_end,
                max_z_end=max_z_end,
                min_xy_radius=min_xy_radius,
                max_xy_radius=max_xy_radius,
                label="observe_pose",
            )

            if arm is not None:
                ik = arm.inverse_kinematics([obs["T_base_end_obs"]])[0]
                if len(ik) == 0:
                    raise RuntimeError("Inverse kinematics returned no solution for observe pose.")
                # end if
            # end if

            if try_idx == 1:
                logger.info(
                    f"{PRINT_YELLOW}Switched symmetric gripper rz by 180 deg ({np.degrees(base_rz):.1f} -> "
                    f"{np.degrees(cand_rz):.1f} deg) to keep observe pose within workspace.{PRINT_RESET}"
                )
            # end if

            return obs
        except Exception as exc:
            last_err = str(exc)
            continue
        # end try
    # end for

    raise RuntimeError(f"Failed to find reachable secondary observation pose: {last_err}")
# end def plan_reachable_observe_pose


def score_relocalize_mask(cand_obj: Dict[str, Any],
                          loc: Dict[str, Any],
                          target_info: Dict[str, Any],
                          prompt_plan: Dict[str, Any],
                          img_shape: Tuple[int, int],
                          enforce_prior: bool = True) -> Optional[float]:
    """
    结合首次定位物理尺寸先验与观测位 3D 凸起前景重叠率, 对候选分割掩码打分并剔除桌面背景误分割
    Args:
        cand_obj (Dict[str, Any]): SAM2 返回的单个候选掩码字典
        loc (Dict[str, Any]): 该掩码对应的 3D 定位结果
        target_info (Dict[str, Any]): 首次定位目标信息
        prompt_plan (Dict[str, Any]): build_relocalize_prompts 返回的提示规划字典
        img_shape (Tuple[int, int]): 图像高宽 (img_h, img_w)
        enforce_prior (bool): 是否强制执行物理尺寸与前景重叠率阈值过滤
    Returns:
        (Optional[float]): 综合质量得分; 若判定为桌面背景或尺寸严重失真则返回 None
    """

    has_manual_override = target_info.get("selection_reason") == "manual_cli_override"
    prior_size = target_info.get("size_xy")
    cand_size = loc.get("size_xy", [0.05, 0.05])
    L2, W2 = max(float(cand_size[0]), 1e-3), max(float(cand_size[1]), 1e-3)

    size_sim = 1.0
    if prior_size and len(prior_size) == 2 and not has_manual_override:
        L1, W1 = max(float(prior_size[0]), 1e-3), max(float(prior_size[1]), 1e-3)
        r_L = max(L2 / L1, L1 / L2)
        r_W = max(W2 / W1, W1 / W2)
        r_A = (L2 * W2) / (L1 * W1)

        if enforce_prior and (r_A > 2.5 or r_A < 0.20 or r_W > 2.15 or r_L > 2.15):
            return None
        # end if

        size_sim = float(np.exp(-0.8 * (abs(np.log(L2 / L1)) + abs(np.log(W2 / W1)))))
    # end if

    fg_score = 1.0
    if prompt_plan.get("has_depth_foreground"):
        poly = cand_obj.get("polygon", [])
        if len(poly) >= 3:
            cand_mask = np.zeros(img_shape, dtype=np.uint8)
            cv2.fillPoly(cand_mask, [np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)], 1)
            mask_area = int(np.count_nonzero(cand_mask))
            if mask_area > 0:
                fg_overlap = int(np.count_nonzero((cand_mask > 0) & (prompt_plan["fg_mask_full"] > 0)))
                fg_score = float(fg_overlap) / float(mask_area)
                if enforce_prior and fg_score < 0.35:
                    return None
                # end if
            # end if
        # end if
    # end if

    sam_score = float(cand_obj.get("score", 0.5))
    return 0.25 * sam_score + 0.40 * size_sim + 0.35 * fg_score
# end def score_relocalize_mask


def relocalize_target_with_sam(bgr_img: np.ndarray,
                               depth_img: np.ndarray,
                               T_base_end_obs: np.ndarray,
                               target_info: Dict[str, Any],
                               calib: CalibBundle,
                               client: LmSegmentorClient,
                               prompt_padding_m: float = 0.018,
                               open_gripper_dist: float = 0.07,
                               max_shift_m: float = 0.10) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    在二次观测位执行“深度凸起引导紧致框 + 正负样本点联合提示 + 物理先验校验 + Qwen 兜底”的二次精定位:
        1) 调用 build_relocalize_prompts 结合实时深度图提取目标 3D 凸起连通域、脊线前景点与平坦桌面负样本点
        2) 调用分割服务端 segment_bbox 批量评估多组联合提示
        3) 结合首次定位的物理尺寸先验与 3D 凸起重叠率择优筛选, 彻底杜绝将木纹桌面背景误判为目标物体
        4) 若极端情况下纯 SAM2 提示掩码均未通过先验校验, 自动回退调用一次服务端 Qwen 定向检测目标类别 + SAM2 分割
        5) 基于最优新轮廓与深度图重算基座系位置 (x', y', z'), 严格保持首次定位的 rz 不更新
    Args:
        bgr_img (np.ndarray): 观测位去畸变后的 BGR 图像, CV_8UC3
        depth_img (np.ndarray): 观测位深度图, CV_16UC1/CV_32FC1
        T_base_end_obs (np.ndarray): 观测位实际末端位姿矩阵, 4*4
        target_info (Dict[str, Any]): 目标物体粗定位信息字典
        calib (CalibBundle): 标定参数对象
        client (LmSegmentorClient): 分割服务客户端
        prompt_padding_m (float): 几何投影四边外扩余量, 单位: m, 默认 0.018 m
        open_gripper_dist (float): 当前夹爪开口宽度, 单位: m
        max_shift_m (float): 允许的最大平面修正偏移阈值, 单位: m
    Returns:
        (Tuple[Dict[str, Any], np.ndarray]): (二次精定位结果字典, 带提示框/提示点与新旧中心对比的可视化图)
    """

    img_h, img_w = bgr_img.shape[:2]
    coarse_xyz = np.asarray(target_info.get("coarse_xyz") or target_info["xyz_base"], dtype=np.float64)
    fixed_rz = float(target_info["rz"])
    label = str(target_info.get("label", "target"))

    prompt_plan = build_relocalize_prompts(
        depth_img=depth_img,
        T_base_end_obs=T_base_end_obs,
        target_info=target_info,
        calib=calib,
        padding_m=prompt_padding_m,
        open_gripper_dist=open_gripper_dist,
    )
    active_box = prompt_plan["active_box"]
    geom_box = prompt_plan["geom_box"]

    seg_res = client.segment_with_boxes(bgr_img, prompt_plan["prompts"])
    objs = seg_res.get("objects", [])

    T_base_cam = T_base_end_obs @ calib.T_end_cam
    best_obj: Optional[Dict[str, Any]] = None
    best_loc: Optional[Dict[str, Any]] = None
    best_quality = -1.0
    used_qwen_fallback = False

    for cand in objs:
        loc = localize_polygon_3d(
            polygon=cand.get("polygon", []),
            depth_img=depth_img,
            T_base_cam=T_base_cam,
            calib=calib,
            fixed_rz=fixed_rz,
        )
        if loc is None:
            continue
        # end if

        cand_shift = float(np.linalg.norm(np.asarray(loc["xyz_base"][:2], dtype=np.float64) - coarse_xyz[:2]))
        if cand_shift > float(max_shift_m):
            continue
        # end if

        q_score = score_relocalize_mask(
            cand_obj=cand,
            loc=loc,
            target_info=target_info,
            prompt_plan=prompt_plan,
            img_shape=(img_h, img_w),
            enforce_prior=True,
        )
        if q_score is not None and q_score > best_quality:
            best_quality = q_score
            best_obj = cand
            best_loc = loc
        # end if
    # end for

    # 若纯 SAM2 提示掩码全部未通过物理尺寸/桌面过滤, 自动调用服务端 Qwen 定向检测目标类别兜底
    if best_loc is None or best_obj is None:
        logger.warning(
            f"{PRINT_YELLOW}Pure SAM2 prompt candidates failed physical prior check for '{label}'; "
            f"invoking targeted Qwen+SAM2 fallback ...{PRINT_RESET}"
        )
        fallback_prompt = (
            f"please provide the label and location of the {label} in the image, "
            f"using bounding boxes in the format (x1, y1, x2, y2)"
        )
        try:
            fb_res = client.segment(bgr_img, text_prompt=fallback_prompt)
            fb_objs = fb_res.get("objects", [])
        except Exception as exc:
            logger.warning(f"Qwen+SAM2 fallback call failed: {exc}")
            fb_objs = []
        # end try

        for cand in fb_objs:
            loc = localize_polygon_3d(
                polygon=cand.get("polygon", []),
                depth_img=depth_img,
                T_base_cam=T_base_cam,
                calib=calib,
                fixed_rz=fixed_rz,
            )
            if loc is None:
                continue
            # end if

            cand_shift = float(np.linalg.norm(np.asarray(loc["xyz_base"][:2], dtype=np.float64) - coarse_xyz[:2]))
            if cand_shift > float(max_shift_m):
                continue
            # end if

            q_score = score_relocalize_mask(
                cand_obj=cand,
                loc=loc,
                target_info=target_info,
                prompt_plan=prompt_plan,
                img_shape=(img_h, img_w),
                enforce_prior=False,
            )
            rank_val = (q_score if q_score is not None else 0.0) - 2.0 * cand_shift
            if rank_val > best_quality:
                best_quality = rank_val
                best_obj = cand
                best_loc = loc
                used_qwen_fallback = True
                if len(cand.get("box", [])) == 4:
                    active_box = [int(v) for v in cand["box"]]
                # end if
            # end if
        # end for
    # end if

    if best_loc is None or best_obj is None:
        raise RuntimeError(
            f"Secondary localization failed to find a physically consistent mask for '{label}' "
            f"(active_box={active_box}, geom_box={geom_box})."
        )
    # end if

    refined_xyz = np.asarray(best_loc["xyz_base"], dtype=np.float64)
    delta_xyz = refined_xyz - coarse_xyz
    shift_xy = float(np.linalg.norm(delta_xyz[:2]))

    if shift_xy > float(max_shift_m):
        raise RuntimeError(
            f"Secondary localization XY shift={shift_xy:.4f}m exceeds safety threshold max_shift_m={max_shift_m:.4f}m "
            f"(coarse={coarse_xyz.tolist()}, refined={refined_xyz.tolist()})."
        )
    # end if

    # 绘制诊断对比图: 灰蓝色几何先验框 + 橙色生效提示框 + 绿点(正样本)/洋红叉(桌面负样本) + 黄十字(粗中心) + 绿掩码 + 红抓取点
    vis = bgr_img.copy()

    poly = best_obj.get("polygon", [])
    if len(poly) >= 3:
        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
        overlay = vis.copy()
        cv2.fillPoly(overlay, [pts], (40, 200, 40))
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0.0)
        cv2.drawContours(vis, [pts], -1, (0, 255, 0), 2)
    # end if

    if geom_box != active_box:
        gx1, gy1, gx2, gy2 = geom_box
        cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (180, 160, 120), 1)
    # end if

    x1, y1, x2, y2 = active_box
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 140, 0), 2)

    for px, py in prompt_plan["pos_points"]:
        cv2.circle(vis, (int(px), int(py)), 4, (0, 230, 0), -1)
        cv2.circle(vis, (int(px), int(py)), 5, (255, 255, 255), 1)
    # end for

    for nx_p, ny_p in prompt_plan["neg_points"]:
        cv2.drawMarker(vis, (int(nx_p), int(ny_p)), (220, 60, 220), cv2.MARKER_TILTED_CROSS, 9, 2)
    # end for

    T_cam_base = inv_tf(T_base_cam)
    coarse_cam = (T_cam_base @ np.append(coarse_xyz, 1.0))[:3]
    if coarse_cam[2] > 0.02:
        c_uv = calib.project_cam_points(coarse_cam)[0].astype(int)
        cv2.drawMarker(vis, (int(c_uv[0]), int(c_uv[1])), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    # end if

    gp = best_loc["grasp_pixel"]
    cv2.circle(vis, (int(gp[0]), int(gp[1])), 5, (0, 0, 255), -1)
    cv2.circle(vis, (int(gp[0]), int(gp[1])), 8, (255, 255, 255), 1)
    draw_label(
        vis,
        f"{label} dXY=({delta_xyz[0]*1000:+.1f},{delta_xyz[1]*1000:+.1f})mm",
        (x1, max(20, y1)),
        (200, 100, 0),
    )

    if best_loc.get("has_table_ref"):
        refined_height_m = float(best_loc["height_m"])
        has_table_ref = True
    elif target_info.get("has_table_ref"):
        refined_height_m = float(target_info.get("height_m", best_loc["height_m"]))
        has_table_ref = True
    else:
        refined_height_m = max(float(best_loc.get("height_m", 0.02)), float(target_info.get("height_m", 0.02)))
        has_table_ref = False
    # end if

    reloc_info = {
        "prompt_box": active_box,
        "geom_box": geom_box,
        "has_depth_foreground": bool(prompt_plan["has_depth_foreground"]),
        "pos_points": prompt_plan["pos_points"],
        "neg_points": prompt_plan["neg_points"],
        "used_qwen_fallback": bool(used_qwen_fallback),
        "sam_score": round(float(best_obj.get("score", 0.0)), 4),
        "quality_score": round(float(best_quality), 4),
        "coarse_xyz": np.round(coarse_xyz, 5).tolist(),
        "refined_xyz": best_loc["xyz_base"],
        "delta_xyz_mm": np.round(delta_xyz * 1000.0, 2).tolist(),
        "shift_xy_mm": round(shift_xy * 1000.0, 2),
        "rz_kept": round(fixed_rz, 5),
        "rz_kept_deg": round(float(np.degrees(fixed_rz)), 2),
        "grasp_pixel": gp,
        "depth_m": best_loc["depth_m"],
        "size_xy": best_loc["size_xy"],
        "grasp_width_m": best_loc["grasp_width_m"],
        "height_m": round(refined_height_m, 4),
        "has_table_ref": bool(has_table_ref),
    }

    return reloc_info, vis
# end def relocalize_target_with_sam


def compute_close_gripper_dist(grasp_width_m: float,
                               tighten_m: float = 0.005,
                               max_gripper_stroke_m: float = 0.080) -> Dict[str, float]:
    """
    根据抓取点处的物体轮廓实测宽度计算夹爪闭合距离:
        close_gripper_dist = max(0.0, grasp_width_m - tighten_m)
    即在抓取点物体宽度基础上向内收紧 tighten_m (默认 0.005m = 0.5cm), 配合 PF/力控夹稳物体
    Args:
        grasp_width_m (float): 抓取点处沿夹爪闭合方向的物体轮廓宽度, 单位: m
        tighten_m (float): 闭合收紧余量, 默认为 0.005 m (0.5 cm)
        max_gripper_stroke_m (float): 夹爪硬件最大张开行程, 默认为 0.080 m (8.0 cm)
    Returns:
        (Dict[str, float]): 包含 grasp_width_m、tighten_m 与 close_gripper_dist 的字典
    """

    w_m = float(grasp_width_m)
    if w_m > float(max_gripper_stroke_m):
        raise ValueError(
            f"Object width at grasp point ({w_m:.4f}m) exceeds max gripper stroke ({max_gripper_stroke_m:.4f}m)."
        )
    # end if

    close_dist = float(np.clip(w_m - float(tighten_m), 0.0, float(max_gripper_stroke_m)))
    return {
        "grasp_width_m": round(w_m, 4),
        "tighten_m": round(float(tighten_m), 4),
        "close_gripper_dist": round(close_dist, 4),
    }
# end def compute_close_gripper_dist


def compute_grasp_flange_z(z_obj: float,
                           obj_height_m: float,
                           has_table_ref: bool,
                           calib: CalibBundle,
                           grasp_z_end_override: Optional[float],
                           sink_ratio: float = 0.5,
                           min_sink_m: float = 0.005,
                           max_sink_m: float = 0.035,
                           fixed_sink_m: Optional[float] = None,
                           min_z_end: float = 0.22) -> Dict[str, Any]:
    """
    计算下探抓取时末端法兰的目标高度 z_end_grasp (按点云测得的物体高度自适应下探):
        - 自适应下探量: adaptive_sink = clip(sink_ratio * obj_height_m, min_sink_m, max_sink_m)
          1) 薄片/矮块按高度比例浅下探 (若有局部桌面高度参考, 额外限制爪尖距局部桌面至少保留 2mm 间隙)
          2) 高瓶子/立柱最多下探 max_sink_m (默认 3.5cm 夹爪内腔深度上限), 防止夹爪根部顶撞物体顶面
        - 基于深度自动解算值: z_calc = z_obj + gripper_tip_z_in_end - adaptive_sink
        - 若 sh 脚本配置了固定的 grasp_z_end (>0), 优先使用该覆盖值 (方便初期悬空安全联调)
        - 最终高度始终受防撞下限 min_z_end 保护
    Args:
        z_obj (float): 物体顶面基座 Z 坐标, 单位: m
        obj_height_m (float): 点云测得的物体高度, 单位: m
        has_table_ref (bool): 是否测得局部支撑桌面高度参考
        calib (CalibBundle): 标定参数对象
        grasp_z_end_override (Optional[float]): 可选固定抓取法兰 Z 高度覆盖值, 单位: m
        sink_ratio (float): 自适应下探占物体高度的比例, 默认 0.5 (一半高度)
        min_sink_m (float): 自适应最小下探深度, 默认 0.005 m (5 mm)
        max_sink_m (float): 自适应最大下探深度上限 (夹爪内腔有效深度), 默认 0.035 m (3.5 cm)
        fixed_sink_m (Optional[float]): 可选手动指定的固定下探深度覆盖值, 单位: m
        min_z_end (float): 末端法兰防撞最低高度下限, 单位: m
    Returns:
        (Dict[str, Any]): 抓取高度与自适应下探规划详情字典
    """

    h_est = max(0.004, float(obj_height_m))

    if fixed_sink_m is not None and fixed_sink_m > 0:
        sink_m = float(fixed_sink_m)
    else:
        sink_m = float(np.clip(float(sink_ratio) * h_est, float(min_sink_m), float(max_sink_m)))
        if has_table_ref:
            # 确保爪尖相对局部测得的桌面至少保留 2mm 安全间隙
            sink_m = min(sink_m, max(0.003, h_est - 0.002))
        # end if
    # end if

    z_calc = float(z_obj) + calib.gripper_tip_z_in_end - sink_m

    if grasp_z_end_override is not None and grasp_z_end_override > 0:
        z_raw = float(grasp_z_end_override)
        source = "override_grasp_z_end"
    else:
        z_raw = z_calc
        source = "adaptive_depth_and_height"
    # end if

    clamped = z_raw < float(min_z_end)
    z_final = max(z_raw, float(min_z_end))

    return {
        "z_obj": round(float(z_obj), 5),
        "obj_height_m": round(h_est, 4),
        "has_table_ref": bool(has_table_ref),
        "adaptive_sink_m": round(sink_m, 4),
        "z_calc_from_depth": round(z_calc, 5),
        "z_end_grasp": round(z_final, 5),
        "clamped_by_min_z_end": bool(clamped),
        "min_z_end": round(float(min_z_end), 5),
        "source": source,
    }
# end def compute_grasp_flange_z


def execute_physical_grasp(arm: Any,
                           obj_xyz: List[float],
                           rz: float,
                           z_info: Dict[str, Any],
                           pre_grasp_z_offset: float,
                           lift_z_offset: float,
                           open_gripper_dist: float,
                           close_gripper_dist: float,
                           grip_force: float,
                           min_z_end: float,
                           max_z_end: float,
                           min_xy_radius: float,
                           max_xy_radius: float) -> Dict[str, Any]:
    """
    执行物理抓取五步动作序列:
        1) 确保夹爪张开到 open_gripper_dist
        2) 水平平移至物体正上方预抓取高度 (不低于当前高度, 避免斜向扫碰)
        3) 竖直直线下探至抓取高度 z_end_grasp
        4) 闭合夹爪抓取物体
        5) 竖直直线抬升 lift_z_offset
    Args:
        arm (ArmWrapper): 已连接的机械臂对象 (PF 模式)
        obj_xyz (List[float]): 最终目标物体基座坐标 [x, y, z], 单位: m
        rz (float): 抓取旋转角, 单位: rad
        z_info (Dict[str, Any]): compute_grasp_flange_z 返回的高度规划信息
        pre_grasp_z_offset (float): 预抓取高度偏移, 单位: m
        lift_z_offset (float): 抓取后抬升高度偏移, 单位: m
        open_gripper_dist (float): 接近时夹爪开口宽度, 单位: m
        close_gripper_dist (float): 闭合时夹爪目标宽度, 单位: m
        grip_force (float): 夹爪夹持力, 单位: N
        min_z_end (float): 末端最低防撞 Z 下限, 单位: m
        max_z_end (float): 末端最高 Z 上限, 单位: m
        min_xy_radius (float): 最小水平半径, 单位: m
        max_xy_radius (float): 最大水平半径, 单位: m
    Returns:
        (Dict[str, Any]): 抓取运动各阶段实际位姿摘要
    """

    tx, ty = float(obj_xyz[0]), float(obj_xyz[1])
    z_grasp = float(z_info["z_end_grasp"])
    curr_z = float(arm.get_pose()[2, 3])
    z_pre = min(max(z_grasp + float(pre_grasp_z_offset), curr_z), float(max_z_end) - 0.01)

    # 若物体较宽, 下探前自动将张开距离扩大至至少比闭合距离大 2cm (不超过硬件上限 0.08m), 防止爪尖下探时磕碰物体顶部
    actual_open_dist = min(0.080, max(float(open_gripper_dist), float(close_gripper_dist) + 0.020))

    validate_target_xyz(tx, ty, z_grasp, min_z_end, max_z_end, min_xy_radius, max_xy_radius, label="grasp_pose")
    validate_target_xyz(tx, ty, z_pre, min_z_end, max_z_end, min_xy_radius, max_xy_radius, label="pre_grasp_pose")

    T_pre, _ = pose4d_to_matrix(tx, ty, z_pre, rz=rz)
    T_grasp, _ = pose4d_to_matrix(tx, ty, z_grasp, rz=rz)

    logger.info(f"{PRINT_BLUE}[Grasp 1/5] Opening gripper to {actual_open_dist:.4f} m ...{PRINT_RESET}")
    if not arm.set_gripper_dist(actual_open_dist, grip_force=float(grip_force)):
        raise RuntimeError("Failed to open gripper before grasp.")
    # end if
    time.sleep(0.3)

    logger.info(
        f"{PRINT_BLUE}[Grasp 2/5] Translating above object: xyz=[{tx:.4f}, {ty:.4f}, {z_pre:.4f}], "
        f"rz={np.degrees(rz):.1f} deg ...{PRINT_RESET}"
    )
    if not arm.set_pose(T_pre, move_line=False):
        raise RuntimeError("Failed to move above object (pre-grasp pose).")
    # end if

    logger.info(f"{PRINT_BLUE}[Grasp 3/5] Descending vertically to z_end={z_grasp:.4f} m ...{PRINT_RESET}")
    if not arm.set_pose(T_grasp, move_line=True):
        raise RuntimeError(f"Failed to descend linearly to grasp height z={z_grasp:.4f} m.")
    # end if

    logger.info(f"{PRINT_BLUE}[Grasp 4/5] Closing gripper to {close_gripper_dist:.4f} m ...{PRINT_RESET}")
    if not arm.set_gripper_dist(float(close_gripper_dist), grip_force=float(grip_force)):
        raise RuntimeError("Failed to close gripper.")
    # end if
    time.sleep(0.6)

    z_lift = min(z_grasp + float(lift_z_offset), float(max_z_end) - 0.01)
    T_lift, _ = pose4d_to_matrix(tx, ty, z_lift, rz=rz)

    logger.info(f"{PRINT_BLUE}[Grasp 5/5] Lifting object vertically to z_end={z_lift:.4f} m ...{PRINT_RESET}")
    if not arm.set_pose(T_lift, move_line=True):
        raise RuntimeError("Failed to lift object after closing gripper.")
    # end if

    return {
        "pre_grasp_xyz": [round(tx, 5), round(ty, 5), round(z_pre, 5)],
        "grasp_xyz": [round(tx, 5), round(ty, 5), round(z_grasp, 5)],
        "lift_xyz": [round(tx, 5), round(ty, 5), round(z_lift, 5)],
        "rz": round(float(rz), 5),
        "open_gripper_dist_used": round(actual_open_dist, 5),
        "target_close_gripper_dist": round(float(close_gripper_dist), 5),
        "gripper_dist_after_close": round(float(arm.get_gripper_dist()), 5),
    }
# end def execute_physical_grasp


######################################################### CLI 与入口调度 #########################################################


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数
    Returns:
        (argparse.Namespace): 解析后的参数对象
    """

    parser = argparse.ArgumentParser(description="CARM 两阶段视觉闭环抓取 (PF 力位混合模式)")

    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["select", "observe", "relocalize", "execute", "full"],
        help="子操作模式: select / observe / relocalize / execute / full(默认全流程)",
    )
    parser.add_argument("--ip", type=str, default="10.42.0.101", help="机械臂 IP 地址")
    parser.add_argument("--arm_index", type=int, default=0, help="机械臂索引")
    parser.add_argument("--speed_level", type=int, default=50, help="机械臂速度等级 (1~100)")

    # 目标指定参数 (兼容 --label 与旧参数名 --grasp_label)
    parser.add_argument("--label", "--grasp_label", dest="label", type=str, default="", help="要抓取的物体名称")
    parser.add_argument(
        "--approx_xy",
        type=str,
        default="",
        help="可选大致平面位置 '[x, y]' (m); 同名物体有多个时, 未指定则自动抓距基座最远的物体",
    )
    parser.add_argument("--target_xyz", type=str, default="", help="可选手动覆盖目标物体基座坐标 '[x, y, z]' (m)")
    parser.add_argument("--target_rz", type=float, default=None, help="可选手动覆盖抓取角 rz (rad)")

    # 相机与标定参数 (默认 Gemini 305)
    parser.add_argument("--color_img_topic", type=str, default="/gemini305/color/image_raw", help="RGB 话题")
    parser.add_argument("--depth_img_topic", type=str, default="/gemini305/depth/image_raw", help="Depth 话题")
    parser.add_argument(
        "--cam_params_path",
        type=str,
        default=os.path.join(root_dir, "demo/data/calib/g305/cam_params.json"),
        help="相机内参 JSON",
    )
    parser.add_argument(
        "--calib_handeye_path",
        type=str,
        default=os.path.join(root_dir, "demo/data/calib/g305/calib_handeye.json"),
        help="手眼标定 JSON",
    )
    parser.add_argument(
        "--calib_gripper_path",
        type=str,
        default=os.path.join(root_dir, "demo/data/calib/g305/gripper_body.json"),
        help="夹爪标定 JSON",
    )

    # 分割服务端连接参数
    parser.add_argument("--server_host", type=str, default="127.0.0.1", help="SAM2 分割服务端地址")
    parser.add_argument("--server_port", type=int, default=8765, help="SAM2 分割服务端端口")
    parser.add_argument("--timeout", type=float, default=30.0, help="SAM2 请求超时秒数")

    # 二次定位与抓取动作参数
    parser.add_argument("--obs_z_offset", type=float, default=0.15, help="二次定位时爪尖距物体正上方的高度 (m, 默认0.15)")
    parser.add_argument("--prompt_padding_m", type=float, default=0.018, help="3D重投影生成2D提示框的四边外扩余量 (m, 默认0.018)")
    parser.add_argument("--max_relocalize_shift_m", type=float, default=0.10, help="二次定位允许的最大平面修正偏移 (m)")
    parser.add_argument("--settle_sec", type=float, default=0.5, help="观测位到位后等待相机稳定时间 (s)")

    parser.add_argument(
        "--grasp_z_end",
        type=str,
        default="0.23",
        help="抓取时末端法兰 Z 高度覆盖值 (m); 留空 '' 时按二次定位深度与物体高度自适应计算; 初期默认设为安全值 0.23",
    )
    parser.add_argument("--grasp_sink_ratio", type=float, default=0.5, help="自适应下探占物体高度的比例 (默认 0.5 即一半高度)")
    parser.add_argument("--min_grasp_sink_m", type=float, default=0.005, help="自适应最小下探深度 (m, 默认 0.005)")
    parser.add_argument(
        "--max_grasp_sink_m",
        type=float,
        default=0.035,
        help="自适应最大下探深度上限 / 夹爪内腔深度上限 (m, 默认 0.035, 防夹爪根部顶到高物体顶面)",
    )
    parser.add_argument("--grasp_sink_m", type=float, default=None, help="可选手动固定下探深度覆盖值 (m, 默认留空走自适应)")
    parser.add_argument("--pre_grasp_z_offset", type=float, default=0.10, help="预抓取相对抓取高度的抬升偏移 (m)")
    parser.add_argument("--lift_z_offset", type=float, default=0.12, help="抓取闭合后的抬升高度 (m)")
    parser.add_argument("--open_gripper_dist", type=float, default=0.070, help="接近与观测时的夹爪开口距离 (m)")
    parser.add_argument(
        "--grasp_tighten_m",
        type=float,
        default=0.005,
        help="夹爪闭合距离相对抓取点物体轮廓宽度的收紧量 (m, 默认 0.005 即收紧 0.5cm)",
    )
    parser.add_argument("--grip_force", type=float, default=30.0, help="抓取夹持力 (N)")

    # 安全边界
    parser.add_argument("--min_z_end", type=float, default=0.22, help="末端防撞最低 Z 高度下限 (m)")
    parser.add_argument("--max_z_end", type=float, default=0.46, help="末端最高 Z 高度上限 (m)")
    parser.add_argument("--min_xy_radius", type=float, default=0.10, help="最小水平半径 (m)")
    parser.add_argument("--max_xy_radius", type=float, default=0.45, help="最大水平半径 (m)")

    # 流程控制与文件目录
    parser.add_argument(
        "--skip_relocalize",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="full 模式下跳过二次定位直接抓取 (0/1)",
    )
    parser.add_argument(
        "--stop_after_relocalize",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="full 模式下完成二次定位后暂停退出, 不执行下探 (0/1)",
    )
    parser.add_argument(
        "--runtime_dir",
        type=str,
        default=os.path.join(root_dir, "agent_control/runtime"),
        help="运行状态与可视化图输出目录",
    )
    parser.add_argument("--scene_json_path", type=str, default="", help="桌面物体清单 JSON 路径")
    parser.add_argument("--rgb_path", type=str, default="", help="relocalize 离线调试: 指定 RGB 图像路径")
    parser.add_argument("--depth_path", type=str, default="", help="relocalize 离线调试: 指定 Depth 图像路径")
    parser.add_argument(
        "--dry_run",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="仅做离线几何与安全规划计算, 不连接真机 (0/1)",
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


def load_or_resolve_target(args: argparse.Namespace,
                           scene_json_path: str,
                           active_target_path: str) -> Dict[str, Any]:
    """
    加载或解析当前抓取操作的目标物体信息:
    支持命令行手动坐标覆盖 (--target_xyz)、按标签从 scene_objects.json 筛选 (--label) 或读取单步缓存 active_target.json
    Args:
        args (argparse.Namespace): 命令行参数对象
        scene_json_path (str): 桌面物体清单 JSON 路径
        active_target_path (str): 当前激活目标缓存 JSON 路径
    Returns:
        (Dict[str, Any]): 目标物体信息字典
    """

    if args.target_xyz.strip():
        xyz = parse_float_list(args.target_xyz, expected_len=3, name="--target_xyz")
        assert xyz is not None
        rz = float(args.target_rz) if args.target_rz is not None else 0.0

        return {
            "label": args.label.strip() or "manual_target",
            "coarse_xyz": xyz,
            "xyz_base": xyz,
            "rz": rz,
            "rz_deg": round(float(np.degrees(rz)), 2),
            "size_xy": [0.04, 0.04],
            "grasp_width_m": 0.035,
            "selection_reason": "manual_cli_override",
        }
    # end if

    if args.label.strip():
        objects = load_scene_objects(scene_json_path)
        approx_xy = parse_float_list(args.approx_xy, name="--approx_xy") if args.approx_xy.strip() else None
        target, _ = select_target_object(objects, label=args.label, approx_xy=approx_xy)
        return target
    # end if

    if os.path.exists(active_target_path):
        with open(active_target_path, "r") as f:
            cached = json.load(f)
        # end with

        if isinstance(cached, dict) and cached.get("valid", True) is False:
            reason = cached.get("invalidated_reason", "previous_grasp_executed")
            raise RuntimeError(
                f"Cached target in {active_target_path} is INVALIDATED ({reason}). "
                f"Please re-run scan_scene.sh / detect_single.sh before starting a new grasp."
            )
        # end if

        return cached
    # end if

    raise ValueError("Provide --label (after running scan_scene) or --target_xyz, or run --mode select first.")
# end def load_or_resolve_target


def save_active_target(target_info: Dict[str, Any],
                       active_target_path: str) -> None:
    """
    保存当前激活的目标状态至 active_target.json, 供后续单步调试子操作衔接读取
    Args:
        target_info (Dict[str, Any]): 目标状态字典
        active_target_path (str): 保存文件路径
    """

    os.makedirs(os.path.dirname(active_target_path), exist_ok=True)
    payload = {"valid": True, **target_info}
    with open(active_target_path, "w") as f:
        json.dump(to_jsonable(payload), f, indent=2, ensure_ascii=False)
    # end with
# end def save_active_target


def run() -> None:
    """
    抓取模块主调度入口 (支持 select / observe / relocalize / execute / full)
    """

    args = parse_args()
    setup_logging(args.debug)

    os.makedirs(args.runtime_dir, exist_ok=True)
    scene_json_path = args.scene_json_path.strip() or os.path.join(args.runtime_dir, "scene_objects.json")
    active_target_path = os.path.join(args.runtime_dir, "active_target.json")
    grasp_z_override = float(args.grasp_z_end) if args.grasp_z_end.strip() else None

    calib = CalibBundle(
        cam_params_path=args.cam_params_path,
        calib_handeye_path=args.calib_handeye_path,
        calib_gripper_path=args.calib_gripper_path,
    )

    # 1. 子操作 select: 筛选目标
    if args.mode == "select":
        target = load_or_resolve_target(args, scene_json_path, active_target_path)
        save_active_target(target, active_target_path)
        logger.info(
            f"Selected target: {PRINT_GREEN}{target['label']}{PRINT_RESET}, "
            f"xyz={target['coarse_xyz']}, rz={target['rz_deg']} deg ({target['selection_reason']})"
        )
        emit_result(
            {
                "ok": True,
                "operation": "grasp:select",
                "target": target,
                "active_target_path": active_target_path,
            },
            exit_code=0,
        )
    # end if

    target = load_or_resolve_target(args, scene_json_path, active_target_path)

    # 2. 子操作 observe: 移动到无遮挡二次观测位
    if args.mode == "observe":
        arm = (
            None
            if args.dry_run
            else connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)
        )

        obs = plan_reachable_observe_pose(
            target_info=target,
            calib=calib,
            obs_z_offset=args.obs_z_offset,
            min_z_end=args.min_z_end,
            max_z_end=args.max_z_end,
            min_xy_radius=args.min_xy_radius,
            max_xy_radius=args.max_xy_radius,
            open_gripper_dist=args.open_gripper_dist,
            arm=arm,
        )

        target["rz"] = round(obs["obs_rz"], 5)
        target["rz_deg"] = round(float(np.degrees(obs["obs_rz"])), 2)
        target["observe_plan"] = {
            "obs_xyz": [round(v, 5) for v in obs["obs_xyz"]],
            "obs_rz": round(obs["obs_rz"], 5),
            "xy_offset": [round(v, 5) for v in obs["xy_offset"]],
            "target_uv": obs["target_uv"],
            "expected_cam_depth_m": obs["expected_cam_depth_m"],
            "T_base_end_obs": np.round(obs["T_base_end_obs"], 6).tolist(),
        }

        arm_state = None
        if not args.dry_run:
            assert arm is not None
            arm.set_gripper_dist(float(args.open_gripper_dist), grip_force=float(args.grip_force))
            time.sleep(0.3)

            logger.info(
                f"{PRINT_BLUE}Moving to secondary observe pose: xyz={target['observe_plan']['obs_xyz']}, "
                f"xy_offset={target['observe_plan']['xy_offset']} ...{PRINT_RESET}"
            )
            if not arm.set_pose(obs["T_base_end_obs"]):
                raise RuntimeError("Failed to move arm to secondary observation pose.")
            # end if

            time.sleep(max(0.1, float(args.settle_sec)))
            arm_state = read_arm_state(arm)
            target["observe_actual_T_base_end"] = arm.get_pose().tolist()
        # end if

        save_active_target(target, active_target_path)
        emit_result(
            {
                "ok": True,
                "operation": "grasp:observe",
                "dry_run": bool(args.dry_run),
                "control_mode": "PF",
                "target_label": target["label"],
                "coarse_xyz": target["coarse_xyz"],
                "observe_plan": target["observe_plan"],
                "active_target_path": active_target_path,
                "arm_state": arm_state,
            },
            exit_code=0,
        )
    # end if

    # 3. 子操作 relocalize: 提示框投影 + SAM2 分割 + 深度重定位 (不更新 rz)
    if args.mode == "relocalize":
        offline = bool(args.rgb_path.strip() and args.depth_path.strip())
        arm_state = None

        if offline:
            bgr_img = cv2.imread(args.rgb_path, cv2.IMREAD_COLOR)
            depth_img = cv2.imread(args.depth_path, cv2.IMREAD_UNCHANGED)
            if bgr_img is None or depth_img is None:
                raise FileNotFoundError(f"Failed to read offline rgb/depth: {args.rgb_path}, {args.depth_path}")
            # end if

            if "observe_actual_T_base_end" in target:
                T_obs = np.asarray(target["observe_actual_T_base_end"], dtype=np.float64)
            elif "observe_plan" in target:
                T_obs = np.asarray(target["observe_plan"]["T_base_end_obs"], dtype=np.float64)
            else:
                obs = plan_reachable_observe_pose(
                    target,
                    calib,
                    args.obs_z_offset,
                    args.min_z_end,
                    args.max_z_end,
                    args.min_xy_radius,
                    args.max_xy_radius,
                    args.open_gripper_dist,
                )
                T_obs = obs["T_base_end_obs"]
            # end if
        else:
            arm = connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)
            arm_state = read_arm_state(arm)
            T_obs = arm.get_pose()

            with RgbdSession(args.color_img_topic, args.depth_img_topic) as cam:
                bgr_img, depth_img = cam.capture(calib=calib)
            # end with

            cv2.imwrite(os.path.join(args.runtime_dir, "relocalize_color.png"), bgr_img)
            cv2.imwrite(os.path.join(args.runtime_dir, "relocalize_depth.png"), depth_img)
        # end if

        with LmSegmentorClient(host=args.server_host, port=args.server_port, timeout=args.timeout, debug=args.debug) as client:
            reloc_info, vis_img = relocalize_target_with_sam(
                bgr_img=bgr_img,
                depth_img=depth_img,
                T_base_end_obs=T_obs,
                target_info=target,
                calib=calib,
                client=client,
                prompt_padding_m=args.prompt_padding_m,
                open_gripper_dist=args.open_gripper_dist,
                max_shift_m=args.max_relocalize_shift_m,
            )
        # end with

        vis_path = os.path.join(args.runtime_dir, "relocalize_vis.png")
        cv2.imwrite(vis_path, vis_img)

        target["refined_xyz"] = reloc_info["refined_xyz"]
        target["refined_height_m"] = reloc_info["height_m"]
        target["refined_grasp_width_m"] = reloc_info["grasp_width_m"]
        target["has_table_ref"] = reloc_info["has_table_ref"]
        target["relocalize_info"] = {**reloc_info, "vis_image_path": vis_path}
        save_active_target(target, active_target_path)

        emit_result(
            {
                "ok": True,
                "operation": "grasp:relocalize",
                "offline": offline,
                "target_label": target["label"],
                "relocalize": target["relocalize_info"],
                "active_target_path": active_target_path,
                "arm_state": arm_state,
            },
            exit_code=0,
        )
    # end if

    # 4. 子操作 execute: 执行平移下探物理抓取
    if args.mode == "execute":
        final_xyz = target.get("refined_xyz") or target.get("coarse_xyz") or target["xyz_base"]
        final_rz = float(target["rz"])
        final_height_m = float(target.get("refined_height_m") or target.get("height_m", 0.02))
        final_has_table = bool(target.get("has_table_ref", False))
        fallback_w = float(target.get("size_xy", [0.04, 0.035])[1])
        final_width_m = float(target.get("refined_grasp_width_m") or target.get("grasp_width_m", fallback_w))
        grip_plan = compute_close_gripper_dist(final_width_m, tighten_m=args.grasp_tighten_m)

        z_info = compute_grasp_flange_z(
            z_obj=final_xyz[2],
            obj_height_m=final_height_m,
            has_table_ref=final_has_table,
            calib=calib,
            grasp_z_end_override=grasp_z_override,
            sink_ratio=args.grasp_sink_ratio,
            min_sink_m=args.min_grasp_sink_m,
            max_sink_m=args.max_grasp_sink_m,
            fixed_sink_m=args.grasp_sink_m,
            min_z_end=args.min_z_end,
        )

        if args.dry_run:
            validate_target_xyz(
                final_xyz[0],
                final_xyz[1],
                z_info["z_end_grasp"],
                args.min_z_end,
                args.max_z_end,
                args.min_xy_radius,
                args.max_xy_radius,
                label="grasp_pose",
            )
            emit_result(
                {
                    "ok": True,
                    "operation": "grasp:execute",
                    "dry_run": True,
                    "control_mode": "PF",
                    "target_label": target["label"],
                    "grasp_object_xyz": final_xyz,
                    "rz": final_rz,
                    "gripper_plan": grip_plan,
                    "height_plan": z_info,
                },
                exit_code=0,
            )
        # end if

        arm = connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)
        try:
            motion_res = execute_physical_grasp(
                arm=arm,
                obj_xyz=final_xyz,
                rz=final_rz,
                z_info=z_info,
                pre_grasp_z_offset=args.pre_grasp_z_offset,
                lift_z_offset=args.lift_z_offset,
                open_gripper_dist=args.open_gripper_dist,
                close_gripper_dist=grip_plan["close_gripper_dist"],
                grip_force=args.grip_force,
                min_z_end=args.min_z_end,
                max_z_end=args.max_z_end,
                min_xy_radius=args.min_xy_radius,
                max_xy_radius=args.max_xy_radius,
            )
        finally:
            # 一旦触发物理抓取动作, 无论成功或异常均使过往检测定位结果失效
            invalidate_detection_results(
                scene_json_path=scene_json_path,
                active_target_path=active_target_path,
                reason=f"grasp_execute_triggered_for_{target['label']}",
            )
        # end try

        emit_result(
            {
                "ok": True,
                "operation": "grasp:execute",
                "control_mode": "PF",
                "target_label": target["label"],
                "grasp_object_xyz": final_xyz,
                "gripper_plan": grip_plan,
                "height_plan": z_info,
                "motion": motion_res,
                "scene_cache_invalidated": True,
                "arm_state": read_arm_state(arm),
            },
            exit_code=0,
        )
    # end if

    # 5. 子操作 full: 完整两阶段闭环抓取
    save_active_target(target, active_target_path)
    logger.info(
        f"{PRINT_GREEN}[Full Grasp] Target='{target['label']}', coarse_xyz={target['coarse_xyz']}, "
        f"rz={target['rz_deg']} deg ({target.get('selection_reason')}){PRINT_RESET}"
    )

    arm = (
        None
        if args.dry_run
        else connect_arm(ip=args.ip, arm_index=args.arm_index, speed_level=args.speed_level, use_pf_mode=True)
    )

    obs = plan_reachable_observe_pose(
        target_info=target,
        calib=calib,
        obs_z_offset=args.obs_z_offset,
        min_z_end=args.min_z_end,
        max_z_end=args.max_z_end,
        min_xy_radius=args.min_xy_radius,
        max_xy_radius=args.max_xy_radius,
        open_gripper_dist=args.open_gripper_dist,
        arm=arm,
    )

    target["rz"] = round(obs["obs_rz"], 5)
    target["rz_deg"] = round(float(np.degrees(obs["obs_rz"])), 2)
    target["observe_plan"] = {
        "obs_xyz": [round(v, 5) for v in obs["obs_xyz"]],
        "obs_rz": round(obs["obs_rz"], 5),
        "xy_offset": [round(v, 5) for v in obs["xy_offset"]],
        "target_uv": obs["target_uv"],
        "expected_cam_depth_m": obs["expected_cam_depth_m"],
    }

    if args.dry_run:
        fallback_w = float(target.get("size_xy", [0.04, 0.035])[1])
        coarse_w = float(target.get("grasp_width_m", fallback_w))
        grip_plan = compute_close_gripper_dist(coarse_w, tighten_m=args.grasp_tighten_m)
        z_info = compute_grasp_flange_z(
            z_obj=target["coarse_xyz"][2],
            obj_height_m=float(target.get("height_m", 0.02)),
            has_table_ref=bool(target.get("has_table_ref", False)),
            calib=calib,
            grasp_z_end_override=grasp_z_override,
            sink_ratio=args.grasp_sink_ratio,
            min_sink_m=args.min_grasp_sink_m,
            max_sink_m=args.max_grasp_sink_m,
            fixed_sink_m=args.grasp_sink_m,
            min_z_end=args.min_z_end,
        )
        prompt_box = project_object_prompt_box(
            obj_info=target,
            T_base_end_obs=obs["T_base_end_obs"],
            calib=calib,
            padding_m=args.prompt_padding_m,
            open_gripper_dist=args.open_gripper_dist,
        )
        emit_result(
            {
                "ok": True,
                "operation": "grasp:full",
                "dry_run": True,
                "control_mode": "PF",
                "target": target,
                "predicted_prompt_box": prompt_box,
                "gripper_plan": grip_plan,
                "height_plan": z_info,
            },
            exit_code=0,
        )
    # end if

    assert arm is not None
    final_xyz = list(target["coarse_xyz"])
    reloc_summary = None

    if not args.skip_relocalize:
        arm.set_gripper_dist(float(args.open_gripper_dist), grip_force=float(args.grip_force))
        time.sleep(0.3)

        logger.info(
            f"{PRINT_BLUE}[Full Grasp] Moving to secondary observe pose: {target['observe_plan']['obs_xyz']} "
            f"(xy_offset={target['observe_plan']['xy_offset']}) ...{PRINT_RESET}"
        )
        if not arm.set_pose(obs["T_base_end_obs"]):
            raise RuntimeError("Failed to move arm to secondary observation pose.")
        # end if

        time.sleep(max(0.1, float(args.settle_sec)))
        T_obs_actual = arm.get_pose()

        with RgbdSession(args.color_img_topic, args.depth_img_topic) as cam:
            bgr_img, depth_img = cam.capture(calib=calib)
        # end with

        cv2.imwrite(os.path.join(args.runtime_dir, "relocalize_color.png"), bgr_img)
        cv2.imwrite(os.path.join(args.runtime_dir, "relocalize_depth.png"), depth_img)

        with LmSegmentorClient(
            host=args.server_host, port=args.server_port, timeout=args.timeout, debug=args.debug
        ) as client:
            reloc_info, vis_img = relocalize_target_with_sam(
                bgr_img=bgr_img,
                depth_img=depth_img,
                T_base_end_obs=T_obs_actual,
                target_info=target,
                calib=calib,
                client=client,
                prompt_padding_m=args.prompt_padding_m,
                open_gripper_dist=args.open_gripper_dist,
                max_shift_m=args.max_relocalize_shift_m,
            )
        # end with

        vis_path = os.path.join(args.runtime_dir, "relocalize_vis.png")
        cv2.imwrite(vis_path, vis_img)

        final_xyz = list(reloc_info["refined_xyz"])
        reloc_summary = {**reloc_info, "vis_image_path": vis_path}
        target["refined_xyz"] = final_xyz
        target["refined_height_m"] = reloc_info["height_m"]
        target["refined_grasp_width_m"] = reloc_info["grasp_width_m"]
        target["has_table_ref"] = reloc_info["has_table_ref"]
        target["relocalize_info"] = reloc_summary
        save_active_target(target, active_target_path)

        logger.info(
            f"{PRINT_GREEN}[Full Grasp] Secondary localization updated xyz: "
            f"{target['coarse_xyz']} -> {final_xyz} (dXY={reloc_info['delta_xyz_mm'][:2]} mm, rz kept={target['rz_deg']} deg){PRINT_RESET}"
        )

        if args.stop_after_relocalize:
            emit_result(
                {
                    "ok": True,
                    "operation": "grasp:full(stopped_after_relocalize)",
                    "control_mode": "PF",
                    "target_label": target["label"],
                    "observe_plan": target["observe_plan"],
                    "relocalize": reloc_summary,
                    "active_target_path": active_target_path,
                    "arm_state": read_arm_state(arm),
                },
                exit_code=0,
            )
        # end if
    # end if

    final_height_m = float(target.get("refined_height_m") or target.get("height_m", 0.02))
    final_has_table = bool(target.get("has_table_ref", False))
    fallback_w = float(target.get("size_xy", [0.04, 0.035])[1])
    final_width_m = float(target.get("refined_grasp_width_m") or target.get("grasp_width_m", fallback_w))
    grip_plan = compute_close_gripper_dist(final_width_m, tighten_m=args.grasp_tighten_m)

    z_info = compute_grasp_flange_z(
        z_obj=final_xyz[2],
        obj_height_m=final_height_m,
        has_table_ref=final_has_table,
        calib=calib,
        grasp_z_end_override=grasp_z_override,
        sink_ratio=args.grasp_sink_ratio,
        min_sink_m=args.min_grasp_sink_m,
        max_sink_m=args.max_grasp_sink_m,
        fixed_sink_m=args.grasp_sink_m,
        min_z_end=args.min_z_end,
    )

    try:
        motion_res = execute_physical_grasp(
            arm=arm,
            obj_xyz=final_xyz,
            rz=float(target["rz"]),
            z_info=z_info,
            pre_grasp_z_offset=args.pre_grasp_z_offset,
            lift_z_offset=args.lift_z_offset,
            open_gripper_dist=args.open_gripper_dist,
            close_gripper_dist=grip_plan["close_gripper_dist"],
            grip_force=args.grip_force,
            min_z_end=args.min_z_end,
            max_z_end=args.max_z_end,
            min_xy_radius=args.min_xy_radius,
            max_xy_radius=args.max_xy_radius,
        )
    finally:
        # 一旦触发物理抓取动作, 无论成功或异常均使过往检测定位结果失效
        invalidate_detection_results(
            scene_json_path=scene_json_path,
            active_target_path=active_target_path,
            reason=f"grasp_full_triggered_for_{target['label']}",
        )
    # end try

    emit_result(
        {
            "ok": True,
            "operation": "grasp:full",
            "control_mode": "PF",
            "target_label": target["label"],
            "selection_reason": target.get("selection_reason"),
            "coarse_xyz": target["coarse_xyz"],
            "final_object_xyz": final_xyz,
            "rz": target["rz"],
            "rz_deg": target["rz_deg"],
            "observe_plan": target["observe_plan"],
            "relocalize": reloc_summary,
            "gripper_plan": grip_plan,
            "height_plan": z_info,
            "motion": motion_res,
            "scene_cache_invalidated": True,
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
        emit_result({"ok": False, "operation": "grasp", "error": str(exc)}, exit_code=1)
    # end try
# end if
