"""
文件说明:
    读取图片以及对应的机械臂末端位姿数据, 定位每张图像中标定板的位姿,
    再利用这些数据进行手眼标定, 最终得到机械臂末端与相机之间的变换关系.

主要内容:
- calib_handeye(arm_pose_dict, cam_pose_dict, eye_in_hand=True):
    手眼标定主函数
    * 内嵌 solve_axxb(T01s, T23s, method): 求解 AX=XB 等价形式，支持 OpenCV cv2.CALIB_HAND_EYE_* 各方法
    * 内嵌 compute_error(T01s, T23s, T12): 计算各方法标定误差（旋转误差、平移误差）
    * 内嵌 calib(T01s, T23s): 尝试多种方法并选择误差最小结果
    * eye_in_hand=True 求解 T_end_cam，否则求解 T_base_cam 相关形式
    返回 4x4 变换矩阵，失败返回 None
- 主流程: 读取相机参数、标定板信息、图像目录与 arm_pose.json，检测 AprilTag 计算每帧 T_cam_board，
    执行手眼标定并保存结果 JSON（包含 T_end_cam、T_base_cam、eye_in_hand 等字段）

命令行参数:
  --cam_params_path   相机参数 JSON 路径（必填）
  --calib_board_info  标定板信息 [tag_size, space_size, tag_rows, tag_cols]（必填）
  --img_dir           标定图像目录（必填）
  --arm_pose_path     机械臂末端位姿 JSON 路径（必填）

依赖: OpenCV、apriltag2、transforms3d、NumPy、本工程 core.utils
"""

import logging

logger = logging.getLogger(__name__)
import os
import sys
import argparse
import glob
import json

from typing_extensions import List, Tuple, Dict

import numpy as np
import cv2
import transforms3d

import apriltag2

# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET,
    read_cam_params, inv_tf
)
from core.arm_wrapper import ArmWrapper


######################################################### 函数定义 #########################################################

def calib_handeye(arm_pose_dict: Dict[int, np.ndarray],
                  cam_pose_dict: Dict[int, np.ndarray],
                  eye_in_hand: bool = True) -> np.ndarray:
    """
    手眼标定, 计算机械臂末端与相机之间的变换关系
    Args:
        arm_pose_dict (Dict[int,np.ndarray]): 机械臂末端位姿数据, key为图像id, value为机械臂末端位姿 T_base_end
        cam_pose_dict (Dict[int,np.ndarray]): 相机位姿数据, key为图像id, value为相机位姿 T_cam_board
        eye_in_hand (bool): 是否为眼在手标定, 默认值为 True

    Returns:
        np.ndarray: 机械臂与相机之间的变换关系(4x4矩阵), 如果标定失败则返回 None
    """

    def solve_axxb(T01s: np.ndarray, T23s: np.ndarray, method: int) -> np.ndarray:
        """
        求解 AX=XB 问题, 形式如下: 给定两组相同数量位姿 { T01 } 和 { T23 },
        对于任意两对位姿 <T01_i , T23_i> 和 <T01_j , T23_j> 都满足等式: T01_i * T12 * T23_i = T01_j * T12 * T23_j , 
        即: (T01_j^-1 * T01_i) * T12 = T12 * (T23_j * T23_i^-1), 目标是求解常量 T12
        Args:
            T01s (np.ndarray): 从坐标系 1-->0 的位姿变化矩阵, shape为(N, 4, 4)
            T23s (np.ndarray): 从坐标系 3-->2 的位姿变化矩阵, shape为(N, 4, 4)
            method (int): 求解 AX=XB 问题所使用的方法, 取值为 OpenCV 中的 cv2.CALIB_HAND_EYE_* 常量

        Returns:
            T12 (np.ndarray): 从坐标系 2-->1 的变换矩阵, shape为(4, 4), 如果标定失败则返回 None
        """

        if T01s.ndim != 3 or T23s.ndim != 3 \
                or T01s.shape[1:] != (4, 4) \
                or T23s.shape[1:] != (4, 4) \
                or T01s.shape[0] != T23s.shape[0]:
            logger.error("Invalid hand-eye pose array shapes.")
            return None
        # end if

        if not np.all(np.isfinite(T01s)) or not np.all(np.isfinite(T23s)):
            logger.error("Hand-eye pose arrays contain non-finite values.")
            return None
        # end if

        try:
            R, t = cv2.calibrateHandEye(
                T01s[:, :3, :3],
                T01s[:, :3, 3],
                T23s[:, :3, :3],
                T23s[:, :3, 3],
                method=method  # 采用指定的方法
            )
        except cv2.error as e:
            logger.error(f"OpenCV hand-eye calibration failed: {e}")
            return None
        # end try

        if R is None or t is None \
                or R.shape != (3, 3) or t.size != 3 \
                or not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
            logger.error("OpenCV returned an invalid hand-eye calibration result.")
            return None
        # end if

        T12 = np.eye(4, dtype=np.float64)
        T12[:3, :3] = R
        T12[:3, 3] = t.ravel()

        return T12
    # end def solve_axxb

    def compute_error(T01s: np.ndarray, T23s: np.ndarray, T12: np.ndarray) -> Tuple[float, float]:
        """
        计算标定结果的误差:
        计算所有位姿对的平均旋转误差(度)和平均平移误差(毫米).
        对每对 (i, j), 先计算 T03_i = T01_i * T12 * T23_i 和 T03_j = T01_j * T12 * T23_j,
        再计算 dT = T03_j * inv(T03_i), 其中旋转误差 = angle(dT.R), 平移误差 = ||dT.t||.

        Args:
            T01s (np.ndarray): 从坐标系 1-->0 的位姿变化矩阵, shape为(N, 4, 4)
            T23s (np.ndarray): 从坐标系 3-->2 的位姿变化矩阵, shape为(N, 4, 4)
            T12 (np.ndarray): 从坐标系 2-->1 的变换矩阵, shape为(4, 4)

        Returns:
            Tuple[float, float]: (平均旋转误差(度), 平均平移误差(毫米))
        """

        assert T01s.shape[0] == T23s.shape[0], \
            f"T01s and T23s must have the same number of poses, got {T01s.shape[0]} vs {T23s.shape[0]}"

        N = T01s.shape[0]
        if N < 2:
            return 0.0, 0.0
        # end if

        # T03_i = T01_i * T12 * T23_i,  shape: (N, 4, 4)
        T03s = T01s @ T12 @ T23s

        sum_delta_angle = 0.0
        sum_delta_position = 0.0
        count = 0

        for i in range(N):
            for j in range(i + 1, N):
                # dT = T03_j * inv(T03_i)
                dT = T03s[j] @ np.linalg.inv(T03s[i])

                # 旋转误差: 从旋转矩阵提取旋转角
                R = dT[:3, :3]
                cos_angle = (np.trace(R) - 1.0) / 2.0
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                delta_angle = np.arccos(cos_angle)

                # 平移误差: 平移向量的模
                delta_position = np.linalg.norm(dT[:3, 3])

                sum_delta_angle += delta_angle
                sum_delta_position += delta_position
                count += 1
            # end for
        # end for

        error_r = sum_delta_angle / count * 180.0 / np.pi   # 弧度 -> 度
        error_p = sum_delta_position / count * 1000.0       # 米 -> 毫米

        return error_r, error_p
    # end def compute_error

    def calib(T01s: np.ndarray, T23s: np.ndarray) -> np.ndarray:
        method_list = [
            ("PARK", cv2.CALIB_HAND_EYE_PARK),
            ("TSAI", cv2.CALIB_HAND_EYE_TSAI),
            ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
            ("ANDREFF", cv2.CALIB_HAND_EYE_ANDREFF),
            ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS),
        ]

        min_err_r = float('inf')
        min_err_p = float('inf')
        best_T = None
        best_name = ""
        for method_name, method in method_list:
            T = solve_axxb(T01s, T23s, method=method)
            if T is None:
                continue
            # end if

            err_r, err_p = compute_error(T01s, T23s, T)
            if err_p < min_err_p:
                min_err_r = err_r
                min_err_p = err_p
                best_T = T
                best_name = method_name
            # end if
        # end for

        logger.info(f"Best calibration result using [{PRINT_GREEN}{best_name}{PRINT_RESET}] method, "
                     f"error: rotation(deg) = {PRINT_GREEN}{min_err_r:.4f}{PRINT_RESET}, "
                     f"translation(mm) = {PRINT_GREEN}{min_err_p:.4f}{PRINT_RESET}")

        return best_T
    # end def calib

    arm_pose_list = []  # T_base_end
    cam_pose_list = []  # T_cam_board
    for img_id in arm_pose_dict:
        if img_id in cam_pose_dict:
            arm_pose_list.append(arm_pose_dict[img_id])
            cam_pose_list.append(cam_pose_dict[img_id])
        else:
            logger.warning(f"{PRINT_YELLOW}No camera pose for image {img_id}, skipping.{PRINT_RESET}")
        # end if
    # end for

    if len(arm_pose_list) < 4:
        logger.error(
            f"{PRINT_RED}Not enough valid data for hand-eye calibration. Need at least 4 pairs of poses, but got {len(arm_pose_list)}. Exiting.{PRINT_RESET}")
        return None
    # end if

    if eye_in_hand:
        logger.info(f"Using {PRINT_GREEN}{len(arm_pose_list)}{PRINT_RESET} valid pairs of arm and camera poses for calibration.")
        T01s = np.array(arm_pose_list)   # T_base_end
        T23s = np.array(cam_pose_list)   # T_cam_board
        T_end_cam = calib(T01s, T23s)
        if T_end_cam is None:
            return None
        # end if

        logger.info(f"Calibration result (T_end_cam):\n{PRINT_GREEN}{T_end_cam}{PRINT_RESET}")
        return T_end_cam
    else:

        T01s = np.zeros((len(arm_pose_list), 4, 4), dtype=np.float64)
        T23s = np.array(cam_pose_list)   # T_cam_board
        for i in range(len(arm_pose_list)):
            T01s[i] = inv_tf(arm_pose_list[i])   # T_end_base
        # end for
        T_base_cam = calib(T01s, T23s)
        if T_base_cam is None:
            return None
        # end if

        logger.info(f"Calibration result (T_base_cam):\n{PRINT_GREEN}{T_base_cam}{PRINT_RESET}")
        return T_base_cam
    # end if
# end def calib_handeye


######################################################### 主函数 #########################################################

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
                        datefmt='%m-%d %H:%M:%S',
                        force=True)

    parser = argparse.ArgumentParser(
        description="手眼标定")

    parser.add_argument(
        "--cam_params_path",
        type=str,
        required=True,
        help="相机参数文件的路径")

    parser.add_argument(
        "--calib_board_info",
        type=str,
        required=True,
        help="标定板信息 [tag_size, space_size, tag_rows, tag_cols]")

    parser.add_argument(
        "--img_dir",
        type=str,
        required=True,
        help="保存图像的目录")

    parser.add_argument(
        "--arm_pose_path",
        type=str,
        required=True,
        help="机械臂末端位姿文件的路径")

    args = parser.parse_args()

    cam_params_path = args.cam_params_path
    calib_board_info = json.loads(args.calib_board_info)
    img_dir = args.img_dir
    arm_pose_path = args.arm_pose_path

    print()
    print(f"相机参数文件路径: {PRINT_BLUE}{cam_params_path}{PRINT_RESET}")
    print(f"标定板信息: {PRINT_BLUE}{calib_board_info}{PRINT_RESET}")
    print(f"图像目录: {PRINT_BLUE}{img_dir}{PRINT_RESET}")
    print(f"机械臂末端位姿文件路径: {PRINT_BLUE}{arm_pose_path}{PRINT_RESET}")
    print()

    # 读取相机参数
    intrinsic, distortion = read_cam_params(cam_params_path)
    if intrinsic is None:
        logger.error("Failed to read camera parameters. Exiting.")
        sys.exit(1)
    # end if
    K = np.array([[intrinsic[0], 0, intrinsic[2]],
                  [0, intrinsic[1], intrinsic[3]],
                  [0, 0, 1]])
    D = np.array(distortion) if distortion is not None else None

    # 读取机械臂末端位姿数据
    pose_dict = json.load(open(arm_pose_path, 'r'))
    if len(pose_dict) == 0:
        logger.error(f"{PRINT_RED}No arm pose data found in {arm_pose_path}. Exiting.{PRINT_RESET}")
        sys.exit(1)
    # end if
    eye_in_hand = pose_dict.get("eye_in_hand", True)  # 默认值为 True

    # 创建标定板
    tag3d_list = apriltag2.create_calib_board_3d(
        tag_size=calib_board_info[0],
        space_size=calib_board_info[1],
        rows=calib_board_info[2],
        cols=calib_board_info[3]
    )

    # 创建检测器
    detector = apriltag2.Detector(
        tag_family='tag36h11',
        black_border=2,
    )

    # 遍历每张图像, 定位标定板, 计算手眼标定所需的数据
    arm_pose_dict = {}
    cam_pose_dict = {}

    img_path_list = glob.glob(f'{img_dir}/*.png')
    img_path_list.sort()
    if len(img_path_list) == 0:
        logger.error(f"{PRINT_RED}No images found in {img_dir}. Exiting.{PRINT_RESET}")
        sys.exit(1)
    # end if

    for img_path in img_path_list:
        img_name = os.path.basename(img_path)
        img_id = os.path.splitext(img_name)[0]

        logger.info(f"Processing image: {PRINT_BLUE}{img_id}{PRINT_RESET}")

        if f"{img_id}" not in pose_dict:
            logger.warning(f"{PRINT_YELLOW}No arm pose data for image {img_name}, skipping.{PRINT_RESET}")
            continue
        # end if
        arm_pose = pose_dict[f"{img_id}"]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            logger.warning(f"{PRINT_YELLOW}Failed to read image {img_name}, skipping.{PRINT_RESET}")
            continue
        # end if

        tag2d_list = detector.detect(img, -1)

        # if True:
        #     bgr_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        #     detector.draw(bgr_img, tag2d_list)
        #     cv2.imshow("tag detection", bgr_img)
        #     cv2.waitKey(500)
        # # end if

        cam_pose = apriltag2.locate_calib_board(
            tag2d_list=tag2d_list,
            tag3d_list=tag3d_list,
            K=K,
            D=D,
            th_reproj=1.0,
        )
        if cam_pose is None:
            logger.warning(f"{PRINT_YELLOW}Failed to locate calibration board in image {img_name}, skipping.{PRINT_RESET}")
            continue
        # end if

        cam_pose_dict[img_id] = cam_pose
        arm_pose_dict[img_id] = ArmWrapper.array_to_matrix(arm_pose)

        print()
    # end for

    # 执行手眼标定
    T_arm_cam = calib_handeye(arm_pose_dict, cam_pose_dict, eye_in_hand=eye_in_hand)
    if T_arm_cam is None:
        logger.error(f"{PRINT_RED}Hand-eye calibration failed. Exiting.{PRINT_RESET}")
        sys.exit(1)
    # end if

    # 保存标定结果
    save_path = os.path.join(os.path.dirname(arm_pose_path), "calib_handeye.json")
    result_dict = {
        "QuaternionFormat": "qw,qx,qy,qz"
    }
    R = T_arm_cam[:3, :3]
    t = T_arm_cam[:3, 3]
    q = transforms3d.quaternions.mat2quat(R).tolist()  # qw,qx,qy,qz
    if eye_in_hand:
        result_dict["T_armend_cam"] = {
            "t": t.tolist(),
            "q": q,
            "R": R.tolist()
        }
    else:
        result_dict["T_armbase_cam"] = {
            "t": t.tolist(),
            "q": q,
            "R": R.tolist()
        }
    # end if

    with open(save_path, 'w') as f:
        json.dump(result_dict, f, indent=4)
    # end if

    logger.info(f"Result saved to: {PRINT_GREEN}{save_path}{PRINT_RESET}")

# end if __name__ == '__main__':
