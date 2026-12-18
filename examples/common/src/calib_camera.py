"""
文件说明:
    读取文件夹中的图像( 拍照了标定板 ), 标定相机( 仅适用于针孔相机模型 )

主要内容:
- calib_camera(tag3d_list, tag2d_list_list, img_size):
    利用 AprilTag 标定板检测结果进行相机内参和畸变系数标定
    * 从每张图像提取有效 3D-2D 点对（检测到的 tag 需在标定板 3D 列表中）
    * 至少需要 10 张有效图像，否则返回 (None, None)
    * 调用 cv2.calibrateCamera 计算内参 K 与畸变 D，并打印 RMS 误差
- 主函数: 读取 --calib_board_info 指定的标定板信息（[tag_size, space_size, tag_rows, tag_cols]）
    遍历 --img_dir 中的图像，检测 AprilTag 后执行标定，可选保存结果

命令行参数:
  --calib_board_info  标定板信息 [tag_size, space_size, tag_rows, tag_cols]（必填）
  --img_dir           标定图像目录

依赖: OpenCV、apriltag2、NumPy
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

import apriltag2

# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from core.utils import (
    PRINT_GREEN, PRINT_YELLOW, PRINT_BLUE, PRINT_RED, PRINT_RESET,
)


######################################################### 函数定义 #########################################################

def calib_camera(tag3d_list: List[apriltag2.Tag3D],
                 tag2d_list_list: List[List[apriltag2.Tag2D]],
                 img_size: Tuple[int, int]) -> Tuple[List[float], List[float]]:
    """
    标定针孔相机的内参和畸变参数, 需要至少 10 张图像, 每张图像中至少检测到 4 个 tag2d.
    Args:
        tag3d_list (List[apriltag2.Tag3D]): 3D 标定板上的 tag 信息列表
        tag2d_list_list (List[List[apriltag2.Tag2D]]): 每张图像中检测到的 2D tag 信息列表
        img_size (Tuple[int, int]): 图像的尺寸 (宽, 高)

    Returns:
        Tuple[List[float], List[float]]: 相机的内参和畸变系数, 如果标定失败则返回 (None, None)
    """

    pts3d_list = []
    pts2d_list = []
    for tag2d_list in tag2d_list_list:

        pts3d = []
        pts2d = []

        for tag2d in tag2d_list:
            tag_id = tag2d.id
            tag3d = next((t for t in tag3d_list if t.id == tag_id), None)
            if tag3d is None:
                logger.warning(f"{PRINT_YELLOW}Tag ID {tag_id} detected in 2D but not found in 3D list. Skipping this tag.{PRINT_RESET}")
                continue
            # end if

            for i in range(4):
                pts3d.append(tag3d.corners[i])
                pts2d.append(tag2d.corners[i])
            # end for
        # end for

        if len(pts3d) < 4:
            logger.warning(f"{PRINT_YELLOW}Only {len(pts3d)} valid 3D-2D point pairs found in this image. At least 4 are required. Skipping this image.{PRINT_RESET}")
            continue
        # end if

        pts3d_list.append(np.array(pts3d))
        pts2d_list.append(np.array(pts2d))
    # end for

    if len(pts3d_list) < 10:
        logger.error(
            f"{PRINT_RED}Only {len(pts3d_list)} valid images with sufficient 3D-2D point pairs found. At least 10 are required for reliable calibration. Exiting.{PRINT_RESET}")
        return None, None
    # end if

    K = np.eye(3)
    D = np.zeros(5)

    # 执行相机标定 (objectPoints/imagePoints 需为每张图像一个数组的列表)
    ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objectPoints=pts3d_list,
        imagePoints=pts2d_list,
        imageSize=img_size,
        cameraMatrix=K,
        distCoeffs=D
    )

    intrinsic = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]  # fx, fy, cx, cy
    distortion = D.tolist()  # k1, k2, p1, p2, k3

    logger.info(f"Camera calibration RMS error: {ret}")
    logger.info(f"Camera matrix: {PRINT_GREEN}{intrinsic}{PRINT_RESET}")
    logger.info(f"Distortion coefficients: {PRINT_GREEN}{distortion}{PRINT_RESET}")
    print()

    return intrinsic, distortion
# end def calib_camera


######################################################### 主函数 #########################################################


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
                        datefmt='%m-%d %H:%M:%S',
                        force=True)

    parser = argparse.ArgumentParser(
        description="相机标定")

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

    args = parser.parse_args()

    calib_board_info = json.loads(args.calib_board_info)
    img_dir = args.img_dir

    print()
    print(f"标定板信息: {PRINT_BLUE}{calib_board_info}{PRINT_RESET}")
    print(f"图像目录: {PRINT_BLUE}{img_dir}{PRINT_RESET}")
    print()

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

    # 遍历每张图像, 检测 tag
    img_path_list = glob.glob(f'{img_dir}/*.png')
    img_path_list.sort()
    if len(img_path_list) == 0:
        logger.error(f"{PRINT_RED}No images found in {img_dir}. Exiting.{PRINT_RESET}")
        sys.exit(1)
    # end if

    tag2d_list_list = []

    for img_path in img_path_list:
        img_name = os.path.basename(img_path)
        img_id = os.path.splitext(img_name)[0]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            logger.warning(f"{PRINT_YELLOW}Failed to read image {img_name}, skipping.{PRINT_RESET}")
            continue
        # end if

        tag2d_list = detector.detect(img, -1)
        if len(tag2d_list) == 0:
            logger.warning(f"{PRINT_YELLOW}No tags detected in image {img_name}, skipping.{PRINT_RESET}")
            continue
        # end if

        # if True:
        #     bgr_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        #     detector.draw(bgr_img, tag2d_list)
        #     cv2.imshow("tag detection", bgr_img)
        #     cv2.waitKey(500)
        # # end if

        tag2d_list_list.append(tag2d_list)
    # end for

    # 执行相机标定
    img_size = (img.shape[1], img.shape[0])
    intrinsic, distortion = calib_camera(tag3d_list=tag3d_list,
                                         tag2d_list_list=tag2d_list_list,
                                         img_size=img_size)
    if intrinsic is None or distortion is None:
        logger.error(f"{PRINT_RED}Camera calibration failed. Exiting.{PRINT_RESET}")
        sys.exit(1)
    # end if

    # 保存标定结果
    save_path = os.path.join(os.path.dirname(img_dir), "cam_params.json")
    result_dict = {
        "camera_type": "Pinhole",
        "IntrinsicFormat": "fx,fy,cx,cy",
        "DistortionFormat": "k1,k2,p1,p2,k3",
        "resolution": [
            img_size[0],
            img_size[1]
        ],
        "intrinsic": intrinsic,
        "distortion": distortion
    }

    with open(save_path, 'w') as f:
        json.dump(result_dict, f, indent=4)
    # end if

    logger.info(f"Result saved to: {PRINT_GREEN}{save_path}.{PRINT_RESET}")

# end if __name__ == '__main__':
