"""
大模型物体识别与实例分割集成类（Qwen 检测 + SAM2 分割）

主要功能:
- 类 LmSegmentor:
  - __init__(qwen_api_key, qwen_base_url, qwen_model, sam_model, device, min_area, text_prompt):
      在内部创建并持有 QwenWrapper（目标检测）与 SamWithBBoxWrapper（实例分割），模型只加载一次可复用
  - segment(bgr_img) -> dict:
      1) 调用 QwenWrapper.get_response 生成检测提示词对应的回答
      2) 调用 QwenWrapper.extract_detect_result 解析标签与检测框（换算到原图坐标）
      3) 调用 SamWithBBoxWrapper.segment 按框批量分割
      返回结构与 sam_with_bbox 一致: {"image_size": [w, h], "objects": [...]}
      （每个对象含 id / label / box / score / polygon / _mask，_mask 用于可视化）
- 可视化和保存复用 sam_with_bbox.py 的 visualize_result / save_result（prefix="lm_seg"）

命令行参数:
  --image_path   待分割图像路径（必填）
  --api_key      Qwen API 密钥（默认环境变量 QWEN_API_KEY）
  --base_url     Qwen API 基础 URL（默认环境变量 QWEN_BASE_URL 或 DashScope）
  --qwen_model   Qwen 模型名称（默认环境变量 QWEN_MODEL 或 qwen3.6-plus）
  --sam_model    SAM2 模型权重（默认 sam2_b.pt）
  --device       推理设备（例如 cuda:0 / cpu，留空自动选择）
  --min_area     过滤面积小于该值的掩码（默认 0）
  --alpha        掩码叠加透明度 [0, 1]（默认 0.45）
  --save_dir     结果保存目录，留空不保存（保存 lm_seg.png / lm_seg.json）
  --show         是否使用 OpenCV 窗口显示分割结果 (0/1, 默认 0)

依赖: ultralytics、openai、OpenCV、NumPy（需在安装 ultralytics 与 torch 的虚拟环境中运行）
"""

import argparse
import sys
import logging

logger = logging.getLogger(__name__)
import os

import cv2
import numpy as np


# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from agent_control.src.segment.qwen_detector import QwenWrapper
from agent_control.src.segment.sam_with_bbox import (
    SamWithBBoxWrapper,
    save_result,
    visualize_result,
)

DEFAULT_TEXT_PROMPT = "please provide the labels and locations of the objects in the image, " \
    "using bounding boxes in the format (x1, y1, x2, y2)"


######################################################## 类定义 ########################################################

class LmSegmentor:
    """集成 Qwen 目标检测与 SAM2 实例分割的大模型分割器。"""

    def __init__(self,
                 qwen_api_key: str,
                 qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
                 qwen_model: str = "qwen3.6-plus",
                 sam_model: str = "sam2_b.pt",
                 device: str = "",
                 min_area: int = 100,
                 text_prompt: str = DEFAULT_TEXT_PROMPT):
        """
        初始化 LmSegmentor
        Args:
            qwen_api_key (str): Qwen API 密钥
            qwen_base_url (str): Qwen API 基础 URL
            qwen_model (str): Qwen 模型名称
            sam_model (str): SAM2 模型权重名称或路径
            device (str): 推理设备,例如 cuda:0 或 cpu,留空自动选择
            min_area (int): 过滤面积小于该值的掩码,默认 0 不过滤
            text_prompt (str): 发送给 Qwen 的检测提示词
        """
        self.text_prompt = text_prompt
        self.qwen_wrapper = QwenWrapper(api_key=qwen_api_key,
                                        base_url=qwen_base_url,
                                        model=qwen_model)
        self.sam_wrapper = SamWithBBoxWrapper(model=sam_model,
                                              device=device,
                                              min_area=min_area)

        logger.info(f"LmSegmentor initialized with Qwen model: {qwen_model}, SAM model: {sam_model}, "
                     f"device: {device}, min_area: {min_area}")
        print()
    # end def __init__

    def segment(self, bgr_img: np.ndarray, text_prompt: str | None = None) -> dict:
        """
        对输入图像执行检测+分割

        Args:
            bgr_img (np.ndarray): 输入的BGR图像,格式为 CV_8UC3
            text_prompt (str | None): 可选自定义检测提示词(例如二次定位兜底时只检测特定目标类别)

        Returns:
            dict: 分割结果,结构为 {"image_size": [w, h], "objects": [...]}
                  每个 object 含 id/label/box/score/polygon/_mask
        """
        img_h, img_w = bgr_img.shape[:2]
        prompt = text_prompt.strip() if (text_prompt and text_prompt.strip()) else self.text_prompt

        response_text = self.qwen_wrapper.get_response(bgr_img=bgr_img, text=prompt)
        detections = QwenWrapper.extract_detect_result(text=response_text, img_size=[img_h, img_w])

        return self.sam_wrapper.segment(bgr_img=bgr_img, detections=detections)
    # end def segment

    def segment_with_boxes(self, bgr_img: np.ndarray, detections: list[dict]) -> dict:
        """
        跳过 Qwen 检测, 直接使用给定的候选提示框调用 SAM2 执行实例分割（用于抓取二次精定位）

        Args:
            bgr_img (np.ndarray): 输入的 BGR 图像, CV_8UC3
            detections (list[dict]): 提示框列表, 格式为 [{"label": str, "box": [x1, y1, x2, y2]}, ...]

        Returns:
            dict: 分割结果, 结构与 segment() 一致
        """
        return self.sam_wrapper.segment(bgr_img=bgr_img, detections=detections)
    # end def segment_with_boxes
# end class LmSegmentor


######################################################## 主函数 ########################################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 Qwen 检测 + SAM2 分割进行大模型实例分割")
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="待分割图像路径",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.environ.get("QWEN_API_KEY", ""),
        help="Qwen API 密钥,未提供时读取环境变量 QWEN_API_KEY",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        help="Qwen API 基础 URL",
    )
    parser.add_argument(
        "--qwen_model",
        type=str,
        default=os.environ.get("QWEN_MODEL", "qwen3.6-plus"),
        help="Qwen 模型名称,默认为 qwen3.6-plus",
    )
    parser.add_argument(
        "--sam_model",
        type=str,
        default="sam2_b.pt",
        help="SAM2 模型权重名称或路径,默认为 sam2_b.pt",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="推理设备,例如 cuda:0 或 cpu,留空自动选择",
    )
    parser.add_argument(
        "--min_area",
        type=int,
        default=0,
        help="过滤面积小于该值的掩码,默认 0 不过滤",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="掩码叠加透明度,取值范围 [0, 1]",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="",
        help="结果保存目录,留空则不保存",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=0,
        help="是否使用 OpenCV 窗口显示分割结果 (0/1)",
    )
    args = parser.parse_args()

    if not args.api_key:
        parser.error("请通过 --api_key 或环境变量 QWEN_API_KEY 提供 API 密钥")

    return args
# end def parse_args


def main() -> None:
    args = parse_args()

    bgr_img = cv2.imread(args.image_path, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise FileNotFoundError(f"Failed to read image: {args.image_path}")

    segmentor = LmSegmentor(qwen_api_key=args.api_key,
                            qwen_base_url=args.base_url,
                            qwen_model=args.qwen_model,
                            sam_model=args.sam_model,
                            device=args.device,
                            min_area=args.min_area)
    result = segmentor.segment(bgr_img=bgr_img)

    vis_img = None
    if args.save_dir or args.show > 0:
        vis_img = visualize_result(bgr_img=bgr_img, result=result, alpha=args.alpha)

    if args.save_dir:
        save_result(save_dir=args.save_dir, vis_img=vis_img, result=result, prefix="lm_seg")

    if args.show > 0:
        cv2.imshow("lm_seg", vis_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
# end def main


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
                        datefmt='%m-%d %H:%M:%S',
                        force=True)
    main()
# end if
