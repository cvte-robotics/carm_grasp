"""
基于检测框使用 ultralytics SAM2 进行实例分割

主要功能:
- 工具函数:
  - normalize_detections(raw, img_shape): 规范化检测框并裁剪到图像范围，跳过非法/退化框
  - load_detections(det_path, img_shape): 读取检测框 JSON（兼容 list 与 {"objects"/"detections"/"results": [...]}）
  - mask_to_polygon(mask): 提取掩码最大外轮廓并近似为多边形点列
  - make_palette(n): 生成固定 seed 可复现的 BGR 调色板
  - draw_label(img, text, org, color): 带底色的文本标签绘制
  - visualize_result(bgr_img, result, alpha): 将掩码与检测框叠加到图像，返回可视化图
  - save_result(save_dir, vis_img, result, prefix="sam_seg"): 保存结果图像与 JSON（JSON 中剔除内部 _mask 字段）
- 类 SamWithBBoxWrapper:
  - __init__(model="sam2_b.pt", device="", min_area=0): 懒加载 ultralytics SAM2 模型（import 下沉到此处，便于客户端环境复用本模块工具函数）
  - segment(bgr_img, detections) -> dict: 用检测框批量 prompt SAM2 分割，返回
        {"image_size": [w, h], "objects": [{"id", "label", "box", "score", "polygon", "_mask"}, ...]}
        通过 res.boxes.cls 记录的输入框索引与检测结果对齐；_mask 为二值掩码，供可视化使用
- 注意: 本模块中的 visualize_result / save_result / mask_to_polygon 会被 lm_segmentor.py 与 lm_segmentor_client.py 复用

命令行参数:
  --image_path  待分割图像路径（必填）
  --det_path    检测框 JSON 路径（必填，格式 [{"label": str, "box": [x1, y1, x2, y2]}, ...]）
  --sam_model   SAM2 模型权重名称或路径（默认 sam2_b.pt）
  --save_dir    结果保存目录，留空则不保存
  --device      推理设备（例如 cuda:0 / cpu，留空自动选择）
  --alpha       掩码叠加透明度 [0, 1]（默认 0.45）
  --min_area    过滤面积小于该值的掩码（默认 0 不过滤）
  --show        是否使用 OpenCV 窗口显示分割结果 (0/1, 默认 0)

依赖: ultralytics（需包含 SAM2 支持）、OpenCV、NumPy
"""

import argparse
import json
import logging
import os

import cv2
import numpy as np


logger = logging.getLogger(__name__)

######################################################## 工具函数 ########################################################


def normalize_detections(raw: list[dict], img_shape: tuple[int, int]) -> list[dict]:
    """将检测结果规范化(支持可选的 points 与 point_labels 联合提示),并将坐标限制在图像范围内。"""
    img_h, img_w = img_shape
    detections = []
    for item in raw:
        label = item.get("label", "unknown")
        box = item.get("box", None)
        if box is None or len(box) != 4:
            logger.warning(f"Skip invalid box: {item}")
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        x1 = int(np.clip(round(x1), 0, img_w - 1))
        y1 = int(np.clip(round(y1), 0, img_h - 1))
        x2 = int(np.clip(round(x2), 0, img_w - 1))
        y2 = int(np.clip(round(y2), 0, img_h - 1))
        if x2 <= x1 or y2 <= y1:
            logger.warning(f"Skip degenerate box: {box}")
            continue

        norm_item: dict = {"label": label, "box": [x1, y1, x2, y2]}

        raw_pts = item.get("points")
        raw_lbls = item.get("point_labels")
        if raw_pts is not None and len(raw_pts) > 0:
            pts_clipped = []
            lbls_clean = []
            for p_idx, pt in enumerate(raw_pts):
                if pt is None or len(pt) != 2:
                    continue
                pu = int(np.clip(round(float(pt[0])), 0, img_w - 1))
                pv = int(np.clip(round(float(pt[1])), 0, img_h - 1))
                pts_clipped.append([pu, pv])
                lbl_val = 1 if (raw_lbls is None or p_idx >= len(raw_lbls)) else int(raw_lbls[p_idx])
                lbls_clean.append(1 if lbl_val > 0 else 0)
            if pts_clipped:
                norm_item["points"] = pts_clipped
                norm_item["point_labels"] = lbls_clean

        detections.append(norm_item)
    return detections
# end def normalize_detections


def load_detections(det_path: str, img_shape: tuple[int, int]) -> list[dict]:
    """读取检测框 JSON,并将坐标限制在图像范围内。"""
    with open(det_path, "r") as f:
        raw = json.load(f)

    # 兼容 list 与 {"objects"/"detections"/"results": [...]} 两种结构
    if isinstance(raw, dict):
        for key in ("objects", "detections", "results"):
            if key in raw:
                raw = raw[key]
                break
        else:
            raise ValueError(f"Unsupported detection json structure: {det_path}")
    if not isinstance(raw, list):
        raise ValueError(f"Detection json should be a list, got {type(raw).__name__}")
    return normalize_detections(raw, img_shape)
# end def load_detections


def mask_to_polygon(mask: np.ndarray, approx_eps_ratio: float = 0.002) -> list[list[int]]:
    """提取掩码最大外轮廓并简化多边形。"""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    eps = approx_eps_ratio * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, eps, True)
    return [[int(p[0][0]), int(p[0][1])] for p in approx]
# end def mask_to_polygon


def make_palette(n: int, seed: int = 42) -> list[tuple[int, int, int]]:
    """生成固定可复现的高对比度 BGR 调色板。"""
    rng = np.random.default_rng(seed)
    palette = []
    for _ in range(max(n, 1)):
        palette.append(tuple(int(c) for c in rng.integers(40, 256, size=3)))
    return palette
# end def make_palette


def draw_label(img: np.ndarray,
               text: str,
               org: tuple[int, int],
               color: tuple[int, int, int],
               font_scale: float = 0.5,
               thickness: int = 1) -> None:
    """带底色的小标签绘制,提高可读性。"""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x, y = org
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + baseline - 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
# end def draw_label


######################################################## 类定义 ########################################################

class SamWithBBoxWrapper:
    """基于检测框使用 ultralytics SAM2 进行实例分割的封装类。"""

    def __init__(self,
                 model: str = "sam2_b.pt",
                 device: str = "",
                 min_area: int = 100):
        """
        初始化 SamWithBBoxWrapper
        Args:
            model (str): SAM2 模型权重名称或路径,默认为 "sam2_b.pt"
            device (str): 推理设备,例如 "cuda:0" 或 "cpu",留空由 ultralytics 自动选择
            min_area (int): 过滤面积小于该值的掩码,默认 0 不过滤
        """
        from ultralytics import SAM

        self.model_name = model
        self.device = device
        self.min_area = int(min_area)

        logger.info(f"Loading SAM model: {self.model_name}")
        self.model = SAM(self.model_name)
    # end def __init__

    def segment(self,
                bgr_img: np.ndarray,
                detections: list[dict]) -> dict:
        """
        使用检测框对图像进行实例分割

        Args:
            bgr_img (np.ndarray): 输入的BGR图像,格式为 CV_8UC3
            detections (list[dict]): 检测结果,格式为 [{"label": str, "box": [x1, y1, x2, y2]}, ...]

        Returns:
            dict: 分割结果,结构为 {"image_size": [w, h], "objects": [...]}
                  每个 object 含 id/label/box/score/polygon/_mask (其中 _mask 为二值掩码,仅用于后续可视化)
        """
        img_h, img_w = bgr_img.shape[:2]
        valid_dets = normalize_detections(detections, (img_h, img_w))
        result = {
            "image_size": [img_w, img_h],
            "objects": [],
        }
        if not valid_dets:
            logger.warning("No valid detections, nothing to segment.")
            return result

        predict_kwargs = dict(
            retina_masks=True,
            verbose=False,
            conf=0.0,  # 保留全部掩码,通过 cls 索引与输入框对齐
        )
        if self.device:
            predict_kwargs["device"] = self.device

        # 按每个提示框附带的点提示数量分组批量推理, 保证同一批次内 points 张量维度 (G, K, 2) 对齐
        groups: dict[int, list[tuple[int, dict]]] = {}
        for orig_idx, det in enumerate(valid_dets):
            k_pts = len(det.get("points", []))
            groups.setdefault(k_pts, []).append((orig_idx, det))

        logger.info(f"Segmenting {len(valid_dets)} prompt(s) across {len(groups)} batch group(s) ...")
        for k_pts, group_items in groups.items():
            group_boxes = [item[1]["box"] for item in group_items]
            call_kwargs = dict(predict_kwargs)
            if k_pts > 0:
                call_kwargs["points"] = [item[1]["points"] for item in group_items]
                call_kwargs["labels"] = [item[1]["point_labels"] for item in group_items]

            results = self.model.predict(source=bgr_img, bboxes=group_boxes, **call_kwargs)
            res = results[0]

            if res.masks is not None and res.masks.data is not None and len(res.masks.data) > 0:
                masks = res.masks.data.detach().cpu().numpy()
                scores = res.boxes.conf.detach().cpu().numpy()
                box_indices = res.boxes.cls.detach().cpu().numpy().astype(int)

                for mask, score, local_idx in zip(masks, scores, box_indices):
                    if local_idx < 0 or local_idx >= len(group_items):
                        continue
                    orig_idx, det = group_items[local_idx]
                    mask_u8 = (mask > 0.5).astype(np.uint8)
                    area = int(mask_u8.sum())
                    if area < self.min_area or area == 0:
                        continue
                    result["objects"].append({
                        "id": int(orig_idx),
                        "label": det["label"],
                        "box": det["box"],
                        "score": float(score),
                        "polygon": mask_to_polygon(mask_u8),
                        "_mask": mask_u8,
                    })
            else:
                logger.warning("SAM returned no masks for prompt group.")

        result["objects"].sort(key=lambda o: o["id"])
        return result
    # end def segment
# end class SamWithBBoxWrapper


######################################################## 主函数 ########################################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于检测框使用 ultralytics SAM2 进行实例分割")
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="待分割图像路径",
    )
    parser.add_argument(
        "--det_path",
        type=str,
        required=True,
        help="检测框 JSON 路径,格式为 [{\"label\": str, \"box\": [x1, y1, x2, y2]}, ...]",
    )
    parser.add_argument(
        "--sam_model",
        type=str,
        default="sam2_b.pt",
        help="SAM2 模型权重名称或路径,默认为 sam2_b.pt",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="",
        help="结果保存目录,留空则不保存结果图像和 JSON",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="推理设备,例如 cuda:0 或 cpu,留空由 ultralytics 自动选择",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="掩码叠加透明度,取值范围 [0, 1]",
    )
    parser.add_argument(
        "--min_area",
        type=int,
        default=0,
        help="过滤面积小于该值的掩码,默认 0 不过滤",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=0,
        help="是否使用 OpenCV 窗口显示分割结果 (0/1)",
    )
    return parser.parse_args()
# end def parse_args


def visualize_result(bgr_img: np.ndarray,
                     result: dict,
                     alpha: float = 0.45) -> np.ndarray:
    """将分割掩码与检测框叠加到图像上,返回可视化图像。"""
    objects = result.get("objects", [])
    palette = make_palette(len(objects))
    overlay = bgr_img.copy()
    for obj, color in zip(objects, palette):
        overlay[obj["_mask"] > 0] = color

    alpha = float(np.clip(alpha, 0.0, 1.0))
    vis_img = cv2.addWeighted(overlay, alpha, bgr_img, 1.0 - alpha, 0.0)
    for obj, color in zip(objects, palette):
        x1, y1, x2, y2 = obj["box"]
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 1)
        draw_label(vis_img, f'{obj["label"]}#{obj["id"]}', (x1, y1), color)
    return vis_img
# end def visualize_result


def save_result(save_dir: str,
                vis_img: np.ndarray,
                result: dict,
                prefix: str = "sam_seg") -> None:
    """保存结果图像和 JSON 文件(JSON 中不包含内部 _mask 字段)。"""
    os.makedirs(save_dir, exist_ok=True)

    save_img_path = os.path.join(save_dir, f"{prefix}.png")
    if not cv2.imwrite(save_img_path, vis_img):
        raise IOError(f"Failed to save result image: {save_img_path}")
    logger.info(f"Result image saved to: {save_img_path}")

    result_json = {
        "image_size": result["image_size"],
        "objects": [
            {
                "id": obj["id"],
                "label": obj["label"],
                "box": obj["box"],
                "score": obj["score"],
                "polygon": obj["polygon"],
            }
            for obj in result.get("objects", [])
        ],
    }
    json_save_path = os.path.join(save_dir, f"{prefix}.json")
    with open(json_save_path, "w") as f:
        json.dump(result_json, f, indent=4)
    logger.info(f"Segmentation results saved to: {json_save_path}")
# end def save_result


def main() -> None:
    args = parse_args()

    bgr_img = cv2.imread(args.image_path, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise FileNotFoundError(f"Failed to read image: {args.image_path}")
    if not os.path.isfile(args.det_path):
        raise FileNotFoundError(f"Failed to read detections: {args.det_path}")

    detections = load_detections(args.det_path, bgr_img.shape[:2])

    wrapper = SamWithBBoxWrapper(model=args.sam_model,
                                 device=args.device,
                                 min_area=args.min_area)
    result = wrapper.segment(bgr_img=bgr_img, detections=detections)

    vis_img = visualize_result(bgr_img=bgr_img, result=result, alpha=args.alpha)

    if args.save_dir:
        save_result(save_dir=args.save_dir, vis_img=vis_img, result=result)

    if args.show > 0:
        cv2.imshow("sam_seg", vis_img)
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
