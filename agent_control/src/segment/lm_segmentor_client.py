"""
lm_segmentor websocket 客户端（运行在系统环境，不依赖 ultralytics/torch）

通过 websocket 请求 lm_segmentor_server.py 提供的物体识别分割服务：
请求为图像，响应为检测+分割结果（与 ROS2 service 的 request/response 类似）。

协议（二进制单帧）:
  [4 字节大端 uint32: header 长度][header JSON utf-8][payload]
  - 请求: {"type": "segment", "id": n, "encoding": "png"|"jpeg", "shape": [h, w, c]} + 图像字节
          {"type": "ping", "id": n}
  - 响应: {"type": "segment_response", "id": n, "ok": true,
           "result": {"image_size": [w, h], "objects": [{"id","label","box","score","polygon"}]},
           "elapsed_ms": ...}
          或 {"id": n, "ok": false, "error": "..."}；ping 返回 {"type": "ping_response", ...}

主要功能:
- 工具函数: polygons_to_masks(result, img_shape) 由响应中的 polygon 重建二值 _mask 供可视化使用
- 类 LmSegmentorClient:
  - __init__(host="127.0.0.1", port=8765, timeout=60.0, debug=False)
  - connect() / close() / with 上下文；ping() 健康检查
  - segment(bgr_img, encoding="png") -> dict: 发送请求并等待同 id 响应；
      超时抛 TimeoutError（并关闭连接避免残留响应影响后续请求）；服务端错误抛 RuntimeError
  - _request(header, payload): 递增请求 id、发送、校验响应 id、统计耗时
- 主函数中可视化与保存复用 sam_with_bbox.py 的 visualize_result / save_result（prefix="lm_seg"）

命令行参数:
  --image_path  待分割图像路径（必填）
  --host        服务端地址（默认 127.0.0.1）
  --port        服务端端口（默认 8765）
  --timeout     请求超时时间/秒（默认 60）
  --save_dir    结果保存目录，留空则不保存
  --alpha       掩码叠加透明度 [0, 1]（默认 0.45）
  --show        是否使用 OpenCV 窗口显示分割结果 (0/1, 默认 0)
  --debug       是否打印请求/响应调试信息 (0/1, 默认 0)

依赖: websockets (>= 14, 使用 websockets.sync API)、OpenCV、NumPy
"""

import argparse
import os
import sys
import logging

logger = logging.getLogger(__name__)
import time

import json
import struct

import cv2
import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect


# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from agent_control.src.segment.sam_with_bbox import save_result, visualize_result


######################################################## 工具函数 ########################################################

HEADER_LEN = struct.Struct(">I")


def pack_message(header: dict, payload: bytes = b"") -> bytes:
    """将 header JSON 与二进制 payload 打包成单帧消息: [4B 大端长度][header][payload]。"""
    header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
    return HEADER_LEN.pack(len(header_bytes)) + header_bytes + payload
# end def pack_message


def unpack_message(data: bytes) -> tuple[dict, bytes]:
    """解包消息,返回 (header, payload)。"""
    if len(data) < HEADER_LEN.size:
        raise ValueError("Message too short")
    header_len = HEADER_LEN.unpack_from(data, 0)[0]
    if len(data) < HEADER_LEN.size + header_len:
        raise ValueError("Invalid header length")
    header_start = HEADER_LEN.size
    header_end = header_start + header_len
    header = json.loads(data[header_start:header_end].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Header must be a JSON object")
    return header, data[header_end:]
# end def unpack_message


def encode_image(bgr_img: np.ndarray, encoding: str = "png") -> bytes:
    """将 BGR 图像编码为指定格式字节流。"""
    ext = "." + encoding.lower()
    ok, buf = cv2.imencode(ext, bgr_img)
    if not ok:
        raise ValueError(f"Failed to encode image as {encoding}")
    return buf.tobytes()
# end def encode_image


def decode_image(data: bytes) -> np.ndarray:
    """将字节流解码为 BGR 图像。"""
    if not data:
        raise ValueError("Empty image payload")
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image payload")
    return img
# end def decode_image


def polygons_to_masks(result: dict, img_shape: tuple[int, int]) -> dict:
    """由响应中的 polygon 重建二值 _mask,用于可视化。"""
    img_h, img_w = img_shape
    for obj in result.get("objects", []):
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        polygon = obj.get("polygon", [])
        if len(polygon) >= 3:
            pts = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 1)
        obj["_mask"] = mask
    return result
# end def polygons_to_masks


######################################################## 类定义 ########################################################

class LmSegmentorClient:
    """通过 websocket 请求 lm_segmentor_server 分割服务的客户端。"""

    def __init__(self,
                 host: str = "127.0.0.1",
                 port: int = 8765,
                 timeout: float = 60.0,
                 debug: bool = False):
        """
        初始化 LmSegmentorClient
        Args:
            host (str): 服务端地址
            port (int): 服务端端口
            timeout (float): 单次请求超时时间(秒)
            debug (bool): 是否打印调试信息
        """
        self.host = host
        self.port = port
        self.timeout = float(timeout)
        self.debug = debug

        self._ws = None
        self._next_id = 0
    # end def __init__

    @property
    def uri(self) -> str:
        return f"ws://{self.host}:{self.port}"
    # end def uri

    def connect(self) -> None:
        """建立 websocket 连接。"""
        if self._ws is not None:
            return
        logger.info(f"Connecting to {self.uri} ...")
        self._ws = connect(self.uri, open_timeout=self.timeout, max_size=None)
        if self.debug:
            logger.info(f"Connected to {self.uri}")
    # end def connect

    def close(self) -> None:
        """关闭 websocket 连接。"""
        if self._ws is not None:
            try:
                self._ws.close()
            finally:
                self._ws = None
    # end def close

    def __enter__(self) -> "LmSegmentorClient":
        self.connect()
        return self
    # end def __enter__

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
    # end def __exit__

    def _request(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        """发送一次请求并等待相同 id 的响应。"""
        if self._ws is None:
            self.connect()
        self._next_id += 1
        req_id = self._next_id
        header = {**header, "id": req_id}
        msg = pack_message(header, payload)

        t0 = time.time()
        if self.debug:
            logger.info(f"Send request id={req_id} type={header.get('type')} payload={len(payload)}B")
        try:
            self._ws.send(msg)
            reply = self._ws.recv(timeout=self.timeout)
        except TimeoutError as e:
            # 超时后服务端可能仍会返回该请求,关闭连接避免残留响应影响后续请求
            self.close()
            raise TimeoutError(f"Request id={req_id} timed out after {self.timeout}s") from e
        except WebSocketException as e:
            self.close()
            raise ConnectionError(f"Websocket error: {e}") from e

        elapsed_ms = (time.time() - t0) * 1000
        if isinstance(reply, str):
            raise ValueError(f"Unexpected text reply: {reply[:200]}")

        resp_header, resp_payload = unpack_message(reply)
        if resp_header.get("id") != req_id:
            raise RuntimeError(f"Response id mismatch: expected {req_id}, got {resp_header.get('id')}")
        if self.debug:
            logger.info(f"Recv response id={req_id} in {elapsed_ms:.1f} ms, payload={len(resp_payload)}B")
        return resp_header, resp_payload
    # end def _request

    def ping(self) -> bool:
        """探测服务是否可用。"""
        try:
            header, _ = self._request({"type": "ping"})
            return bool(header.get("ok", False))
        except Exception:
            return False
    # end def ping

    def segment(self,
                bgr_img: np.ndarray,
                encoding: str = "png",
                text_prompt: str | None = None) -> dict:
        """
        请求对图像进行物体识别与分割

        Args:
            bgr_img (np.ndarray): 输入的BGR图像,格式为 CV_8UC3
            encoding (str): 图像传输编码,支持 "png" 或 "jpeg"
            text_prompt (str | None): 可选定向检测提示词

        Returns:
            dict: 分割结果,结构为 {"image_size": [w, h], "objects": [...]}
                  每个 object 含 id/label/box/score/polygon
        """
        if bgr_img is None or bgr_img.ndim != 3:
            raise ValueError("bgr_img must be a 3-channel image")
        img_h, img_w = bgr_img.shape[:2]
        payload = encode_image(bgr_img, encoding=encoding)
        header = {
            "type": "segment",
            "encoding": encoding.lower(),
            "shape": [img_h, img_w, bgr_img.shape[2]],
        }
        if text_prompt:
            header["text_prompt"] = text_prompt
        resp_header, _ = self._request(header, payload)
        if not resp_header.get("ok", False):
            raise RuntimeError(f"Server error: {resp_header.get('error', 'unknown')}")

        result = resp_header.get("result", {})
        if not isinstance(result, dict):
            raise RuntimeError("Invalid result field in response")

        if self.debug:
            logger.info(f"Server elapsed_ms={resp_header.get('elapsed_ms')} debug={resp_header.get('debug')}")
        return result
    # end def segment

    def segment_with_boxes(self,
                           bgr_img: np.ndarray,
                           detections: list[dict],
                           encoding: str = "png") -> dict:
        """
        使用给定提示框直接请求服务端 SAM2 实例分割（不调用 Qwen 大模型）。

        Args:
            bgr_img (np.ndarray): 输入的 BGR 图像, CV_8UC3
            detections (list[dict]): [{"label": str, "box": [x1, y1, x2, y2]}, ...]
            encoding (str): 图像传输编码, "png" 或 "jpeg"

        Returns:
            dict: {"image_size": [w, h], "objects": [{"id","label","box","score","polygon"}, ...]}
        """
        if bgr_img is None or bgr_img.ndim != 3:
            raise ValueError("bgr_img must be a 3-channel image")
        img_h, img_w = bgr_img.shape[:2]
        payload = encode_image(bgr_img, encoding=encoding)
        header = {
            "type": "segment_bbox",
            "encoding": encoding.lower(),
            "shape": [img_h, img_w, bgr_img.shape[2]],
            "detections": detections,
        }
        resp_header, _ = self._request(header, payload)
        if not resp_header.get("ok", False):
            raise RuntimeError(f"Server error: {resp_header.get('error', 'unknown')}")

        result = resp_header.get("result", {})
        if not isinstance(result, dict):
            raise RuntimeError("Invalid result field in response")
        return result
    # end def segment_with_boxes
# end class LmSegmentorClient


######################################################## 主函数 ########################################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="lm_segmentor websocket 客户端")
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="待分割图像路径",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="服务端地址,默认 127.0.0.1",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="服务端端口,默认 8765",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="请求超时时间(秒),默认 60",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="",
        help="结果保存目录,留空则不保存",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="掩码叠加透明度,取值范围 [0, 1]",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=0,
        help="是否使用 OpenCV 窗口显示分割结果 (0/1)",
    )
    parser.add_argument(
        "--box",
        type=str,
        default="",
        help="可选单框提示 JSON '[x1,y1,x2,y2]', 提供时仅调用服务端 SAM2 (segment_bbox)",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="target",
        help="配合 --box 使用的标签名, 默认 target",
    )
    parser.add_argument(
        "--debug",
        type=int,
        default=0,
        help="是否打印调试信息 (0/1)",
    )
    return parser.parse_args()
# end def parse_args


def main() -> None:
    args = parse_args()

    bgr_img = cv2.imread(args.image_path, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise FileNotFoundError(f"Failed to read image: {args.image_path}")

    client = LmSegmentorClient(host=args.host,
                               port=args.port,
                               timeout=args.timeout,
                               debug=bool(args.debug))
    with client:
        if args.box.strip():
            box_vals = json.loads(args.box)
            logger.info(f"send image + box={box_vals} to {client.uri} for SAM2 bbox segmentation ...")
            result = client.segment_with_boxes(bgr_img, [{"label": args.label, "box": box_vals}])
        else:
            logger.info(f"send image to {client.uri} for segmentation ...")
            result = client.segment(bgr_img)

    logger.info(f"Segmented {len(result.get('objects', []))} objects.")

    vis_img = None
    if args.save_dir or args.show > 0:
        polygons_to_masks(result, bgr_img.shape[:2])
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
