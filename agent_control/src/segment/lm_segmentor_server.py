"""
lm_segmentor websocket 服务端（运行在使用虚拟环境且已安装 ultralytics 的环境）

提供物体识别分割 websocket 服务，响应 lm_segmentor_client.py 的请求。
消息格式与协议见 lm_segmentor_client.py 顶部说明。

主要功能:
- 类 LmSegmentorServer:
  - __init__(segmentor, host="127.0.0.1", port=8765)
  - _handle_connection(conn): 处理单个 websocket 连接，循环接收二进制帧并回复响应
  - _handle_message(raw_msg): 解析帧（ping / segment），segment 请求会解码图像、加推理锁串行调用
      LmSegmentor.segment，并将结果中的内部 _mask 字段剔除后打包返回（含 elapsed_ms；出错返回 ok=false + error）
  - serve_forever(): 启动 websockets.sync.server.serve 并阻塞运行，支持 Ctrl+C 优雅退出
- 同一时刻只处理一个推理请求（threading.Lock 串行化）

命令行参数:
  --host        监听地址（默认 127.0.0.1）
  --port        监听端口（默认 8765）
  --api_key     Qwen API 密钥（默认环境变量 QWEN_API_KEY）
  --base_url    Qwen API 基础 URL（默认环境变量 QWEN_BASE_URL 或 DashScope）
  --qwen_model  Qwen 模型名称（默认环境变量 QWEN_MODEL 或 qwen3.6-plus）
  --sam_model   SAM2 模型权重名称或路径（默认 sam2_b.pt）
  --device      推理设备（例如 cuda:0 / cpu，留空自动选择）
  --min_area    过滤面积小于该值的掩码（默认 0 不过滤）

依赖: ultralytics、openai、websockets、OpenCV、NumPy（运行在 PoseEstimation 等虚拟环境）
"""

import argparse
import sys
import logging

logger = logging.getLogger(__name__)
import os
import threading
import time

from websockets.sync.server import serve


# 导入本工程的模块
code_dir = os.path.dirname(os.path.realpath(__file__))
root_dir = os.path.normpath(f'{code_dir}/../../../')
sys.path.append(root_dir)

from agent_control.src.segment.lm_segmentor import LmSegmentor
from agent_control.src.segment.lm_segmentor_client import decode_image, pack_message, unpack_message


######################################################## 类定义 ########################################################

class LmSegmentorServer:
    """提供 websocket 物体识别分割服务的服务端。"""

    def __init__(self,
                 segmentor: LmSegmentor,
                 host: str = "127.0.0.1",
                 port: int = 8765):
        """
        初始化 LmSegmentorServer
        Args:
            segmentor (LmSegmentor): 检测+分割器实例
            host (str): 监听地址
            port (int): 监听端口
        """
        self.segmentor = segmentor
        self.host = host
        self.port = port
        self._infer_lock = threading.Lock()  # 同一时刻只处理一个推理请求
    # end def __init__

    def _handle_connection(self, conn) -> None:
        """处理单个 websocket 连接。"""
        peer = getattr(conn, "remote_address", None)
        logger.info(f"Client connected: {peer}")
        try:
            for raw_msg in conn:
                if isinstance(raw_msg, str):
                    conn.send(pack_message({"ok": False, "error": "binary frame required"}))
                    continue
                conn.send(self._handle_message(raw_msg))
        except Exception as e:
            logger.warning(f"Connection error from {peer}: {e}")
        finally:
            logger.info(f"Client disconnected: {peer}")
    # end def _handle_connection

    def _handle_message(self, raw_msg: bytes) -> bytes:
        """解析并处理单条请求,返回打包后的响应。"""
        try:
            header, payload = unpack_message(raw_msg)
        except Exception as e:
            return pack_message({"ok": False, "error": f"Invalid message: {e}"})

        msg_type = header.get("type")
        req_id = header.get("id")

        if msg_type == "ping":
            return pack_message({"type": "ping_response", "id": req_id, "ok": True})

        if msg_type not in ("segment", "segment_bbox"):
            return pack_message({"type": "segment_response", "id": req_id, "ok": False,
                                 "error": f"Unknown message type: {msg_type}"})

        t0 = time.time()
        try:
            bgr_img = decode_image(payload)
            with self._infer_lock:
                if msg_type == "segment_bbox":
                    detections = header.get("detections")
                    if detections is None and "boxes" in header:
                        default_label = header.get("label", "target")
                        detections = [{"label": default_label, "box": b} for b in header["boxes"]]
                    result = self.segmentor.segment_with_boxes(bgr_img=bgr_img, detections=detections or [])
                else:
                    custom_prompt = header.get("text_prompt")
                    result = self.segmentor.segment(bgr_img=bgr_img, text_prompt=custom_prompt)
            elapsed_ms = (time.time() - t0) * 1000
            logger.info(f"Request id={req_id} type={msg_type} done in {elapsed_ms:.1f} ms, "
                         f"image={bgr_img.shape[1]}x{bgr_img.shape[0]}, "
                         f"objects={len(result.get('objects', []))}")
            result_json = {
                "image_size": result.get("image_size", []),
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
            return pack_message({
                "type": "segment_response",
                "id": req_id,
                "ok": True,
                "result": result_json,
                "elapsed_ms": round(elapsed_ms, 1),
            })
        except Exception as e:
            logger.exception(f"Request id={req_id} failed")
            return pack_message({
                "type": "segment_response",
                "id": req_id,
                "ok": False,
                "error": str(e),
            })
    # end def _handle_message

    def serve_forever(self) -> None:
        """启动 websocket 服务并阻塞运行。"""
        logger.info(f"Starting LmSegmentorServer on ws://{self.host}:{self.port}")
        with serve(self._handle_connection, self.host, self.port, max_size=None) as server:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                logger.info("Server interrupted, shutting down ...")
    # end def serve_forever
# end class LmSegmentorServer


######################################################## 主函数 ########################################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 Qwen 检测 + SAM2 分割的 websocket 服务端")
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="监听地址,默认 127.0.0.1",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="监听端口,默认 8765",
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
    args = parser.parse_args()

    if not args.api_key:
        parser.error("请通过 --api_key 或环境变量 QWEN_API_KEY 提供 API 密钥")

    return args
# end def parse_args


def main() -> None:
    args = parse_args()

    segmentor = LmSegmentor(qwen_api_key=args.api_key,
                            qwen_base_url=args.base_url,
                            qwen_model=args.qwen_model,
                            sam_model=args.sam_model,
                            device=args.device,
                            min_area=args.min_area)

    server = LmSegmentorServer(segmentor=segmentor, host=args.host, port=args.port)
    server.serve_forever()
# end def main


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
                        datefmt='%m-%d %H:%M:%S',
                        force=True)
    main()
# end if
