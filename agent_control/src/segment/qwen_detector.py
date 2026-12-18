"""
使用 Qwen 视觉语言模型进行目标检测

主要功能:
- 类 QwenWrapper:
  - __init__(api_key, base_url, model): 初始化 OpenAI 兼容客户端（默认 DashScope compatible-mode，默认模型 qwen3.6-plus）
  - get_response(bgr_img, text, print_detail): 将 BGR 图像编码为 JPEG data URL 发送给 Qwen（开启流式思考 enable_thinking），
      返回最终回答文本（reasoning_content 与 content 独立处理，避免流式 chunk 丢失回答）
  - _get_data_url(bgr_img): 图像 -> base64 Data URL
  - extract_json_payload(text): 从回答中提取 JSON（兼容 ```json ... ``` 代码块和文本中首个可解析 JSON）
  - extract_detect_result(text, img_size): 将 Qwen 基于 1000x1000 的 bbox_2d 坐标换算到原图坐标，
      返回 [{"label": str, "box": [x1, y1, x2, y2]}, ...]
- 常量 QWEN_IMAGE_INPUT_SIZE = 1000: Qwen 输入图像会被缩放到的尺寸

命令行参数:
  --image_path      待检测图像路径（必填）
  --api_key         Qwen API 密钥（默认读取环境变量 QWEN_API_KEY）
  --base_url        Qwen API 基础 URL（默认读取 QWEN_BASE_URL 或 DashScope）
  --qwen_model      Qwen 模型名称（默认读取 QWEN_MODEL 或 qwen3.6-plus）
  --save_dir        结果保存目录，留空不保存（保存 qwen_det.png / qwen_det.json）
  --show            是否使用 OpenCV 窗口显示检测结果 (0/1, 默认 0)

依赖: openai (OpenAI 兼容接口)、OpenCV、NumPy
"""

import logging

logger = logging.getLogger(__name__)
import time
import json
import argparse
import os

import cv2
import numpy as np
import base64
import re

import openai


######################################################## 类定义 ########################################################

QWEN_IMAGE_INPUT_SIZE = 1000
"""输入到 Qwen 模型的图像会被缩放到 1000x1000 大小,因此输出的坐标信息也是基于这个尺寸"""


class QwenWrapper:
    def __init__(self,
                 api_key: str,
                 base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
                 model: str = "qwen3.6-plus",
                 ):
        """
        初始化 QwenWrapper
        Args:
            api_key (str): API 密钥
            base_url (str): 基础 URL
            model (str): 模型名称,默认为 "qwen3.6-plus"
        """
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self.model = model

        logger.info(f"QwenWrapper initialized with model:\033[92m {self.model} \033[0m \n")
    # end def __init__

    def get_response(self,
                     bgr_img: np.ndarray,
                     text: str,
                     print_detail: bool = False) -> str:
        """
        发送图像和文本提示到 Qwen 模型,并获取响应

        Args:
            bgr_img (np.ndarray): 输入的BGR图像,格式为 CV_8UC3
            text (str): 文本提示
            print_detail (bool): 是否打印模型返回的中间过程和最终响应文本

        Returns:
            str: 模型生成的响应文本
        """
        image_data_url = self._get_data_url(bgr_img)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                                "url": image_data_url
                        },
                    },
                    {
                        "type": "text",
                        "text": text
                    },
                ],
            },
        ]

        # 是否开启思考过程,开启后会先返回reasoning_content字段的内容,最后返回content字段的内容。
        # 对于qwen3.5、qwen3-vl-plus、 qwen3-vl-flash可通过enable_thinking开启或关闭思考、
        # 对于qwen3-vl-235b-a22b-thinking等带thinking后缀的模型,enable_thinking仅支持设置为开启,对其他Qwen-VL模型均不适用
        enable_thinking = True

        # 思考过程的最大Token数,开启思考过程后有效,超过这个Token数后会强制结束思考过程并开始回复。
        # 对于qwen3.5、qwen3-vl-plus、 qwen3-vl-flash可通过thinking_budget设置思考预算、
        # 对于qwen3-vl-235b-a22b-thinking等带thinking后缀的模型,thinking_budget参数不适用,对其他Qwen-VL模型均适用
        thinking_budget = 81920

        logger.info(f"Sending request to Qwen model, waiting for response...")
        t = time.time()

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,

            extra_body={
                'enable_thinking': enable_thinking,
                "thinking_budget": thinking_budget
            },

            # 解除以下注释会在最后一个 chunk 返回 Token 使用量
            stream_options={
                "include_usage": True
            }
        )

        cost_time = (time.time() - t) * 1000
        t = time.time()
        logger.info(f"Response received in {cost_time:.2f} ms, processing chunks...")

        is_thinking = False   # 判断是否结束思考过程并开始回复
        is_answering = False   # 判断是否结束思考过程并开始回复
        answer_content = ""
        for chunk in completion:
            if not chunk.choices:
                if print_detail:
                    # 最后一个chunk返回 usage 信息
                    print("\nUsage:")
                    print(chunk.usage)
                # end if
            else:
                delta = chunk.choices[0].delta
                # 打印思考过程 (reasoning_content 可能为非 None 的空字符串,需用真值判断)
                reasoning_content = getattr(delta, 'reasoning_content', None)
                if reasoning_content:
                    if print_detail:
                        if not is_thinking:
                            print("\n" + "=" * 20 + "thinking process" + "=" * 20 + "\n")
                            is_thinking = True
                        # end if

                        print(reasoning_content, end='', flush=True)
                    # end if
                # end if

                # 回答内容独立判断,避免与 reasoning_content 互斥导致丢失
                if delta.content:

                    answer_content += delta.content

                    # 打印回复内容
                    if print_detail:
                        if not is_answering:
                            print("\n\n" + "=" * 20 + "response content" + "=" * 20 + "\n")
                            is_answering = True
                        # end if

                        print(delta.content, end='', flush=True)
                    # end if
                # end if
            # end if
        # end for
        print()

        cost_time = (time.time() - t) * 1000
        logger.info(f"Response processing completed in {cost_time:.2f} ms")

        return answer_content
    # end def get_response

    @staticmethod
    def _get_data_url(bgr_img: np.ndarray) -> str:
        """
        将 BGR 图像转换为 Data URL 格式

        Args:
            bgr_img (np.ndarray): 输入的BGR图像,格式为 CV_8UC3

        Returns:
            str: 转换后的 Data URL 字符串
        """
        # 将 BGR 图像编码为 JPEG 格式的字节流
        success, encoded_image = cv2.imencode('.jpg', bgr_img)
        if not success:
            raise ValueError("图像编码失败")
        # end if

        # 获取MIME类型
        mime_type = "image/jpeg"

        # 将字节流编码为Base64字符串
        b64_encoded = base64.b64encode(encoded_image.tobytes()).decode('utf-8')

        # 构造Data URL
        data_url = f"data:{mime_type};base64,{b64_encoded}"
        return data_url
    # end def _get_data_url

    @staticmethod
    def extract_json_payload(text: str) -> dict:
        """从模型返回文本中提取 JSON 文本,兼容 ```json ... ``` 包裹格式。"""
        candidate = text.strip()
        fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL | re.IGNORECASE)
        if fence_match:
            candidate = fence_match.group(1).strip()
        # end if

        # 先尝试整体解析
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        # end try

        # 再尝试在文本中定位第一个可解码 JSON 对象/数组
        decoder = json.JSONDecoder()
        for i, ch in enumerate(candidate):
            if ch in "[{":
                try:
                    obj, _ = decoder.raw_decode(candidate[i:])
                    return obj
                except json.JSONDecodeError:
                    continue
                # end try
            # end if
        # end for

        raise ValueError("Failed to extract valid JSON from the response")
    # end def extract_json_payload

    @staticmethod
    def extract_detect_result(text: str,
                              img_size: list[int]) -> list[dict]:
        """从模型返回文本中提取检测结果,并剔除掉掩码框内的检测结果"""

        parsed_json = QwenWrapper.extract_json_payload(text)

        img_h, img_w = img_size

        result_list = []
        for item in parsed_json:
            label = item.get("label", None)
            raw_bbox = item.get("bbox_2d", None)
            if label is None or raw_bbox is None:
                continue
            # end if

            raw_x1, raw_y1, raw_x2, raw_y2 = raw_bbox
            x1 = int(raw_x1 * img_w / QWEN_IMAGE_INPUT_SIZE)
            y1 = int(raw_y1 * img_h / QWEN_IMAGE_INPUT_SIZE)
            x2 = int(raw_x2 * img_w / QWEN_IMAGE_INPUT_SIZE)
            y2 = int(raw_y2 * img_h / QWEN_IMAGE_INPUT_SIZE)
            box = [x1, y1, x2, y2]

            result_list.append({
                "label": label,
                "box": box
            })
        return result_list
    # end def extract_detect_result
# end class QwenWrapper


######################################################## 主函数 ########################################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 Qwen 模型进行目标检测")
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.environ.get("QWEN_API_KEY", ""),
        help="Qwen API 密钥,未提供时读取环境变量 QWEN_API_KEY",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=os.environ.get(
            "QWEN_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        help="Qwen API 基础 URL",
    )
    parser.add_argument(
        "--qwen_model",
        type=str,
        default=os.environ.get("QWEN_MODEL", "qwen3.6-plus"),
        help="模型名称,默认为 qwen3.6-plus",
    )

    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="待检测图像路径",
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        default="",
        help="检测结果保存路径,留空则不保存",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=0,
        help="是否使用 OpenCV 窗口显示检测结果 (0/1)",
    )
    args = parser.parse_args()

    if not args.api_key:
        parser.error("请通过 --api_key 或环境变量 QWEN_API_KEY 提供 API 密钥")

    return args
# end def parse_args


def main() -> None:
    args = parse_args()

    # 读取本地图片
    bgr_img = cv2.imread(args.image_path, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise FileNotFoundError(f"Failed to read image: {args.image_path}")
    # end if

    text_prompt = "please provide the labels and locations of the objects in the image, " \
        "using bounding boxes in the format (x1, y1, x2, y2)"

    qwen_wrapper = QwenWrapper(api_key=args.api_key,
                               base_url=args.base_url,
                               model=args.qwen_model)

    response_text = qwen_wrapper.get_response(bgr_img=bgr_img, text=text_prompt)

    # print(f"model response: \n{response_text}")

    # # 解析模型返回的文本,提取标签和位置信息
    # parsed_json = QwenWrapper.extract_json_payload(response_text)
    # print(f"parsed json: \n{json.dumps(parsed_json, indent=4)}")

    # 提取检测结果
    detect_result_list = QwenWrapper.extract_detect_result(text=response_text,
                                                           img_size=[bgr_img.shape[0], bgr_img.shape[1]])

    # 绘制边界框
    for item in detect_result_list:
        label = item.get("label", "unknown")
        box = item.get("box", [0, 0, 0, 0])
        x1, y1, x2, y2 = box
        cv2.rectangle(bgr_img, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(bgr_img, label, ((x1 + x2) // 2 - 10, (y1 + y2) // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 0), 1)
    # end for

    if args.save_dir:
        # 保存结果图像
        save_img_path = args.save_dir + "/qwen_det.png"
        success = cv2.imwrite(save_img_path, bgr_img)
        if not success:
            raise IOError(f"Failed to save result image: {save_img_path}")
        # end if
        logger.info(f"Result image saved to: {save_img_path}")

        # 保存检测结果 JSON 文件
        json_save_path = args.save_dir + "/qwen_det.json"
        with open(json_save_path, 'w') as f:
            json.dump(detect_result_list, f, indent=4)
        logger.info(f"Detection results saved to: {json_save_path}")
    # end if

    # 显示结果图像
    if args.show > 0:
        cv2.imshow("result", bgr_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    # end if
# end def main


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
                        datefmt='%m-%d %H:%M:%S',
                        force=True)
    main()
# end if
