#!/usr/bin/env python3
"""Task13：将PP-OCR多帧文字交给机内Qwen做商品白名单匹配。"""

from __future__ import annotations

import json
import base64
import mimetypes
from pathlib import Path
import re
from typing import Any, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_QWEN_URL = "http://127.0.0.1:8001/v1/chat/completions"
DEFAULT_QWEN_MODEL = "Qwen3-VL-4B-Instruct"
DEFAULT_TIMEOUT_SECONDS = 60.0

# 固定业务规则放在 system 消息中；每次识别的图片、OCR文字和商品表放在 user 消息中。
# 提示词中故意不出现任何真实商品ID，避免模型在证据不足时被示例ID锚定。
QWEN_OCR_SYSTEM_PROMPT = """你是商超购物小票商品匹配器。
你的唯一任务是根据用户提供的图片、PP-OCR文字和允许商品ID表，选出小票中的2种不同商品。

必须遵守：
1. 只能返回本次用户消息“允许商品ID表”中存在的ID，禁止创造、猜写或返回表外ID。
2. 商品名称、品牌、系列、口味等文字是主要证据；日期、时间、小票号、数量、价格、规格、票头、页脚、谢谢惠顾及其他语言噪声应忽略。
3. “瓶装、罐装、袋装”等通用包装词不能单独决定商品。
4. PP-OCR可能有错字、形近字、漏字和重复；应结合图片与多帧文字判断，清晰可见的品牌和口味证据优先。
5. 若能确定品牌但看不清口味，仍须从该品牌的允许候选中选择证据最强的一项，不能返回空。
6. 必须返回恰好2个不同ID。reason数组也必须有2项，并分别说明实际使用的图片或OCR文字证据；不得虚构图片中不存在的品牌或口味。
7. 用户会提供“同系列不同口味互斥组”。同一互斥组内最多只能返回1个ID；两个结果必须来自两个不同系列，防止同品牌不同口味挤掉另一种商品。
8. 只输出一个严格JSON对象，不要Markdown代码块、前后说明或额外字段。JSON对象只能包含ids和reason；ids是两个字符串ID，reason是两个简短字符串。
"""


class QwenTextMatchError(RuntimeError):
    pass


def _extract_json_object(content: str) -> dict[str, Any]:
    text = str(content).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.I)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise QwenTextMatchError("Qwen回复中没有JSON对象")
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise QwenTextMatchError(f"Qwen回复不是合法JSON：{exc}") from exc
    if not isinstance(payload, dict):
        raise QwenTextMatchError("Qwen回复顶层必须是JSON对象")
    return payload


class QwenOcrTextMatcher:
    def __init__(
        self,
        product_names: Mapping[str, str],
        *,
        api_url: str = DEFAULT_QWEN_URL,
        model: str = DEFAULT_QWEN_MODEL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        mutually_exclusive_groups: Iterable[Iterable[str]] = (),
    ) -> None:
        self.product_names = {str(key): str(value) for key, value in product_names.items()}
        self.mutually_exclusive_groups: list[tuple[str, ...]] = []
        self.family_by_id: dict[str, int] = {}
        for family_index, raw_group in enumerate(mutually_exclusive_groups, 1):
            group = tuple(dict.fromkeys(str(value) for value in raw_group))
            if len(group) < 2:
                raise ValueError(f"商品互斥系列第{family_index}组至少需要2个ID")
            unknown = [value for value in group if value not in self.product_names]
            if unknown:
                raise ValueError(
                    f"商品互斥系列第{family_index}组包含表外ID：{unknown}"
                )
            overlap = [value for value in group if value in self.family_by_id]
            if overlap:
                raise ValueError(f"商品ID重复出现在多个互斥系列：{overlap}")
            normalized_index = len(self.mutually_exclusive_groups)
            self.mutually_exclusive_groups.append(group)
            for product_id in group:
                self.family_by_id[product_id] = normalized_index
        self.api_url = str(api_url)
        self.model = str(model)
        self.timeout = float(timeout)
        self.last_raw_output = ""

    def health(self) -> dict[str, Any]:
        models_url = self.api_url.rsplit("/chat/completions", 1)[0] + "/models"
        try:
            with urlopen(Request(models_url), timeout=min(self.timeout, 10.0)) as response:
                return json.loads(response.read().decode("utf-8"))
        except (OSError, HTTPError, URLError, json.JSONDecodeError) as exc:
            raise QwenTextMatchError(f"机内Qwen服务不可用：{models_url}：{exc}") from exc

    def _request(self, content: Any) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": QWEN_OCR_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "max_tokens": 256,
            "temperature": 0,
        }
        request = Request(
            self.api_url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            message = payload["choices"][0]["message"]["content"]
        except (OSError, HTTPError, URLError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise QwenTextMatchError(f"机内Qwen匹配请求失败：{exc}") from exc
        self.last_raw_output = str(message)
        parsed = _extract_json_object(self.last_raw_output)
        ids = parsed.get("ids")
        if not isinstance(ids, list):
            raise QwenTextMatchError("Qwen输出缺少ids数组")
        product_ids = [str(value).strip() for value in ids]
        if len(product_ids) != 2 or product_ids[0] == product_ids[1]:
            raise QwenTextMatchError(f"Qwen必须返回2个不同商品ID，当前={product_ids}")
        unknown = [value for value in product_ids if value not in self.product_names]
        if unknown:
            raise QwenTextMatchError("Qwen返回商品表外ID：" + "、".join(unknown))
        first_family = self.family_by_id.get(product_ids[0])
        second_family = self.family_by_id.get(product_ids[1])
        if first_family is not None and first_family == second_family:
            names = [self.product_names[value] for value in product_ids]
            raise QwenTextMatchError(
                f"Qwen返回了同系列不同口味，必须保留一个并选择另一种商品："
                f"{product_ids}={names}"
            )
        return {
            "status": "success",
            "error": None,
            "result": [
                {"type": product_id, "name": self.product_names[product_id]}
                for product_id in product_ids
            ],
            "reason": parsed.get("reason", []),
            "qwen_raw": self.last_raw_output,
        }

    def match_images(
        self,
        image_paths: Iterable[Path],
        *,
        ocr_hints: Iterable[str] = (),
        candidate_ids: Iterable[str] = (),
    ) -> dict[str, Any]:
        """把每个九点位置的一张本地代表图直接交给本机Qwen-VL。"""

        paths = [Path(path).expanduser().resolve() for path in image_paths]
        if not paths or any(not path.is_file() for path in paths):
            raise QwenTextMatchError("local-image没有有效本地图片")
        content: list[dict[str, Any]] = []
        for path in paths:
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
            )
        hints = [str(value).strip() for value in ocr_hints if str(value).strip()]
        shortlist = {
            str(product_id): self.product_names[str(product_id)]
            for product_id in candidate_ids
            if str(product_id) in self.product_names
        }
        # OCR候选只作为证据，不能取代完整白名单。否则OCR只命中一个候选时，
        # 提示词又要求返回两个不同ID，会形成不可能满足的约束。
        allowed_table = self.product_names
        content.append(
            {
                "type": "text",
                "text": (
                    "下面是一张或多张同一购物小票的图片。请综合图片和PP-OCR提示完成匹配。"
                    "\nPP-OCR文字提示："
                    + json.dumps(hints, ensure_ascii=False, separators=(",", ":"))
                    + "\nPP-OCR候选提示（仅作参考，可能不完整或有误）："
                    + json.dumps(shortlist, ensure_ascii=False, separators=(",", ":"))
                    + "\n同系列不同口味互斥组（每组最多选1个ID）："
                    + json.dumps(
                        self.mutually_exclusive_groups,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n允许商品ID表："
                    + json.dumps(allowed_table, ensure_ascii=False, separators=(",", ":"))
                ),
            }
        )
        result = self._request(content)
        result["image_paths"] = [str(path) for path in paths]
        result["ocr_hints"] = hints
        result["candidate_ids"] = list(shortlist)
        return result

    def match(self, frames: Iterable[Iterable[Mapping[str, Any]]]) -> dict[str, Any]:
        observations: list[dict[str, Any]] = []
        for frame_index, frame in enumerate(frames, 1):
            texts = [
                {
                    "text": str(item.get("text", "")).strip(),
                    "ocr_confidence": round(float(item.get("score", 0.0)), 4),
                }
                for item in frame
                if str(item.get("text", "")).strip()
            ]
            if texts:
                observations.append({"frame": frame_index, "lines": texts})
        prompt = f"""请综合下面同一张购物小票在多个位置、多个帧的PP-OCR结果完成匹配。
即使PP-OCR结果为空，也必须按允许商品ID表返回两个不同ID；此时reason应明确写“PP-OCR无有效文字”。
允许商品ID表：
{json.dumps(self.product_names, ensure_ascii=False, separators=(",", ":"))}

同系列不同口味互斥组（每组最多选1个ID）：
{json.dumps(self.mutually_exclusive_groups, ensure_ascii=False, separators=(",", ":"))}

全部PP-OCR结果：
{json.dumps(observations, ensure_ascii=False, separators=(",", ":"))}
"""
        result = self._request(prompt)
        result["ocr_observations"] = observations
        return result

