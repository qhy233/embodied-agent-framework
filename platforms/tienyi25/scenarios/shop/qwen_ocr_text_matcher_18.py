#!/usr/bin/env python3
"""Task18：将PP-OCR文字交给机内Qwen做商品匹配，并按官方商品名校正ID。"""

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

QWEN_OCR_SYSTEM_PROMPT = """你是商超购物小票商品匹配器。
根据用户提供的图片、PP-OCR文字和允许商品ID表，找出小票上实际出现的商品。

必须遵守：
1. 只能使用“允许商品ID表”中的ID和官方名称。禁止创造表外ID。
2. 每个返回的ID必须对应你实际看到或读到的官方商品名；禁止把“三色藜麦”之类名称填到错误ID上。
3. 日期、时间、小票号、数量、价格、规格、票头、页脚、“谢谢惠顾/欢迎下次光临”等噪声必须忽略。
4. “瓶装、罐装、袋装”等通用包装词不能单独决定商品。
5. 证据不足时可以返回0个或1个商品，绝对不要为了凑满两个而猜测。
6. 能确定品牌但看不清口味时，只有该品牌在允许表中只剩一个合理候选才可选择；否则宁可少返回。
7. 同系列不同口味互斥组内最多返回1个ID。
8. 只输出一个严格JSON对象，不要Markdown。字段只能是ids、names、reason：
   - ids：0～2个字符串ID
   - names：与ids等长，必须填写允许表中的官方商品名
   - reason：与ids等长，说明图片或OCR中的具体证据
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


def normalize_product_name(value: str) -> str:
    folded = str(value).translate(
        str.maketrans(
            {
                "計": "汁",
                "计": "汁",
                "奧": "奥",
                "澳": "奥",
                "橘": "桔",
            }
        )
    )
    folded = folded.replace("冰淇淋", "冰激凌")
    folded = re.sub(r"^\d+[\.、:：)\s]+", "", folded.strip())
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", folded).lower()


def names_compatible(claimed: str, official: str) -> bool:
    left = normalize_product_name(claimed)
    right = normalize_product_name(official)
    if len(left) < 2 or len(right) < 2:
        return False
    return left == right or left in right or right in left


def longest_common_substring(left: str, right: str) -> int:
    if not left or not right:
        return 0
    best = 0
    for i, _ in enumerate(left):
        for length in range(len(left) - i, best, -1):
            piece = left[i : i + length]
            if piece and piece in right:
                best = length
                break
    return best


OCR_NAME_ALIASES = {
    "北冰洋": "1",
    "北冰洋桔汁": "1",
    "nfc桔汁": "1",
    "nfc": "1",
    "金锣": "49",
    "健食力": "49",
    "健食力低脂香肠": "49",
    "金锣健食力低脂香肠": "49",
}


def _pick_family_id(
    product_ids: Iterable[str],
    product_names: Mapping[str, str],
    context: str,
    default_id: str | None = None,
) -> str:
    candidates = [str(product_id) for product_id in product_ids if str(product_id) in product_names]
    ctx = normalize_product_name(context)
    return max(
        candidates,
        key=lambda product_id: (
            longest_common_substring(
                ctx, normalize_product_name(product_names[product_id])
            ),
            1 if default_id and product_id == default_id else 0,
            -int(product_id) if product_id.isdigit() else 0,
        ),
    )


def lookup_product_id_by_name(
    claimed: str,
    product_names: Mapping[str, str],
    family_by_id: Mapping[str, int] | None = None,
    context: str = "",
) -> str | None:
    needle = normalize_product_name(claimed)
    if len(needle) < 2:
        return None
    ctx = context or claimed
    if "北冰洋" in needle:
        return "1"
    if "金锣" in needle or "健食力" in needle:
        return "49"
    if "乐事" in needle or "lays" in needle:
        lays = [str(item) for item in range(21, 26) if str(item) in product_names]
        if lays:
            return _pick_family_id(lays, product_names, ctx, default_id="22")
    alias = OCR_NAME_ALIASES.get(needle)
    if alias:
        return alias
    exact = [
        product_id
        for product_id, official in product_names.items()
        if normalize_product_name(official) == needle
    ]
    if len(exact) == 1:
        return exact[0]
    scored: list[tuple[int, str]] = []
    for product_id, official in product_names.items():
        overlap = longest_common_substring(needle, normalize_product_name(official))
        if overlap >= 3:
            scored.append((overlap, product_id))
    if not scored:
        return None
    best = max(item[0] for item in scored)
    tops = [product_id for overlap, product_id in scored if overlap == best]
    if len(tops) == 1:
        return tops[0]
    families = {None if family_by_id is None else family_by_id.get(product_id) for product_id in tops}
    if family_by_id is not None and len(families) == 1 and None not in families:
        return _pick_family_id(tops, product_names, ctx, default_id=tops[0])
    return None


def ocr_match_texts_to_ids(
    texts: Iterable[str],
    product_names: Mapping[str, str],
    family_by_id: Mapping[str, int] | None = None,
) -> list[str]:
    """把PP-OCR近义词/错字行直接落到官方商品ID，不依赖Qwen。"""

    values = [str(item) for item in texts]
    blob = " ".join(values)
    resolved: list[str] = []
    seen: set[str] = set()
    for raw in values:
        product_id = lookup_product_id_by_name(
            str(raw), product_names, family_by_id, context=blob
        )
        if not product_id or product_id in seen or product_id not in product_names:
            continue
        family = None if family_by_id is None else family_by_id.get(product_id)
        if family is not None and any(
            family_by_id.get(existing) == family for existing in resolved
        ):
            continue
        seen.add(product_id)
        resolved.append(product_id)
        if len(resolved) >= 2:
            break
    return resolved


def extract_claimed_names(parsed: Mapping[str, Any]) -> list[str]:
    raw_names = parsed.get("names")
    if isinstance(raw_names, list):
        names = [str(value).strip() for value in raw_names if str(value).strip()]
        if names:
            return names
    parts: list[str] = []
    reason = parsed.get("reason")
    if isinstance(reason, list):
        parts.extend(str(item) for item in reason)
    elif reason:
        parts.append(str(reason))
    blob = " ".join(parts)
    return [
        item.strip()
        for item in re.findall(r"[“\"「]([^”\"」]{2,24})[”\"」]", blob)
        if item.strip()
    ]


def resolve_qwen_product_ids(
    parsed: Mapping[str, Any],
    product_names: Mapping[str, str],
    family_by_id: Mapping[str, int],
) -> list[str]:
    raw_ids = parsed.get("ids")
    if not isinstance(raw_ids, list):
        raise QwenTextMatchError("Qwen输出缺少ids数组")
    claimed_names: list[str] = []
    for name in extract_claimed_names(parsed):
        if name not in claimed_names:
            claimed_names.append(name)

    resolved: list[str] = []
    seen: set[str] = set()

    def append_id(product_id: str) -> None:
        if product_id not in product_names or product_id in seen:
            return
        family = family_by_id.get(product_id)
        if family is not None and any(
            family_by_id.get(existing) == family for existing in resolved
        ):
            return
        seen.add(product_id)
        resolved.append(product_id)

    claimed_blob = " ".join(claimed_names)
    for claimed in claimed_names:
        remapped = lookup_product_id_by_name(
            claimed, product_names, family_by_id, context=claimed_blob
        )
        if remapped:
            append_id(remapped)
    if not resolved:
        for raw_id in raw_ids:
            product_id = str(raw_id).strip()
            official = product_names.get(product_id, "")
            if official and any(names_compatible(claimed, official) for claimed in claimed_names):
                append_id(product_id)
    if not resolved:
        raise QwenTextMatchError("Qwen没有返回可落地到官方商品名的ID")
    return resolved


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
        product_ids = resolve_qwen_product_ids(
            parsed, self.product_names, self.family_by_id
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
            "resolved_ids": product_ids,
        }

    def match_images(
        self,
        image_paths: Iterable[Path],
        *,
        ocr_hints: Iterable[str] = (),
        candidate_ids: Iterable[str] = (),
    ) -> dict[str, Any]:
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
        allowed_table = self.product_names
        content.append(
            {
                "type": "text",
                "text": (
                    "下面是同一张购物小票中文字更完整的代表图。"
                    "请综合图片和PP-OCR提示匹配商品。证据不够就少返回，不要猜。"
                    "\nPP-OCR有效文字："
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
没有足够商品名证据时返回空ids，禁止为了凑两个结果而猜测。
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
