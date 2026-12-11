"""Whitelist-only multi-frame matching against the deployed product ID table."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

# 票头、字段名和页脚噪声：任一词出现在OCR行中，该整行不参与商品匹配。
# 初始化时只启用“没有出现在任何商品名称里”的词，避免未来商品表新增同名商品
# 时被静态过滤表误伤。
IGNORE_LINE_TERMS = (
    "商超购物小票",
    "购物小票",
    "日期",
    "时间",
    "小票号",
    "商品名称",
    "数量",
    "规格",
    "谢谢惠顾",
    "欢迎下次光临",
)

# 这些词只能描述包装/规格，不能单独证明是哪一种商品。比如OCR只读到“瓶装”
# 时，7喜、美年达、百事可乐都会得到虚假高分。这里整行丢弃，也不与相邻行拼接。
GENERIC_SPEC_TERMS = frozenset(
    {
        "瓶装",
        "罐装",
        "盒装",
        "袋装",
        "桶装",
        "散装",
        "规格",
        "数量",
    }
)

# 小票可能只打印商品大类。它们可以从混合行中删除，但不能单独作为证据。
# 例如“康师傅方便面”删去“方便面”后，与相邻“老坛”组合为“康师傅老坛”，
# 能唯一指向老坛酸菜口味；若只剩“方便面”则整行丢弃。
GENERIC_CATEGORY_TERMS = ("方便面",)

# Small, explicit OCR equivalence groups. They normalize common phonetic/visual
# substitutions without inventing product names outside the whitelist.
OCR_EQUIVALENCE_GROUPS = (
    "激淇其",
    "便万使",
    # 第一个字符是规范字：常见误识别字映射为“师”，不能把“师”映射成“康”。
    "师原摩廉顺服",
    "菜采票蛋肥胆配",
    "肉闪同午",
    "味昧",
)
OCR_EQUIVALENCE = {
    character: group[0]
    for group in OCR_EQUIVALENCE_GROUPS
    for character in group
}


def normalize(text: str) -> str:
    text = re.sub(r"^\s*\d+\s*[.、:：)]\s*", "", text)
    value = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", text).lower()
    return "".join(OCR_EQUIVALENCE.get(character, character) for character in value)


class ReceiptProductMatcher:
    def __init__(self, catalog_path: str | Path) -> None:
        data = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("商品白名单必须是ID到名称的JSON对象")
        self.catalog = {str(key): str(value) for key, value in data.items()}
        self.normalized_catalog = {
            product_id: normalize(name) for product_id, name in self.catalog.items()
        }
        catalog_text = "\n".join(self.catalog.values())
        self.ignore_line_terms = tuple(
            term for term in IGNORE_LINE_TERMS if term not in catalog_text
        )

    def _is_catalog_text_exception(self, value: str) -> bool:
        """仅白名单商品自身的数字/拉丁字母可绕过噪声过滤。"""

        return any(
            value == product
            or (len(value) >= 2 and value in product)
            or (len(product) >= 2 and product in value)
            for product in self.normalized_catalog.values()
        )

    def _clean_line(self, raw: str) -> str | None:
        if not raw or any(term in raw for term in self.ignore_line_terms):
            return None
        # 去掉“1.”、“2、”等商品列表序号，再判断剩余文本中的数字。
        without_list_number = re.sub(r"^\s*\d+\s*[.、:：)]\s*", "", raw)
        value = normalize(without_list_number)
        for generic in GENERIC_CATEGORY_TERMS:
            if generic in value:
                value = value.replace(generic, "")
        if len(value) < 2:
            return None
        if value in GENERIC_SPEC_TERMS:
            return None
        # 纯数字、日期、时间、数量等全部忽略；7喜只有在白名单中才获得例外。
        if any(character.isdigit() for character in value):
            if not self._is_catalog_text_exception(value):
                return None
        # 日文假名、韩文等非白名单语言噪声不应参与相似度计算。
        if re.search(r"[\u3040-\u30ff\uac00-\ud7af]", raw):
            return None
        # 拉丁字母也只允许来自白名单商品（例如AD钙奶）；随机w、X、二ESE整行过滤。
        if re.search(r"[A-Za-z]", raw):
            if not self._is_catalog_text_exception(value):
                return None
        return value

    @staticmethod
    def _line_similarity(line: str, product: str) -> float:
        if len(line) < 2:
            return 0.0
        if line == product:
            return 1.0
        if line in product:
            # A short generic specification such as “瓶装” is weak evidence by itself.
            return min(0.96, 0.42 + 0.50 * len(line) / max(len(product), 1))
        if product in line:
            return min(0.97, 0.78 + 0.19 * len(product) / max(len(line), 1))
        sequence = SequenceMatcher(None, line, product).ratio()
        # Character coverage is robust when one/two glyphs are wrong or omitted.
        line_counts = {character: line.count(character) for character in set(line)}
        product_counts = {
            character: product.count(character) for character in set(product)
        }
        overlap = sum(
            min(line_counts.get(character, 0), product_counts.get(character, 0))
            for character in set(line_counts) | set(product_counts)
        )
        coverage = overlap / max(len(line), len(product), 1)
        return max(sequence, 0.72 * sequence + 0.28 * coverage)

    def match_frame(self, lines: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[tuple[str, float, str]] = []
        for record in lines:
            raw = str(record.get("text", "")).strip()
            value = self._clean_line(raw)
            if value is not None:
                cleaned.append((value, float(record.get("score", 0.0)), raw))
        observations = list(cleaned)
        # PaddleOCR often returns product name and package/specification as adjacent rows.
        # Match both concatenation orders because receipt layouts may be name-first or spec-first.
        for index in range(len(cleaned) - 1):
            first, second = cleaned[index], cleaned[index + 1]
            confidence = min(first[1], second[1])
            observations.extend(
                (
                    (first[0] + second[0], confidence, first[2] + " + " + second[2]),
                    (second[0] + first[0], confidence, second[2] + " + " + first[2]),
                )
            )
        candidates: list[dict[str, Any]] = []
        for product_id, name in self.catalog.items():
            target = self.normalized_catalog[product_id]
            evidence = sorted(
                [
                    (
                        self._line_similarity(value, target) * confidence,
                        raw,
                        confidence,
                    )
                    for value, confidence, raw in observations
                ]
                , reverse=True
            )
            best = evidence[0] if evidence else (0.0, "", 0.0)
            # A second matching line (often the package/spec) may disambiguate a brand.
            bonus = sum(score for score, _, _ in evidence[1:3] if score >= 0.55) * 0.12
            score = min(1.0, best[0] + bonus)
            if score >= 0.55:
                candidates.append({
                    "type": product_id,
                    "name": name,
                    "confidence": score,
                    "evidence": best[1],
                    "ocr_confidence": best[2],
                })
        return sorted(candidates, key=lambda item: item["confidence"], reverse=True)

    def aggregate(self, frames: Iterable[Iterable[Mapping[str, Any]]]) -> list[dict[str, Any]]:
        votes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        frame_list = list(frames)
        for lines in frame_list:
            # Keep enough candidates for repeated-brand variants; restricting to four
            # made lower-ranked but consistently repeated fuzzy matches disappear.
            for candidate in self.match_frame(lines)[:12]:
                votes[candidate["type"]].append(candidate)
        ranked: list[dict[str, Any]] = []
        for product_id, records in votes.items():
            best = max(records, key=lambda item: item["confidence"])
            scores = sorted(
                (float(record["confidence"]) for record in records), reverse=True
            )
            # Do not let a single lucky frame decide the product. Average up to the
            # five strongest independent frames, then reward repeatability separately.
            consensus_confidence = sum(scores[:5]) / min(5, len(scores))
            hit_ratio = len(records) / max(1, len(frame_list))
            ranked.append({
                **best,
                "best_frame_confidence": best["confidence"],
                "confidence": consensus_confidence,
                "frame_hits": len(records),
                "frame_hit_ratio": hit_ratio,
                "aggregate_score": min(
                    1.0, consensus_confidence * 0.85 + hit_ratio * 0.15
                ),
            })
        ranked.sort(key=lambda item: item["aggregate_score"], reverse=True)
        # If several IDs are supported by exactly the same short OCR evidence with
        # nearly equal scores, the receipt has not supplied enough information to pick
        # a flavour/variant. Mark every tied candidate instead of depending on JSON order.
        for candidate in ranked:
            peers = [
                other
                for other in ranked
                if other["type"] != candidate["type"]
                and normalize(str(other.get("evidence", "")))
                == normalize(str(candidate.get("evidence", "")))
                and abs(
                    float(other["confidence"]) - float(candidate["confidence"])
                ) <= 0.03
            ]
            candidate["ambiguous"] = bool(peers)
            if peers:
                candidate["ambiguous_with"] = [other["type"] for other in peers]
                # 小票只给出品牌、没有具体口味时仍需执行抓取。为同证据同分组
                # 选择稳定代表：综合分最高优先，完全同分时商品ID数字较小优先。
                tied_group = [candidate, *peers]
                representative = min(
                    tied_group,
                    key=lambda item: (
                        -float(item.get("aggregate_score", 0.0)),
                        int(item["type"]) if str(item["type"]).isdigit() else 10**9,
                        str(item["type"]),
                    ),
                )
                candidate["fallback_preferred"] = (
                    candidate["type"] == representative["type"]
                )
                candidate["fallback_reason"] = "口味/规格缺失，选择同品牌最高置信度代表"
            else:
                candidate["fallback_preferred"] = False
        return ranked
