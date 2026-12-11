#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
商超导航图：四级分层重建 + 严格自检版

目标结构
--------
1) start_point <-> prepare_4
2) prepare_4 <-> f1/f2/f3/f4_prepare
3) f1/f2/f3/f4_prepare 两两直连
4) fN_prepare <-> 本货架所有标准 p_ID
5) 同一货架所有标准 p_ID 两两直连
6) 标准 g_ID 只连接自己的 p_ID（叶子节点）
7) OCR/投放支路：
   start_point <-> prepare_ocr <-> prepare_put <-> put
   prepare_put <-> prepare_4

安全原则
--------
- 不创建任何新导航点，只重建已有点之间的 connections。
- 商品货架归属必须与 live shop_runtime.py 的 PRODUCT_IDS_BY_SHELF 一致。
- 标准 p_ID / g_ID 只按“相同商品 ID”配对，不猜名字。
- 缺 p 或缺 g 的不完整商品不参与新图重建，原有连接尽量原样保留；以后补点后重新建图即可。
- 对旧图中已有的 p_ID -> fN_prepare 关系做交叉校验；发现与商品货架归属冲突则拒绝写入。
- 对 p 点和对应货架 f 点做坐标带宽校验，防止明显串货架。
- 对 p_ID -> g_ID 距离做异常检查。
- 新图生成后验证：
    * 每个标准 g_ID 度数必须为 1，且唯一邻居必须是自己的 p_ID；
    * 所有已有 p_ID 必须连接正确 fN_prepare；
    * 四个 f_prepare 必须直接两两相连；
    * put 不得直接连接任何 f_prepare；
    * 所有 start -> p/g 都必须连通；
    * 同货架 g_i -> p_j 最短路径必须以 g_i -> p_i 开始；
    * 不同货架 g_i -> p_j 最短路径必须以 g_i -> p_i 开始，
      且不会通过 prepare_4 作为 f->f 的强制中转。

默认只审计/预览，不修改文件。
只有 --apply 且“硬错误=0”时才备份并写入 scene_shop.json。
"""

from __future__ import annotations

import argparse
import ast
import heapq
import json
import math
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


DEFAULT_SCENE = Path("/home/robot/shop-new/navigation/scenes/shop/scene_shop.json")
DEFAULT_RUNTIME = Path("/home/robot/shop-new/shop_runtime.py")

# 兜底值；启动时会静态读取 live shop_runtime.py 并要求完全一致。
SHELF_PRODUCT_IDS: dict[int, tuple[str, ...]] = {
    1: tuple(str(i) for i in range(1, 36)),
    2: tuple(str(i) for i in range(36, 67)),
    3: tuple(str(i) for i in range(67, 90)),
    4: tuple(str(i) for i in range(90, 108)),
}

HIGH_LEVEL_REQUIRED = (
    "start_point",
    "prepare_4",
    "prepare_put",
    "put",
    "f1_prepare",
    "f2_prepare",
    "f3_prepare",
    "f4_prepare",
)

P_RE = re.compile(r"^p_(\d+)$")
G_RE = re.compile(r"^g_(\d+)$")
AUX_RE = re.compile(r"^[pg]_(\d+)_.*$")

# 由用户当前打印出的坐标可见，各货架 p 点相对各自 f 的 y 偏差约 <= 0.23 m。
# 0.40 m 只用于抓“明显串货架”的错误，不用于证明通道无遮挡。
MAX_P_TO_SHELF_Y_DELTA_M = 0.40

# 用户明确说明 g 是“从 p 再向前一点”的近距离点。
WARN_P_G_DISTANCE_M = 0.60
ERROR_P_G_DISTANCE_M = 1.00

# 四个 f 当前 x 约 0.68~0.80，属于同一主通道特征。
WARN_F_X_SPREAD_M = 0.30
ERROR_F_X_SPREAD_M = 0.60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="商超四级分层导航图：严格审计 + 重建")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--apply", action="store_true", help="审计通过后真正写入")
    return parser.parse_args()


def load_scene(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("scene JSON 顶层必须是对象")
    if not isinstance(data.get("robots"), list):
        raise ValueError("scene 缺少 robots 数组")
    if not isinstance(data.get("connections"), list):
        raise ValueError("scene 缺少 connections 数组")
    return data


def load_live_shelf_map(runtime_path: Path) -> dict[int, tuple[str, ...]]:
    """不 import 运行时模块，只用 AST 静态读取 PRODUCT_IDS_BY_SHELF。"""
    tree = ast.parse(runtime_path.read_text(encoding="utf-8"), filename=str(runtime_path))
    value_node = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "PRODUCT_IDS_BY_SHELF":
                value_node = node.value
                break
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PRODUCT_IDS_BY_SHELF":
                    value_node = node.value
                    break
    if value_node is None:
        raise RuntimeError("live shop_runtime.py 中找不到 PRODUCT_IDS_BY_SHELF")

    raw = ast.literal_eval(value_node)
    result: dict[int, tuple[str, ...]] = {}
    for shelf, ids in raw.items():
        result[int(shelf)] = tuple(str(x) for x in ids)
    return result


def edge_key(a: int, b: int) -> tuple[int, int]:
    if a == b:
        raise ValueError(f"不允许节点自己连接：{a}")
    return (a, b) if a < b else (b, a)


def distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))


def build_adj(edges: Iterable[tuple[int, int]]) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def shortest_path(
    start: int,
    target: int,
    by_id: dict[int, dict[str, Any]],
    adj: dict[int, set[int]],
) -> list[int] | None:
    q: list[tuple[float, int, int, list[int]]] = [(0.0, 0, start, [start])]
    best: dict[int, tuple[float, int]] = {start: (0.0, 0)}

    while q:
        dist_now, hops, u, path = heapq.heappop(q)
        if best.get(u) != (dist_now, hops):
            continue
        if u == target:
            return path
        for v in adj.get(u, ()):
            w = distance(by_id[u], by_id[v])
            candidate = (dist_now + w, hops + 1)
            if v not in best or candidate < best[v]:
                best[v] = candidate
                heapq.heappush(q, (candidate[0], candidate[1], v, path + [v]))
    return None


def product_to_shelf(values: dict[int, tuple[str, ...]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for shelf, ids in values.items():
        for product_id in ids:
            if product_id in result:
                raise RuntimeError(f"商品ID {product_id} 在货架映射中重复")
            result[product_id] = int(shelf)
    return result


def main() -> int:
    args = parse_args()
    scene_path = args.scene.expanduser().resolve()
    runtime_path = args.runtime.expanduser().resolve()

    errors: list[str] = []
    warnings: list[str] = []

    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if not runtime_path.is_file():
        raise FileNotFoundError(runtime_path)

    data = load_scene(scene_path)
    nodes = data["robots"]

    by_name: dict[str, dict[str, Any]] = {}
    by_id: dict[int, dict[str, Any]] = {}
    for node in nodes:
        try:
            name = str(node["name"])
            node_id = int(node["id"])
            float(node["x"])
            float(node["y"])
            if "angle" in node:
                float(node["angle"])
        except Exception as exc:
            errors.append(f"节点结构异常：{node!r}：{exc}")
            continue
        if name in by_name:
            errors.append(f"重复节点名：{name}")
        if node_id in by_id:
            errors.append(f"重复节点ID：{node_id}")
        by_name[name] = node
        by_id[node_id] = node

    # 1) live runtime 商品货架映射必须与脚本兜底值一致。
    try:
        live_shelf_map = load_live_shelf_map(runtime_path)
    except Exception as exc:
        errors.append(f"无法读取 live PRODUCT_IDS_BY_SHELF：{exc}")
        live_shelf_map = SHELF_PRODUCT_IDS

    if live_shelf_map != SHELF_PRODUCT_IDS:
        errors.append(
            "脚本中的 SHELF_PRODUCT_IDS 与 live shop_runtime.py 不一致；"
            "拒绝按旧映射重建。"
        )

    shelf_map = live_shelf_map
    product_shelf = product_to_shelf(shelf_map)
    expected_product_ids = set(product_shelf)

    # 2) 高层点名。
    missing_high = [name for name in HIGH_LEVEL_REQUIRED if name not in by_name]
    if missing_high:
        errors.append("缺少高层导航节点：" + "、".join(missing_high))
    has_prepare_ocr = "prepare_ocr" in by_name
    if not has_prepare_ocr:
        warnings.append("当前 scene 没有 prepare_ocr；不会建立 OCR 专用支路")

    # 3) 标准 p/g 和特殊辅助 p/g 分类。
    standard_p: dict[str, str] = {}
    standard_g: dict[str, str] = {}
    auxiliary_names: list[str] = []
    unknown_pg_names: list[str] = []

    for name in by_name:
        m = P_RE.match(name)
        if m:
            pid = m.group(1)
            if pid in expected_product_ids:
                standard_p[pid] = name
            else:
                unknown_pg_names.append(name)
            continue

        m = G_RE.match(name)
        if m:
            pid = m.group(1)
            if pid in expected_product_ids:
                standard_g[pid] = name
            else:
                unknown_pg_names.append(name)
            continue

        if name.startswith("p_") or name.startswith("g_"):
            m = AUX_RE.match(name)
            if m and m.group(1) in expected_product_ids:
                auxiliary_names.append(name)
            else:
                unknown_pg_names.append(name)

    if unknown_pg_names:
        errors.append(
            "发现无法安全归类的 p/g 节点：" + "、".join(sorted(unknown_pg_names))
        )

    missing_p = sorted(expected_product_ids - set(standard_p), key=int)
    missing_g = sorted(expected_product_ids - set(standard_g), key=int)
    missing_pair = sorted(
        {pid for pid in expected_product_ids if pid not in standard_p or pid not in standard_g},
        key=int,
    )
    complete_ids = set(standard_p) & set(standard_g)

    if missing_pair:
        warnings.append(
            f"107个默认商品中有{len(missing_pair)}个缺少完整 p_ID/g_ID 配对；"
            "这些商品本次不参与新图重建，保留其原有连接，补点后重新建图即可。"
        )

    # 原图 adjacency：用来交叉验证已有名字关系。
    old_edges: set[tuple[int, int]] = set()
    for conn in data["connections"]:
        try:
            a = int(conn["fromId"])
            b = int(conn["toId"])
        except Exception:
            errors.append(f"connection 结构异常：{conn!r}")
            continue
        if a not in by_id or b not in by_id:
            errors.append(f"connection 指向不存在节点：{a}<->{b}")
            continue
        old_edges.add(edge_key(a, b))

    old_adj = build_adj(old_edges)
    f_names = [f"f{i}_prepare" for i in range(1, 5)]
    f_ids = {name: int(by_name[name]["id"]) for name in f_names if name in by_name}

    # 4) 交叉验证旧图中 p -> f 的已有归属，防止按 ID 把点连到错误货架。
    for pid in sorted(complete_ids, key=int):
        p_name = standard_p[pid]
        p_id = int(by_name[p_name]["id"])
        expected_f = f"f{product_shelf[pid]}_prepare"
        old_f_neighbors = sorted(
            by_id[n]["name"]
            for n in old_adj.get(p_id, ())
            if by_id[n]["name"] in f_names
        )
        if old_f_neighbors and expected_f not in old_f_neighbors:
            errors.append(
                f"{p_name} 按商品ID应属于 {expected_f}，"
                f"但旧图已有 f 邻居={old_f_neighbors}"
            )
        elif len(old_f_neighbors) > 1:
            warnings.append(
                f"{p_name} 旧图同时连接多个 f={old_f_neighbors}；"
                f"新图只会归到 {expected_f}"
            )

        # 几何带宽校验：防止明显串到另一侧货架。
        if expected_f in by_name:
            dy = abs(float(by_name[p_name]["y"]) - float(by_name[expected_f]["y"]))
            if dy > MAX_P_TO_SHELF_Y_DELTA_M:
                errors.append(
                    f"{p_name} -> {expected_f} 的 |Δy|={dy:.3f}m，"
                    f"超过 {MAX_P_TO_SHELF_Y_DELTA_M:.2f}m；疑似货架归属/点名错误"
                )

    # 5) p_ID <-> g_ID 同 ID 严格配对 + 距离。
    pg_distances: list[tuple[float, str]] = []
    for pid in sorted(complete_ids, key=int):
        p_name, g_name = standard_p[pid], standard_g[pid]
        d = distance(by_name[p_name], by_name[g_name])
        pg_distances.append((d, pid))
        if d > ERROR_P_G_DISTANCE_M:
            errors.append(
                f"{p_name}<->{g_name} 距离={d:.3f}m > {ERROR_P_G_DISTANCE_M:.2f}m；"
                "用户定义上 g 应只是从 p 向前一点，疑似点名/坐标错误"
            )
        elif d > WARN_P_G_DISTANCE_M:
            warnings.append(
                f"{p_name}<->{g_name} 距离={d:.3f}m 偏大，请现场确认"
            )

        # 如果旧图里 g 直接连着别的标准 p，属于明显可疑。
        g_id = int(by_name[g_name]["id"])
        bad_old_p = []
        for n in old_adj.get(g_id, ()):
            neighbor_name = by_id[n]["name"]
            m = P_RE.match(neighbor_name)
            if m and m.group(1) != pid:
                bad_old_p.append(neighbor_name)
        if bad_old_p:
            errors.append(
                f"{g_name} 旧图直接连接了其他商品准备点 {sorted(bad_old_p)}"
            )

    # 6) f 点是否确实呈“同一主通道”几何特征。
    if all(name in by_name for name in f_names):
        f_xs = [float(by_name[name]["x"]) for name in f_names]
        f_x_spread = max(f_xs) - min(f_xs)
        if f_x_spread > ERROR_F_X_SPREAD_M:
            errors.append(
                f"四个 f_prepare 的 x 跨度={f_x_spread:.3f}m，"
                "不像同一条横向主通道，不应直接全互连"
            )
        elif f_x_spread > WARN_F_X_SPREAD_M:
            warnings.append(
                f"四个 f_prepare 的 x 跨度={f_x_spread:.3f}m，请确认直线路径无遮挡"
            )
    else:
        f_x_spread = float("nan")

    # ------------------------------------------------------------------
    # 构建新图
    # ------------------------------------------------------------------
    standard_names = set(HIGH_LEVEL_REQUIRED)
    if has_prepare_ocr:
        standard_names.add("prepare_ocr")

    # 只接管完整 p/g 配对；缺 p 或缺 g 的商品本次完全不动。
    for pid in complete_ids:
        standard_names.add(standard_p[pid])
        standard_names.add(standard_g[pid])

    standard_ids = {int(by_name[name]["id"]) for name in standard_names if name in by_name}

    # 缺 p 或缺 g 的标准商品点本次不参与重建，旧连接原样保留。
    incomplete_standard_names = set()
    for pid in missing_pair:
        if pid in standard_p:
            incomplete_standard_names.add(standard_p[pid])
        if pid in standard_g:
            incomplete_standard_names.add(standard_g[pid])
    incomplete_standard_ids = {
        int(by_name[name]["id"]) for name in incomplete_standard_names
    }

    # 特殊辅助点：只保留“明显属于本商品/本货架”的安全旧边，不允许它们跨区桥接。
    auxiliary_set = set(auxiliary_names)
    auxiliary_ids = {int(by_name[name]["id"]) for name in auxiliary_set}

    new_edges: set[tuple[int, int]] = set()
    preserved_aux_edges = 0
    preserved_other_edges = 0

    def aux_base(name: str) -> str | None:
        m = AUX_RE.match(name)
        return m.group(1) if m else None

    for a, b in old_edges:
        na, nb = by_id[a]["name"], by_id[b]["name"]

        # 不完整商品点本次“先不管”：凡涉及它们的旧边全部原样保留。
        if a in incomplete_standard_ids or b in incomplete_standard_ids:
            new_edges.add((a, b))
            preserved_other_edges += 1
            continue

        # 两端都完全不属于主图/辅助 p-g：原样保留。
        if (
            a not in standard_ids
            and b not in standard_ids
            and a not in auxiliary_ids
            and b not in auxiliary_ids
        ):
            new_edges.add((a, b))
            preserved_other_edges += 1
            continue

        # 辅助点相关边只保留安全子集：
        # 1) 辅助点 <-> 它所属商品的 f_prepare
        # 2) 同一个商品ID的辅助点 <-> 辅助点
        # 3) 辅助点 <-> 同商品标准 p/g
        if na in auxiliary_set or nb in auxiliary_set:
            aux_name = na if na in auxiliary_set else nb
            other_name = nb if na in auxiliary_set else na
            base = aux_base(aux_name)
            safe = False
            if base is not None:
                expected_f = f"f{product_shelf[base]}_prepare"
                if other_name == expected_f:
                    safe = True
                other_aux_base = aux_base(other_name)
                if other_aux_base == base:
                    safe = True
                if other_name in {f"p_{base}", f"g_{base}"}:
                    safe = True
            if safe:
                new_edges.add((a, b))
                preserved_aux_edges += 1
            else:
                warnings.append(f"删除辅助点可疑旧边：{na}<->{nb}")
            continue

        # 所有标准主图旧边都不保留，下面按规则重建。
        # 这一步正是消灭 put->f2->f1 等旧拓扑的关键。

    def add(name_a: str, name_b: str) -> None:
        if name_a not in by_name or name_b not in by_name:
            errors.append(f"建图请求使用不存在节点：{name_a}<->{name_b}")
            return
        new_edges.add(edge_key(int(by_name[name_a]["id"]), int(by_name[name_b]["id"])))

    # 高层
    add("start_point", "prepare_4")
    if has_prepare_ocr:
        add("start_point", "prepare_ocr")
        add("prepare_ocr", "prepare_put")
    add("prepare_put", "put")
    add("prepare_put", "prepare_4")

    # 四个 f：prepare_4 入口 + f<->f
    for f_name in f_names:
        add("prepare_4", f_name)
    for i in range(len(f_names)):
        for j in range(i + 1, len(f_names)):
            add(f_names[i], f_names[j])

    # 每个货架：f->p，同货架 p<->p，p->自己的g
    for shelf, product_ids in shelf_map.items():
        f_name = f"f{shelf}_prepare"

        # 只把完整 p/g 商品纳入新分层图。
        complete_shelf_ids = [pid for pid in product_ids if pid in complete_ids]
        p_names = [f"p_{pid}" for pid in complete_shelf_ids]

        for p_name in p_names:
            add(f_name, p_name)

        for i in range(len(p_names)):
            for j in range(i + 1, len(p_names)):
                add(p_names[i], p_names[j])

        for pid in complete_shelf_ids:
            add(f"p_{pid}", f"g_{pid}")

    # ------------------------------------------------------------------
    # 新图结构验证
    # ------------------------------------------------------------------
    new_adj = build_adj(new_edges)

    # 标准 g 必须是叶子，只能连自己的 p。
    for pid in sorted(complete_ids, key=int):
        g_name = standard_g[pid]
        gid = int(by_name[g_name]["id"])
        expected_pid = int(by_name[f"p_{pid}"]["id"])
        neighbors = new_adj.get(gid, set())
        if neighbors != {expected_pid}:
            names = sorted(by_id[n]["name"] for n in neighbors)
            errors.append(
                f"新图叶子约束失败：{g_name} 邻居={names}，应只有 p_{pid}"
            )

    # 每个完整商品的 p 必须连正确 f。
    for pid in sorted(complete_ids, key=int):
        p_name = standard_p[pid]
        fid_name = f"f{product_shelf[pid]}_prepare"
        if fid_name not in by_name:
            continue
        pid_num = int(by_name[p_name]["id"])
        fid_num = int(by_name[fid_name]["id"])
        if fid_num not in new_adj.get(pid_num, set()):
            errors.append(f"新图缺边：{p_name}<->{fid_name}")

    # f 两两直接边。
    if all(name in by_name for name in f_names):
        for i in range(4):
            for j in range(i + 1, 4):
                a = int(by_name[f_names[i]]["id"])
                b = int(by_name[f_names[j]]["id"])
                if b not in new_adj.get(a, set()):
                    errors.append(f"新图缺 f 直连：{f_names[i]}<->{f_names[j]}")

    # put 不得直接连 f。
    if "put" in by_name:
        put_id = int(by_name["put"]["id"])
        bad = sorted(
            by_id[n]["name"]
            for n in new_adj.get(put_id, set())
            if by_id[n]["name"] in f_names
        )
        if bad:
            errors.append("新图 put 仍直接连接货架 f：" + "、".join(bad))

    # 只要求完整 p/g 商品从 start 连通；不完整商品本次忽略。
    if "start_point" in by_name:
        sid = int(by_name["start_point"]["id"])
        for pid in sorted(complete_ids, key=int):
            for target_name in (f"p_{pid}", f"g_{pid}"):
                target_id = int(by_name[target_name]["id"])
                if shortest_path(sid, target_id, by_id, new_adj) is None:
                    errors.append(f"新图不连通：start_point -> {target_name}")

    # 抽查/全查路径语义。
    paired_ids = sorted(complete_ids, key=int)
    # g_i -> p_j：所有组合都验证第一步必须回自己的 p_i。
    # 跨货架还验证 f_i -> f_j 不会被 prepare_4 强制中转。
    for source_pid in paired_ids:
        g_name = f"g_{source_pid}"
        p_self = f"p_{source_pid}"
        gid = int(by_name[g_name]["id"])

        for target_pid in paired_ids:
            if target_pid == source_pid:
                continue
            target_name = f"p_{target_pid}"
            tid = int(by_name[target_name]["id"])
            path = shortest_path(gid, tid, by_id, new_adj)
            if not path or len(path) < 2:
                errors.append(f"无法验证路径：{g_name}->{target_name}")
                continue
            path_names = [by_id[n]["name"] for n in path]
            if path_names[1] != p_self:
                errors.append(
                    f"抓后退回约束失败：{g_name}->{target_name} 最短路径="
                    + " -> ".join(path_names)
                )

            if product_shelf[source_pid] != product_shelf[target_pid]:
                f_src = f"f{product_shelf[source_pid]}_prepare"
                f_dst = f"f{product_shelf[target_pid]}_prepare"
                # 对新结构，合理路径必须包含这两个 f，且 f_src 早于 f_dst。
                if f_src not in path_names or f_dst not in path_names:
                    errors.append(
                        f"跨货架路径缺 f：{g_name}->{target_name}："
                        + " -> ".join(path_names)
                    )
                elif path_names.index(f_src) > path_names.index(f_dst):
                    errors.append(
                        f"跨货架 f 顺序异常：{g_name}->{target_name}："
                        + " -> ".join(path_names)
                    )

                # 若最短路径在 f_src 与 f_dst 之间插入 prepare_4，说明出现了意外捷径/拓扑。
                i1, i2 = path_names.index(f_src), path_names.index(f_dst)
                middle = path_names[i1 + 1:i2]
                if "prepare_4" in middle:
                    errors.append(
                        f"跨货架仍绕 prepare_4：{g_name}->{target_name}："
                        + " -> ".join(path_names)
                    )

    print("========== 商超导航严格审计 ==========")
    print(f"scene: {scene_path}")
    print(f"runtime: {runtime_path}")
    print(f"节点数: {len(nodes)}")
    print(f"旧连接数: {len(old_edges)}")
    print(f"新连接数(预览): {len(new_edges)}")
    print()
    print("商品映射:")
    for shelf in range(1, 5):
        ids = shelf_map.get(shelf, ())
        print(f"  shelf{shelf}: {ids[0] if ids else '-'} ~ {ids[-1] if ids else '-'}，共{len(ids)}个")
    print()
    print("节点统计:")
    print(f"  标准 p_ID: {len(standard_p)}")
    print(f"  标准 g_ID: {len(standard_g)}")
    print(f"  完整 p/g 配对(本次重建): {len(complete_ids)}")
    print(f"  缺 p: {len(missing_p)}")
    print(f"  缺 g: {len(missing_g)}")
    print(f"  特殊辅助 p/g: {len(auxiliary_names)}")
    if auxiliary_names:
        print("   ", " ".join(sorted(auxiliary_names)))
    print()
    if all(name in by_name for name in f_names):
        print("四个 f 坐标:")
        for name in f_names:
            n = by_name[name]
            print(
                f"  {name:12s} x={float(n['x']):+.3f} y={float(n['y']):+.3f} "
                f"angle={float(n.get('angle', 0.0)):+.1f}"
            )
        print(f"  f 的 x 跨度: {f_x_spread:.3f} m")
    print()
    if pg_distances:
        pg_distances.sort(reverse=True)
        print("p-g 最大距离 Top10:")
        for d, pid in pg_distances[:10]:
            print(f"  p_{pid}<->g_{pid}: {d:.3f} m")
    print()
    print(f"保留安全辅助旧边: {preserved_aux_edges}")
    print(f"保留其他非主图旧边: {preserved_other_edges}")
    print()
    print(f"硬错误: {len(errors)}")
    for item in errors:
        print("  [ERROR]", item)
    print(f"警告: {len(warnings)}")
    for item in warnings:
        print("  [WARN]", item)

    if errors:
        print("\n[FAIL] 审计未通过。不会修改 scene_shop.json。")
        return 2

    print("\n[PASS] 结构审计通过。")
    if missing_pair:
        print(
            "[PASS-WITH-WARN] 29个不完整商品本次未重建；完整商品正常使用。"
        )

    if not args.apply:
        print("当前仅审计/预览，没有修改任何文件。")
        print("确认现场 f<->f、同货架 p<->p 的直线确实无遮挡后，才可增加 --apply。")
        return 0

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = scene_path.with_name(f"{scene_path.name}.bak_staged_{timestamp}")
    shutil.copy2(scene_path, backup)

    new_data = dict(data)
    new_data["connections"] = [
        {"fromId": a, "toId": b}
        for a, b in sorted(new_edges)
    ]

    temp_path = scene_path.with_suffix(scene_path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(new_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(scene_path)

    print(f"[APPLIED] 原图备份: {backup}")
    print(f"[APPLIED] 新图写入: {scene_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
