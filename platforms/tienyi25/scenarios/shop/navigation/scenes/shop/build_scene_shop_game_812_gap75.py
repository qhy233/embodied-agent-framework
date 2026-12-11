#!/usr/bin/env python3
"""Insert a 7.5cm internal face gap into the latest 812 scene.

The latest scene is the sole coordinate baseline.  Each p/g pair receives the
same shelf-tangent delta, preserving its current normal clearance, heading and
p-to-g vector.  The fitted end-to-end face span stays unchanged: the 7.5cm gap
is deducted from the two merchandise segments instead of extending the shelf.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
DEFAULT_INITIAL_SCENE = HERE / "scene_shop_training_segmented_12col_810_reference.json"
DEFAULT_LATEST_SCENE = HERE / "scene_shop_game_812.json"
DEFAULT_LAYOUT_METADATA = HERE / "scene_shop_training_segmented_12col.metadata.json"
DEFAULT_RAW_POINTS = HERE / "scene_shop_game_812_raw_points_reference.json"
DEFAULT_OUTPUT_SCENE = HERE / "scene_shop_game_812_gap75.json"
DEFAULT_OUTPUT_METADATA = HERE / "scene_shop_game_812_gap75.metadata.json"

INTERNAL_GAP_M = 0.075
SIDE_WEIGHTS_BY_SHELF: dict[int, tuple[float, float]] = {
    1: (1.0, 1.0),
    2: (1.0, 1.0),
    3: (1.0, 1.0),
    4: (1.0, 0.5),
}
AB_PATTERN = re.compile(r"^g([1-4])[_-]([1-5])([ab])$", re.IGNORECASE)


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON根节点必须是对象：{path}")
    return value


def write_object(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def undirected_angle_delta_deg(first: float, second: float) -> float:
    """Smallest difference between two line directions, ignoring reversal."""

    return abs((first - second + 90.0) % 180.0 - 90.0)


def axial_mean_radians(angles: Iterable[float]) -> float:
    values = list(angles)
    if not values:
        raise ValueError("无法从空方向集合计算货架平行方向")
    doubled = math.atan2(
        sum(math.sin(2.0 * value) for value in values),
        sum(math.cos(2.0 * value) for value in values),
    )
    result = doubled / 2.0
    if math.cos(result) < 0.0:
        result += math.pi
    return result


def median_absolute_deviation(values: list[float]) -> float:
    centre = median(values)
    return median(abs(value - centre) for value in values)


def theil_sen_line(samples: list[tuple[float, float]]) -> tuple[float, float]:
    """Robustly fit projected coordinate = intercept + slope * fraction."""

    slopes = [
        (second_y - first_y) / (second_x - first_x)
        for index, (first_x, first_y) in enumerate(samples)
        for second_x, second_y in samples[index + 1 :]
        if abs(second_x - first_x) >= 0.04
    ]
    if not slopes:
        raise ValueError("货架分割样本不足，无法拟合完整跨度")
    slope = median(slopes)
    intercept = median(value - slope * fraction for fraction, value in samples)
    return float(intercept), float(slope)


def fraction_with_gap(
    old_fraction: float,
    side: str,
    weights: tuple[float, float],
    total_span_m: float,
) -> tuple[float, float]:
    """Map one old no-gap fraction into a fixed-length face with one gap."""

    if total_span_m <= INTERNAL_GAP_M:
        raise ValueError(
            f"货架总跨度{total_span_m:.3f}m不大于内部间隔{INTERNAL_GAP_M:.3f}m"
        )
    side_index = 0 if side == "left" else 1
    total_weight = sum(weights)
    prefix_weight = sum(weights[:side_index])
    side_weight = weights[side_index]
    within_side = (
        old_fraction * total_weight - prefix_weight
    ) / side_weight
    if not -1e-6 <= within_side <= 1.0 + 1e-6:
        raise ValueError(
            f"{side}半面旧fraction={old_fraction:.9f}无法反解本段位置："
            f"within={within_side:.9f}"
        )
    within_side = min(1.0, max(0.0, within_side))
    usable_span = total_span_m - INTERNAL_GAP_M
    segment_lengths = tuple(
        usable_span * weight / total_weight for weight in weights
    )
    along = (
        (segment_lengths[0] + INTERNAL_GAP_M if side_index else 0.0)
        + segment_lengths[side_index] * within_side
    )
    return along / total_span_m, within_side


def raw_geometry_diagnostics(
    raw_points_path: Path,
    tangent_angle_relative_rad: float,
) -> dict[str, Any]:
    """Diagnose original a/b and prepare lines; diagnostics never move nodes."""

    if not raw_points_path.is_file():
        return {"available": False, "path": str(raw_points_path)}
    points = json.loads(raw_points_path.read_text(encoding="utf-8"))
    if not isinstance(points, list):
        raise ValueError(f"原始打点文件根节点必须是数组：{raw_points_path}")
    point_by_name = {str(item["name"]): dict(item) for item in points}
    origin_yaw = float(point_by_name["start_point"]["yaw"])
    if float(point_by_name.get("g1_1a", {}).get("x", 0.0)) == 207.0:
        point_by_name["g1_1a"]["x"] = 2.07
        explicit_correction = {
            "name": "g1_1a",
            "field": "x",
            "source": 207.0,
            "used": 2.07,
        }
    else:
        explicit_correction = None

    grouped: dict[tuple[int, int], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for name, point in point_by_name.items():
        match = AB_PATTERN.match(name)
        if match:
            grouped[(int(match.group(1)), int(match.group(2)))].append((name, point))

    by_shelf: dict[str, Any] = {}
    accepted_angles: list[float] = []
    for shelf in range(1, 5):
        candidates: list[dict[str, Any]] = []
        for layer in range(1, 6):
            entries = grouped.get((shelf, layer), [])
            if len(entries) != 2:
                candidates.append(
                    {
                        "layer": layer,
                        "accepted": False,
                        "reason": f"端点数量={len(entries)}，不能形成a/b对",
                    }
                )
                continue
            ordered = sorted(entries, key=lambda item: float(item[1]["x"]))
            first, second = ordered[0][1], ordered[1][1]
            dx = float(second["x"]) - float(first["x"])
            dy = float(second["y"]) - float(first["y"])
            length = math.hypot(dx, dy)
            relative_angle = math.atan2(dy, dx) - origin_yaw
            angle_error = undirected_angle_delta_deg(
                math.degrees(relative_angle),
                math.degrees(tangent_angle_relative_rad),
            )
            candidates.append(
                {
                    "layer": layer,
                    "length_m": round(length, 6),
                    "angle_relative_deg": round(math.degrees(relative_angle), 6),
                    "angle_error_deg": round(angle_error, 6),
                    "midpoint": [
                        round((float(first["x"]) + float(second["x"])) / 2.0, 6),
                        round((float(first["y"]) + float(second["y"])) / 2.0, 6),
                    ],
                }
            )

        measurable = [item for item in candidates if "length_m" in item]
        core = [item for item in measurable if item["layer"] in {2, 3, 4}]
        length_values = [float(item["length_m"]) for item in core]
        core_length = median(length_values)
        length_tolerance = max(
            0.08,
            3.0 * median_absolute_deviation(length_values),
        )
        for item in measurable:
            reasons: list[str] = []
            if float(item["angle_error_deg"]) > 6.0:
                reasons.append("与最新货架平行方向相差超过6度")
            if abs(float(item["length_m"]) - core_length) > length_tolerance:
                reasons.append("跨度偏离2-4层稳健中心")
            item["accepted"] = not reasons
            item["reason"] = "；".join(reasons) if reasons else "通过角度和跨度过滤"
            if item["accepted"]:
                accepted_angles.append(math.radians(float(item["angle_relative_deg"])))

        prepare_first = point_by_name.get(f"f{shelf}_prepare")
        prepare_second = point_by_name.get(f"f{shelf}_prepare2")
        prepare_line: dict[str, Any] | None = None
        if prepare_first is not None and prepare_second is not None:
            dx = float(prepare_second["x"]) - float(prepare_first["x"])
            dy = float(prepare_second["y"]) - float(prepare_first["y"])
            angle = math.atan2(dy, dx) - origin_yaw
            error = undirected_angle_delta_deg(
                math.degrees(angle),
                math.degrees(tangent_angle_relative_rad),
            )
            prepare_line = {
                "length_m": round(math.hypot(dx, dy), 6),
                "angle_relative_deg": round(math.degrees(angle), 6),
                "angle_error_deg": round(error, 6),
                "accepted": error <= 6.0,
            }
        by_shelf[str(shelf)] = {
            "core_layers_for_outlier_test": [2, 3, 4],
            "core_span_median_m": round(core_length, 6),
            "span_tolerance_m": round(length_tolerance, 6),
            "ab_layers": candidates,
            "prepare_to_prepare2": prepare_line,
        }

    return {
        "available": True,
        "path": str(raw_points_path),
        "explicit_correction": explicit_correction,
        "shelves": by_shelf,
        "accepted_ab_direction_count": len(accepted_angles),
    }


def build(
    initial_scene_path: Path,
    latest_scene_path: Path,
    layout_metadata_path: Path,
    raw_points_path: Path,
    output_scene_path: Path,
    output_metadata_path: Path,
) -> dict[str, Any]:
    initial_scene = read_object(initial_scene_path)
    latest_scene = read_object(latest_scene_path)
    layout_metadata = read_object(layout_metadata_path)
    initial_nodes = {
        str(node["name"]): node for node in initial_scene.get("robots", [])
    }
    latest_nodes_source = {
        str(node["name"]): node for node in latest_scene.get("robots", [])
    }
    if set(initial_nodes) != set(latest_nodes_source):
        raise ValueError("最初场景和最新812场景的节点集合不一致")
    if len(initial_scene.get("connections", [])) != len(
        latest_scene.get("connections", [])
    ):
        raise ValueError("最初场景和最新812场景的连边数量不一致")

    products = layout_metadata.get("products")
    if not isinstance(products, list):
        raise ValueError(f"布局元数据缺少products数组：{layout_metadata_path}")

    # Latest p/g headings encode the deployed shelf normals.  Their undirected
    # +90-degree tangent is extremely stable and keeps this patch in the exact
    # latest-scene coordinate frame.
    tangent_candidates: list[float] = []
    for item in products:
        node = latest_nodes_source.get(str(item["prepare_node"]))
        if node is None:
            raise KeyError(f"最新812场景缺少节点：{item['prepare_node']}")
        tangent_candidates.append(math.radians(float(node["angle"]) + 90.0))
    tangent_angle = axial_mean_radians(tangent_candidates)
    tangent = (math.cos(tangent_angle), math.sin(tangent_angle))

    samples_by_shelf: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for item in products:
        shelf = int(item["shelf_face"])
        node = latest_nodes_source[str(item["prepare_node"])]
        projection = float(node["x"]) * tangent[0] + float(node["y"]) * tangent[1]
        samples_by_shelf[shelf].append(
            (float(item["face_center_fraction"]), projection)
        )

    fits: dict[int, tuple[float, float]] = {}
    for shelf in range(1, 5):
        fits[shelf] = theil_sen_line(samples_by_shelf[shelf])
        if abs(fits[shelf][1]) <= INTERNAL_GAP_M:
            raise ValueError(f"货架{shelf}拟合跨度小于内部间隔")

    scene = copy.deepcopy(latest_scene)
    nodes = scene.get("robots")
    if not isinstance(nodes, list):
        raise ValueError("最新812场景缺少robots数组")
    node_by_name = {str(node["name"]): node for node in nodes}
    changed_names: set[str] = set()
    changes: list[dict[str, Any]] = []
    new_fractions: dict[str, float] = {}

    for item in products:
        shelf = int(item["shelf_face"])
        side = str(item["side_half"])
        old_fraction = float(item["face_center_fraction"])
        _, slope = fits[shelf]
        span = abs(slope)
        new_fraction, within_side = fraction_with_gap(
            old_fraction,
            side,
            SIDE_WEIGHTS_BY_SHELF[shelf],
            span,
        )
        prepare_name = str(item["prepare_node"])
        grasp_name = str(item["grasp_node"])
        if prepare_name in new_fractions:
            raise ValueError(f"布局元数据重复引用节点：{prepare_name}")
        new_fractions[prepare_name] = new_fraction
        delta_along = slope * (new_fraction - old_fraction)
        dx = delta_along * tangent[0]
        dy = delta_along * tangent[1]
        node_changes: dict[str, Any] = {}
        before_vector = None
        if prepare_name not in node_by_name or grasp_name not in node_by_name:
            raise KeyError(f"最新812场景缺少p/g节点：{prepare_name}/{grasp_name}")
        before_vector = [
            float(node_by_name[grasp_name]["x"]) - float(node_by_name[prepare_name]["x"]),
            float(node_by_name[grasp_name]["y"]) - float(node_by_name[prepare_name]["y"]),
        ]
        for name in (prepare_name, grasp_name):
            if name in changed_names:
                raise ValueError(f"节点被多个货位重复修改：{name}")
            node = node_by_name[name]
            before = [float(node["x"]), float(node["y"])]
            node["x"] = round(before[0] + dx, 6)
            node["y"] = round(before[1] + dy, 6)
            node_changes[name] = {
                "before": before,
                "after": [float(node["x"]), float(node["y"])],
            }
            changed_names.add(name)
        after_vector = [
            float(node_by_name[grasp_name]["x"]) - float(node_by_name[prepare_name]["x"]),
            float(node_by_name[grasp_name]["y"]) - float(node_by_name[prepare_name]["y"]),
        ]
        if math.hypot(
            after_vector[0] - before_vector[0],
            after_vector[1] - before_vector[1],
        ) > 2e-6:
            raise RuntimeError(f"{prepare_name}/{grasp_name}的原p→g向量意外改变")
        changes.append(
            {
                "product_id": str(item["product_id"]),
                "product_name": str(item["product_name"]),
                "shelf_face": shelf,
                "side_half": side,
                "layer_from_bottom": int(item["layer_from_bottom"]),
                "prepare_node": prepare_name,
                "grasp_node": grasp_name,
                "old_face_fraction": round(old_fraction, 9),
                "within_side_fraction": round(within_side, 9),
                "new_face_fraction": round(new_fraction, 9),
                "tangent_delta_m": round(delta_along, 6),
                "translation_m": [round(dx, 6), round(dy, 6)],
                "nodes": node_changes,
            }
        )

    latest_by_name = latest_nodes_source
    for name, node in node_by_name.items():
        source_node = latest_by_name[name]
        if name not in changed_names and node != source_node:
            raise RuntimeError(f"非商品p/g节点意外变化：{name}")
        if float(node["angle"]) != float(source_node["angle"]):
            raise RuntimeError(f"节点角度意外变化：{name}")
    if scene.get("connections") != latest_scene.get("connections"):
        raise RuntimeError("最新812连边意外变化")

    diagnostics = raw_geometry_diagnostics(raw_points_path, tangent_angle)
    per_shelf: dict[str, Any] = {}
    for shelf in range(1, 5):
        intercept, slope = fits[shelf]
        span = abs(slope)
        weights = SIDE_WEIGHTS_BY_SHELF[shelf]
        usable = span - INTERNAL_GAP_M
        per_shelf[str(shelf)] = {
            "latest_fitted_endpoint_projection_m": [
                round(intercept, 6),
                round(intercept + slope, 6),
            ],
            "latest_total_span_preserved_m": round(span, 6),
            "internal_gap_m": INTERNAL_GAP_M,
            "remaining_merchandise_span_m": round(usable, 6),
            "side_weights": list(weights),
            "new_side_lengths_m": [
                round(usable * weight / sum(weights), 6) for weight in weights
            ],
            "endpoint_extension_m": 0.0,
        }

    metadata: dict[str, Any] = {
        "kind": "scene_shop_game_812_internal_gap75",
        "coordinate_baseline": "scene_shop_game_812.json; latest positions retained",
        "source_files": {
            "initial_segmentation_reference": str(initial_scene_path),
            "latest_coordinate_baseline": str(latest_scene_path),
            "layout_mapping": str(layout_metadata_path),
            "raw_ab_prepare_diagnostics": str(raw_points_path),
        },
        "rules": {
            "gap": "每个货架两段商品区之间新增0.075m空隙",
            "fixed_total_length": "间隔从原总跨度内部扣除，两端不外扩",
            "latest_scene_priority": "只给现有p/g成对增加沿货架位移，不重算其他坐标",
            "preserved": "每对p→g向量、垂直货架偏移、角度、prepare和全部连边",
            "shelf4": "继续保留两段1:0.5物理宽度权重",
        },
        "tangent": {
            "source": "最新812全部商品节点朝向的稳健轴向均值",
            "angle_deg": round(math.degrees(tangent_angle), 9),
            "unit": [round(tangent[0], 9), round(tangent[1], 9)],
        },
        "shelves": per_shelf,
        "raw_geometry_diagnostics": diagnostics,
        "counts": {
            "scene_nodes": len(nodes),
            "scene_connections": len(scene.get("connections", [])),
            "product_locations": len(changes),
            "changed_p_g_nodes": len(changed_names),
            "non_product_nodes_changed": 0,
        },
        "changes": changes,
    }
    write_object(output_scene_path, scene)
    write_object(output_metadata_path, metadata)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-scene", type=Path, default=DEFAULT_INITIAL_SCENE)
    parser.add_argument("--latest-scene", type=Path, default=DEFAULT_LATEST_SCENE)
    parser.add_argument("--layout-metadata", type=Path, default=DEFAULT_LAYOUT_METADATA)
    parser.add_argument("--raw-points", type=Path, default=DEFAULT_RAW_POINTS)
    parser.add_argument("--output-scene", type=Path, default=DEFAULT_OUTPUT_SCENE)
    parser.add_argument("--output-metadata", type=Path, default=DEFAULT_OUTPUT_METADATA)
    args = parser.parse_args()
    metadata = build(
        args.initial_scene,
        args.latest_scene,
        args.layout_metadata,
        args.raw_points,
        args.output_scene,
        args.output_metadata,
    )
    print(
        "[OK] 812最新场景局部横向修正版："
        f"{metadata['counts']['product_locations']}个货位，"
        "内部新增7.5cm间隔，总跨度不变"
    )
    for shelf, item in metadata["shelves"].items():
        print(
            f"货架{shelf}: total={item['latest_total_span_preserved_m']:.3f}m, "
            f"segments={item['new_side_lengths_m']}, gap=0.075m"
        )
    print(args.output_scene)
    print(args.output_metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
