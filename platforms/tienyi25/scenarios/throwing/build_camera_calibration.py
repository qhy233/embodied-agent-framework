#!/usr/bin/env python3
"""把标定输出转成 xrocs 用的 camera_calibration.json。

在 nvidia 机器的 ~/Documents/camera_calibration 下执行，目录结构：

    ~/Documents/camera_calibration/
        head/extrinsics.json            # 头部手眼标定结果（多组 head_cmd）
        left_hand/extrinsics.json       # 左手腕相机标定结果
        head_camera_info.txt            # ros2 topic echo .../camera_info 的原始输出
        left_hand_camera_info.txt
        camera_calibration.json         # <- 本脚本生成

内参取自 *_camera_info.txt（ros2 topic echo 的 YAML 文本），外参取自各文件夹的
extrinsics.json。头部有多组 head_cmd 时用 --head-cmd 选择，默认 0.0,0.2,0.0。

用法：
    python3 build_camera_calibration.py                    # 用默认值生成
    python3 build_camera_calibration.py --list-groups      # 只列出可选的外参组
    python3 build_camera_calibration.py --head-cmd 0,0,0   # 换一组头部外参

只用标准库，不依赖 numpy / pyyaml。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

# 文件夹名 -> camera_calibration.json 里的键名（settings.py 按这个键读）
CAMERA_KEYS = OrderedDict(
    [
        ("head", "head"),
        ("left_hand", "hand_left"),
        ("right_hand", "hand_right"),
    ]
)

DISTORTION_MODEL_MAP = {
    "plumb_bob": "Brown-Conrady",
    "rational_polynomial": "Rational-Polynomial",
}

MATRIX_KEY_RE = re.compile(r"^extrinsics_cam_to_(?P<frame>.+)_matrix$")
TOP_KEY_RE = re.compile(r"^([a-z_][a-z0-9_]*):\s*(.*)$")
LIST_ITEM_RE = re.compile(r"^-\s*(.+)$")


# --------------------------------------------------------------------------- #
# camera_info 解析
# --------------------------------------------------------------------------- #
def parse_camera_info(path: Path) -> dict:
    """解析 `ros2 topic echo /xxx/camera_info` 的输出文本。

    只取第一条消息的顶层字段，块状列表和 [a, b, c] 行内列表都支持，
    命令行提示符、缩进的 header/roi 子字段一律忽略。
    """
    info: dict = {}
    key = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip()
        if line.strip() == "---" and info:
            break  # --once 之外的第二条消息，忽略
        if line.startswith((" ", "\t")):
            # header / roi 的子字段，只留 frame_id 用来推相机名
            sub = line.strip()
            if sub.startswith("frame_id:") and "frame_id" not in info:
                info["frame_id"] = sub.split(":", 1)[1].strip()
            continue
        topic = re.search(r"topic\s+echo\s+/([^/\s]+)/", line)
        if topic:
            info.setdefault("topic_ns", topic.group(1))
            continue

        item = LIST_ITEM_RE.match(line)
        if item and key is not None:
            info.setdefault(key, []).append(_scalar(item.group(1)))
            continue

        match = TOP_KEY_RE.match(line)
        if not match:
            continue
        key, value = match.group(1), match.group(2).strip()
        if not value:
            continue  # 块状列表或嵌套字段，值在后续行
        if value.startswith("["):
            info[key] = [_scalar(v) for v in value.strip("[]").split(",") if v.strip()]
        else:
            info[key] = _scalar(value)
        key = None

    missing = [k for k in ("height", "width", "k", "d") if k not in info]
    if missing:
        raise ValueError(f"{path}: 缺少字段 {missing}，不像是 camera_info 的输出")
    if len(info["k"]) != 9:
        raise ValueError(f"{path}: k 应有 9 个元素，实际 {len(info['k'])} 个")
    if len(info["d"]) < 5:
        raise ValueError(f"{path}: d 应至少有 5 个元素，实际 {len(info['d'])} 个")
    return info


def _scalar(text: str):
    text = text.strip()
    if text in ("true", "false"):
        return text == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def intrinsics_from_camera_info(path: Path) -> dict:
    info = parse_camera_info(path)
    k = info["k"]
    model = info.get("distortion_model", "plumb_bob")
    if model not in DISTORTION_MODEL_MAP:
        print(f"  ! {path.name}: 未知畸变模型 {model!r}，按 plumb_bob 处理", file=sys.stderr)
    return {
        "image_size": [int(info["width"]), int(info["height"])],
        # 只取 k1 k2 p1 p2 k3，ros 里后面补的 0 丢掉
        "camera_matrix": [list(k[0:3]), list(k[3:6]), list(k[6:9])],
        "dist_coeffs": list(info["d"][:5]),
        "distortion_model": DISTORTION_MODEL_MAP.get(model, "Brown-Conrady"),
        "camera_name": camera_name_from_info(info),
        "source": path.name,
    }


def camera_name_from_info(info: dict) -> str:
    """从 topic 名或 frame_id 推相机名，如 ob_camera_left_hand。"""
    if info.get("topic_ns"):
        return str(info["topic_ns"])
    frame_id = str(info.get("frame_id", ""))
    for suffix in ("_color_optical_frame", "_depth_optical_frame", "_optical_frame", "_frame"):
        if frame_id.endswith(suffix):
            return frame_id[: -len(suffix)]
    return ""


def intrinsics_from_json(path: Path) -> dict:
    """兼容老的 camera_intrinsics.json（没有 *_camera_info.txt 时的退路）。"""
    data = json.loads(path.read_text(encoding="utf-8"))["camera"]
    return {
        "image_size": [1280, 720],
        "camera_matrix": data["matrix"],
        "dist_coeffs": data["dist_coeffs"][:5],
        "distortion_model": "Brown-Conrady",
        "camera_name": "",
        "source": path.name,
    }


# --------------------------------------------------------------------------- #
# extrinsics 解析
# --------------------------------------------------------------------------- #
def find_matrix_key(group: dict, group_name: str) -> str:
    keys = [k for k in group if MATRIX_KEY_RE.match(k)]
    if not keys:
        raise ValueError(f"组 {group_name!r} 里没有 extrinsics_cam_to_*_matrix 字段")
    return keys[0]


def cmd_label(head_cmd) -> str:
    if not isinstance(head_cmd, (list, tuple)):
        return ""
    return ",".join(f"{float(v):g}" for v in head_cmd)


def pick_group(extrinsics: dict, wanted_cmd: str | None, path: Path) -> tuple[str, dict]:
    groups = extrinsics.get("groups") or {}
    if not groups:
        raise ValueError(f"{path}: 没有 groups 字段")
    if len(groups) == 1 and wanted_cmd is None:
        return next(iter(groups.items()))
    if wanted_cmd is None:
        raise ValueError(
            f"{path}: 有 {len(groups)} 组外参，请用命令行参数指定一组：\n    "
            + "\n    ".join(sorted(groups))
        )
    target = cmd_label([float(v) for v in wanted_cmd.replace(" ", ",").split(",") if v])
    for name, group in groups.items():
        if cmd_label(group.get("head_cmd")) == target:
            return name, group
    available = "\n    ".join(
        f"{name}  (head_cmd={cmd_label(g.get('head_cmd'))})" for name, g in sorted(groups.items())
    )
    raise ValueError(f"{path}: 找不到 head_cmd={target} 的组。可选：\n    {available}")


# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
def check_transform(matrix, label: str) -> None:
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError(f"{label}: 外参不是 4x4 矩阵")
    if [round(v, 12) for v in matrix[3]] != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError(f"{label}: 齐次矩阵最后一行不是 [0,0,0,1]，实际 {matrix[3]}")
    r = [row[:3] for row in matrix[:3]]
    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    orth_err = max(
        abs(sum(r[i][m] * r[j][m] for m in range(3)) - (1.0 if i == j else 0.0))
        for i in range(3)
        for j in range(3)
    )
    if abs(det - 1.0) > 1e-6 or orth_err > 1e-6:
        raise ValueError(f"{label}: 旋转部分不是正交阵 (det={det:.6f}, 正交误差={orth_err:.2e})")
    print(f"    旋转校验 det={det:.6f} 正交误差={orth_err:.1e}")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build_camera(folder: Path, wanted_cmd: str | None) -> tuple[dict, str]:
    ext_path = folder / "extrinsics.json"
    extrinsics = json.loads(ext_path.read_text(encoding="utf-8"))

    info_txt = folder.parent / f"{folder.name}_camera_info.txt"
    if info_txt.exists():
        intr = intrinsics_from_camera_info(info_txt)
    elif (folder / "camera_intrinsics.json").exists():
        intr = intrinsics_from_json(folder / "camera_intrinsics.json")
        print(f"    ! 没找到 {info_txt.name}，退回用 {intr['source']}")
    else:
        raise FileNotFoundError(f"{folder.name}: 既没有 {info_txt.name} 也没有 camera_intrinsics.json")

    group_name, group = pick_group(extrinsics, wanted_cmd, ext_path)
    matrix_key = find_matrix_key(group, group_name)
    mount_frame = MATRIX_KEY_RE.match(matrix_key).group("frame")
    matrix = group[matrix_key]

    print(f"    内参 <- {intr['source']}  fx={intr['camera_matrix'][0][0]:.4f} "
          f"fy={intr['camera_matrix'][1][1]:.4f} "
          f"cx={intr['camera_matrix'][0][2]:.4f} cy={intr['camera_matrix'][1][2]:.4f}")
    print(f"    外参 <- {ext_path.name}::{group_name}  ({mount_frame} <- camera)")
    check_transform(matrix, folder.name)
    if not group.get("calibration_accurate", True):
        print(f"    ! 该组标记 calibration_accurate=false，请确认是否可用")

    # extrinsics.json 里常写成占位的 "camera"，这时用 camera_info 推出来的真实名字
    camera_name = extrinsics.get("camera_name") or ""
    if camera_name in ("", "camera") and intr["camera_name"]:
        print(f"    相机名 {camera_name or '(空)'} -> {intr['camera_name']}（取自 {intr['source']}）")
        camera_name = intr["camera_name"]

    camera = OrderedDict()
    camera["camera_name"] = camera_name or folder.name
    camera["arm_name"] = extrinsics.get("arm_name", "left")
    camera["calibration_type"] = extrinsics.get("calibration_type", "")
    camera["image_size"] = intr["image_size"]
    camera["camera_matrix"] = intr["camera_matrix"]
    camera["dist_coeffs"] = intr["dist_coeffs"]
    camera["mount_frame"] = mount_frame
    camera["extrinsic_direction"] = f"{mount_frame} <- camera"
    camera["T_mount_camera"] = matrix
    camera["calibration_date"] = extrinsics.get("date", "")
    camera["num_samples"] = group.get("num_samples", 0)
    camera["calibration_accurate"] = group.get("calibration_accurate", False)
    camera["source_group"] = group_name
    return camera, intr["distortion_model"]


def list_groups(root: Path) -> None:
    for folder_name in CAMERA_KEYS:
        ext_path = root / folder_name / "extrinsics.json"
        if not ext_path.exists():
            continue
        data = json.loads(ext_path.read_text(encoding="utf-8"))
        print(f"{folder_name}/extrinsics.json  (date={data.get('date')})")
        for name, group in sorted((data.get("groups") or {}).items()):
            flag = "" if group.get("calibration_accurate", True) else "  [不准确]"
            print(f"    {name}  head_cmd={group.get('head_cmd')}  "
                  f"num_samples={group.get('num_samples')}{flag}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="把 head/left_hand 的 extrinsics.json 与 *_camera_info.txt 合成 camera_calibration.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dir", default=str(Path.home() / "Documents/camera_calibration"),
                        help="标定根目录（默认 ~/Documents/camera_calibration）")
    parser.add_argument("--output", default=None, help="输出文件（默认 <dir>/camera_calibration.json）")
    parser.add_argument("--head-cmd", default="0.0,0.2,0.0",
                        help="头部外参用哪一组 head_cmd，默认 0.0,0.2,0.0")
    parser.add_argument("--hand-cmd", default=None,
                        help="手腕相机有多组时指定 head_cmd，只有一组时不用填")
    parser.add_argument("--robot-type", default=None, help="覆盖 robot_type（默认取 extrinsics.json）")
    parser.add_argument("--list-groups", action="store_true", help="只列出各文件夹里可选的外参组")
    parser.add_argument("--no-backup", action="store_true", help="覆盖输出文件时不做 .bak 备份")
    args = parser.parse_args()

    root = Path(args.dir).expanduser().resolve()
    if not root.is_dir():
        print(f"错误：目录不存在 {root}", file=sys.stderr)
        return 1

    if args.list_groups:
        list_groups(root)
        return 0

    cameras = OrderedDict()
    robot_types, models = set(), set()
    for folder_name, camera_key in CAMERA_KEYS.items():
        folder = root / folder_name
        if not (folder / "extrinsics.json").exists():
            continue
        print(f"[{folder_name}] -> cameras.{camera_key}")
        wanted = args.head_cmd if folder_name == "head" else args.hand_cmd
        try:
            camera, model = build_camera(folder, wanted)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1
        cameras[camera_key] = camera
        models.add(model)
        rt = json.loads((folder / "extrinsics.json").read_text(encoding="utf-8")).get("robot_type")
        if rt:
            robot_types.add(rt)

    if not cameras:
        print(f"错误：{root} 下没找到任何 <相机>/extrinsics.json（期望 {list(CAMERA_KEYS)}）",
              file=sys.stderr)
        return 1
    if len(robot_types) > 1:
        print(f"错误：各标定文件的 robot_type 不一致 {sorted(robot_types)}", file=sys.stderr)
        return 1
    if len(models) > 1:
        print(f"! 各相机畸变模型不一致 {sorted(models)}，取 {sorted(models)[0]}", file=sys.stderr)

    result = OrderedDict()
    result["robot_type"] = args.robot_type or (robot_types.pop() if robot_types else "")
    result["length_unit"] = "m"
    result["distortion_model"] = sorted(models)[0] if models else "Brown-Conrady"
    result["cameras"] = cameras

    out_path = Path(args.output).expanduser() if args.output else root / "camera_calibration.json"
    if out_path.exists() and not args.no_backup:
        backup = out_path.with_suffix(out_path.suffix + ".bak")
        shutil.copy2(out_path, backup)
        print(f"已备份原文件 -> {backup}")
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"已生成 {out_path}（{len(cameras)} 个相机：{', '.join(cameras)}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
