import time
import math
import cv2
import yaml
import numpy as np

from polygraphy.backend.trt import EngineFromPath, TrtRunner

from paddlex.inference.models.text_detection.processors import (
    DetResizeForTest,
    NormalizeImage,
    DBPostProcess,
)

from paddlex.inference.models.text_recognition.processors import (
    CTCLabelDecode,
)

from paddlex.inference.pipelines.components import (
    SortQuadBoxes,
    CropByPolys,
)


IMAGE = "/home/robot/shop-new/ocr/examples/receipt_ocr_left_test.jpg"

DET_ENGINE = "/home/robot/ppocr_trt/det_fp32.engine"
REC_ENGINE = "/home/robot/ppocr_trt/rec_fp16.engine"

DET_YML = "/home/robot/ppocr_onnx/det/inference.yml"
REC_YML = "/home/robot/ppocr_onnx/rec/inference.yml"


# ============================================================
# REC预处理
# 保持宽高比，最高48，宽度最多320，不足部分补0
# ============================================================

def rec_preprocess(img_rgb):
    imgH = 48
    imgW = 320

    h, w = img_rgb.shape[:2]

    ratio = w / float(h)

    resized_w = min(
        imgW,
        int(math.ceil(imgH * ratio))
    )

    resized_w = max(resized_w, 1)

    resized = cv2.resize(
        img_rgb,
        (resized_w, imgH)
    )

    resized = resized.astype(np.float32)

    resized = resized.transpose((2, 0, 1)) / 255.0

    resized -= 0.5
    resized /= 0.5

    padding = np.zeros(
        (3, imgH, imgW),
        dtype=np.float32
    )

    padding[:, :, :resized_w] = resized

    return padding


# ============================================================
# 读取配置
# ============================================================

with open(DET_YML, "r", encoding="utf-8") as f:
    det_cfg = yaml.safe_load(f)

with open(REC_YML, "r", encoding="utf-8") as f:
    rec_cfg = yaml.safe_load(f)


# ============================================================
# DET处理器
# ============================================================

# 我们当前TensorRT DET engine固定为 736x1280
det_resize = DetResizeForTest(
    input_shape=[3, 736, 1280]
)

norm_cfg = {}

for op in det_cfg["PreProcess"]["transform_ops"]:
    if "NormalizeImage" in op:
        norm_cfg = op["NormalizeImage"]
        break

det_normalize = NormalizeImage(**norm_cfg)

# 与原 PaddleOCR CPU pipeline 保持完全一致
det_post = DBPostProcess(
    thresh=0.3,
    box_thresh=0.6,
    unclip_ratio=1.5,
    max_candidates=1000,
    use_dilation=False,
    score_mode="fast",
    box_type="quad",
)

sort_boxes = SortQuadBoxes()
cropper = CropByPolys(det_box_type="quad")


# ============================================================
# REC解码器
# ============================================================

characters = rec_cfg["PostProcess"]["character_dict"]

rec_decoder = CTCLabelDecode(
    character_list=characters
)


# ============================================================
# 图片
# ============================================================

img_bgr = cv2.imread(IMAGE)

if img_bgr is None:
    raise RuntimeError("读取图片失败: " + IMAGE)

img_rgb = cv2.cvtColor(
    img_bgr,
    cv2.COLOR_BGR2RGB
)

print("==============================================")
print("PP-OCRv6 TensorRT GPU 实际小票测试")
print("==============================================")
print("图片:", IMAGE)
print("原图尺寸:", img_bgr.shape)
print()


# ============================================================
# 加载 TensorRT Engine
# ============================================================

print("正在加载 DET / REC TensorRT Engine...")

startup_t0 = time.perf_counter()

det_loader = EngineFromPath(DET_ENGINE)
rec_loader = EngineFromPath(REC_ENGINE)

with TrtRunner(det_loader) as det_runner, TrtRunner(rec_loader) as rec_runner:

    startup_time = time.perf_counter() - startup_t0

    print(f"Engine加载完成: {startup_time:.3f} 秒")

    # --------------------------------------------------------
    # GPU预热
    # --------------------------------------------------------

    det_runner.infer({
        "x": np.zeros(
            (1, 3, 736, 1280),
            dtype=np.float32
        )
    })

    rec_runner.infer({
        "x": np.zeros(
            (1, 3, 48, 320),
            dtype=np.float32
        )
    })

    print("GPU预热完成")
    print()

    total_t0 = time.perf_counter()


    # ========================================================
    # 1. DET预处理
    # ========================================================

    t0 = time.perf_counter()

    resized_imgs, img_shapes = det_resize(
        [img_rgb]
    )

    normalized_imgs = det_normalize(
        resized_imgs
    )

    det_input = normalized_imgs[0].transpose(
        (2, 0, 1)
    )

    det_input = np.ascontiguousarray(
        det_input[None, ...],
        dtype=np.float32
    )

    det_pre_time = time.perf_counter() - t0


    # ========================================================
    # 2. DET TensorRT GPU
    # ========================================================

    t0 = time.perf_counter()

    det_outputs = det_runner.infer({
        "x": det_input
    })

    det_pred = next(iter(det_outputs.values()))

    det_gpu_time = time.perf_counter() - t0


    # ========================================================
    # 3. DB后处理
    # ========================================================

    t0 = time.perf_counter()

    boxes_batch, scores_batch = det_post(
        [det_pred],
        img_shapes
    )

    boxes = boxes_batch[0]

    boxes = sort_boxes(boxes)

    det_post_time = time.perf_counter() - t0

    print("检测文字框数量:", len(boxes))


    # ========================================================
    # 4. 裁剪文字区域
    # ========================================================

    t0 = time.perf_counter()

    crop_imgs = list(
        cropper(
            img_bgr,
            boxes
        )
    )

    valid_crops = []
    valid_boxes = []

    for crop, box in zip(crop_imgs, boxes):
        if (
            crop is not None
            and crop.size > 0
            and crop.shape[0] > 0
            and crop.shape[1] > 0
        ):
            valid_crops.append(crop)
            valid_boxes.append(box)

    crop_time = time.perf_counter() - t0

    print("有效文字区域:", len(valid_crops))


    # ========================================================
    # 5. REC
    # 按宽高比排序，batch=8
    # ========================================================

    t0 = time.perf_counter()

    order = sorted(
        range(len(valid_crops)),
        key=lambda i:
            valid_crops[i].shape[1]
            / float(valid_crops[i].shape[0])
    )

    result_texts = [""] * len(valid_crops)
    result_scores = [0.0] * len(valid_crops)

    BATCH = 8

    rec_gpu_total = 0.0

    for start in range(0, len(order), BATCH):

        ids = order[start:start + BATCH]

        batch = []

        for idx in ids:

            crop_rgb = cv2.cvtColor(
                valid_crops[idx],
                cv2.COLOR_BGR2RGB
            )

            batch.append(
                rec_preprocess(crop_rgb)
            )

        batch_input = np.stack(
            batch,
            axis=0
        ).astype(np.float32)

        batch_input = np.ascontiguousarray(
            batch_input
        )

        gpu_t0 = time.perf_counter()

        rec_outputs = rec_runner.infer({
            "x": batch_input
        })

        rec_gpu_total += (
            time.perf_counter() - gpu_t0
        )

        rec_pred = next(
            iter(rec_outputs.values())
        )

        texts, scores = rec_decoder(
            [rec_pred]
        )

        for idx, text, score in zip(
            ids,
            texts,
            scores
        ):
            result_texts[idx] = text
            result_scores[idx] = float(score)


    rec_total_time = time.perf_counter() - t0

    total_time = time.perf_counter() - total_t0


# ============================================================
# 输出
# ============================================================

print()
print("========== OCR识别结果 ==========")

for i, (text, score) in enumerate(
    zip(result_texts, result_scores),
    1
):
    print(
        f"{i:02d} | "
        f"{score:.4f} | "
        f"{text}"
    )


print()
print("========== 耗时 ==========")

print(
    f"DET预处理:       "
    f"{det_pre_time * 1000:.1f} ms"
)

print(
    f"DET GPU:          "
    f"{det_gpu_time * 1000:.1f} ms"
)

print(
    f"DET后处理:       "
    f"{det_post_time * 1000:.1f} ms"
)

print(
    f"文字裁剪:        "
    f"{crop_time * 1000:.1f} ms"
)

print(
    f"REC GPU总计:     "
    f"{rec_gpu_total * 1000:.1f} ms"
)

print(
    f"REC完整阶段:     "
    f"{rec_total_time * 1000:.1f} ms"
)

print("----------------------------------------------")

print(
    f"整张小票总耗时: "
    f"{total_time:.3f} 秒"
)

print("==============================================")
