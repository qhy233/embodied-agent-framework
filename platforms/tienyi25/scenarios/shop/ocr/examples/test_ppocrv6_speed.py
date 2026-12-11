from paddleocr import PaddleOCR
import time

IMAGE = "/home/robot/shop-new/ocr/examples/receipt_ocr_left_test.jpg"

print("========== 加载 PP-OCRv6 ==========")

ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

print("模型加载完成")
print("测试图片:", IMAGE)
print()

times = []

for n in range(1, 6):
    print(f"========== 第 {n} 次识别 ==========")

    t0 = time.perf_counter()
    results = ocr.predict(IMAGE)
    elapsed = time.perf_counter() - t0
    times.append(elapsed)

    texts = []

    for result in results:
        res = result.json["res"]
        texts.extend(res.get("rec_texts", []))

    print("识别结果:")
    print(texts)
    print(f"耗时: {elapsed:.3f} 秒")
    print()

print("========== 最终耗时统计 ==========")

for i, t in enumerate(times, 1):
    print(f"第{i}次: {t:.3f} 秒")

if len(times) > 1:
    avg = sum(times[1:]) / len(times[1:])
    print(f"\n去掉第一次后的平均耗时: {avg:.3f} 秒")
