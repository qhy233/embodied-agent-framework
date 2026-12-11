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
print("========== 开始识别 ==========")

t0 = time.perf_counter()

results = ocr.predict(IMAGE)

elapsed = time.perf_counter() - t0

print()
print("========== OCR识别结果 ==========")

for result in results:
    res = result.json["res"]

    texts = res.get("rec_texts", [])
    scores = res.get("rec_scores", [])

    for i, (text, score) in enumerate(zip(texts, scores), 1):
        print(f"{i:02d} | {float(score):.4f} | {text}")

print()
print("========== 纯文本 ==========")

for result in results:
    print(result.json["res"].get("rec_texts", []))

print()
print(f"识别耗时: {elapsed:.3f} 秒")
