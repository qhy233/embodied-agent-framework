"""商超场景动作序列。"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC_DIR = HERE.parent / "public"

SEQUENCES = {
    "shop_toFirst_left": [
        PUBLIC_DIR / "直立预备姿势.json",
        HERE / "商超_第一层_左手侧身1.json",
        HERE / "商超_第一层_左手侧身2.json",
        HERE / "商超_第一层_左手侧身3.json",
        HERE / "商超_第一层_左手侧身4.json",
    ],
    "shop_FirstRe_left": [
        HERE / "商超_第一层_左手侧身3.json",
        HERE / "商超_第一层_左手侧身2.json",
        HERE / "商超_第一层_左手侧身1.json",
        PUBLIC_DIR / "直立预备姿势.json",
    ],
    "shop_toSecond_left": [
        HERE / "商超_第二层_左手正身1.json",
        HERE / "商超_第二层_左手正身2.json",
    ],
    "shop_SecondRe_left": [
        HERE / "商超_第二层_左手正身2.json",
        PUBLIC_DIR / "直立预备姿势.json",
    ],
    "shop_toThird_left": [
        HERE / "商超_第三层_左手正身1.json",
        HERE / "商超_第三层_左手正身2.json",
    ],
    "shop_ThirdRe_left": [
        HERE / "商超_第三层_左手正身1.json",
        PUBLIC_DIR / "直立预备姿势.json",
    ],
    "shop_toFourth_left": [
        HERE / "商超_第四五层_左手正身1.json",
        HERE / "商超_第四层_左手正身2.json",
    ],
    "shop_FourthRe_left": [
        HERE / "商超_第四层_左手正身2.json",
        PUBLIC_DIR / "直立预备姿势.json",
    ],
    "shop_toFifth_left": [
        HERE / "商超_第四五层_左手正身1.json",
        HERE / "商超_第五层_左手正身2.json",
    ],
    "shop_FifthRe_left": [
        HERE / "商超_第五层_左手正身2.json",
        PUBLIC_DIR / "直立预备姿势.json",
    ],
    "shop_ocr": [
        HERE / "OCR.json",
    ],
    "shop_zero": [
            PUBLIC_DIR / "零位姿.json",
        ],
    "shop_ready": [
        PUBLIC_DIR / "直立预备姿势.json",
    ],    
}
