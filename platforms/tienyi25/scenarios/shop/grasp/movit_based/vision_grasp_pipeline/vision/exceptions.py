"""商品视觉模块的公开异常。"""


class VisionError(RuntimeError):
    """视觉模块基础异常。"""


class VisionConfigurationError(VisionError):
    """相机、模型或商品映射配置无效。"""


class ProductNotDetectedError(VisionError):
    """模型已运行，但当前帧没有检测到目标商品。"""


class ProductModelUnavailableError(VisionError):
    """目标商品所属货架没有可用权重。"""


class CameraFrameError(VisionError):
    """腕部相机帧缺失、超时或格式无效。"""
