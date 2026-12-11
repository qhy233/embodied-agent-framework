import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import os
import message_filters # 推荐使用 message_filters 进行时间同步

class ImageCapture(Node):
    def __init__(self):
        super().__init__('image_capture_node')
        self.bridge = CvBridge()
        
        # 1. 话题设置
        # RGB 话题 (保持不变)
        rgb_topic = '/camera/color/image_raw'
        
        # Depth 话题 【关键修改】
        # 使用 aligned_depth_to_color/image_raw 话题
        # 这个话题的数据已经经过了：
        #   1. 去畸变 (Undistortion)：消除透镜畸变，解决墙面弯曲的问题
        #   2. 空间对齐 (Alignment)：像素点与 RGB 像素一一对应
        depth_topic = '/camera/aligned_depth_to_color/image_raw'
        
        print(f"Subscribing to:")
        print(f" - RGB:   {rgb_topic}")
        print(f" - Depth: {depth_topic}")
        print("Waiting for synchronized images...")

        # 2. 使用 message_filters 进行时间同步
        # 确保获取的 RGB 和 Depth 是同一时刻的，避免动态场景下的物体错位
        self.rgb_sub = message_filters.Subscriber(self, Image, rgb_topic)
        self.depth_sub = message_filters.Subscriber(self, Image, depth_topic)
        
        # ApproximateTimeSynchronizer 允许微小的时间戳误差 (slop=0.1s)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], 
            queue_size=10, 
            slop=0.1
        )
        self.ts.registerCallback(self.callback)

    def callback(self, rgb_msg, depth_msg):
        try:
            # 3. 处理图像
            # 转换 RGB
            rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
            
            # 转换 Depth
            # 此处的深度图已经是 float 或 uint16，且已去畸变
            depth_img_raw = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
            
            # 统一转换为米 (m)
            if depth_img_raw.dtype == np.uint16:
                depth_image = depth_img_raw.astype(np.float32) / 1000.0
            else:
                depth_image = depth_img_raw

            # 4. 保存并退出
            self.save_images(rgb_image, depth_image)
            
        except Exception as e:
            self.get_logger().error(f"Error processing images: {e}")

    def save_images(self, rgb_image, depth_image):
        save_dir = "src"
        os.makedirs(save_dir, exist_ok=True)
        
        # 此时的深度图已和 RGB 对齐，因此文件名加上 aligned 以示区别
        rgb_path = os.path.join(save_dir, "start_image_aligned.jpg")
        depth_path = os.path.join(save_dir, "start_depth_aligned.npy")
        
        cv2.imwrite(rgb_path, rgb_image)
        np.save(depth_path, depth_image)
        
        print("\n" + "="*40)
        print("✅ Successfully captured synchronized & aligned frames!")
        print(f"RGB Shape:   {rgb_image.shape}")
        print(f"Depth Shape: {depth_image.shape}")
        print(f"Saved to:")
        print(f" - {rgb_path}")
        print(f" - {depth_path}")
        print("="*40)
        print("Note: When generating point cloud, please use the COLOR camera intrinsics!")
        
        # 完成任务，关闭节点
        rclpy.shutdown()
        # 强制退出脚本
        import sys
        sys.exit(0)

def main(args=None):
    rclpy.init(args=args)
    node = ImageCapture()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    except Exception as e:
        print(f"Runtime error: {e}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
