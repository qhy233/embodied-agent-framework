"""Read-only official ROS2 feedback. No command publishers and no local IK."""
import time

def isolated_right_joints(timeout=8):
    """Keep ROS observation outside the SDK's native middleware process."""
    import json, os, subprocess, sys
    from pathlib import Path
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(timeout)],
        capture_output=True,text=True,timeout=timeout+3,env=os.environ.copy())
    if result.returncode:
        raise ValueError('官方ROS状态检查失败：'+(result.stderr or result.stdout)[-1800:])
    return json.loads(result.stdout)

def right_joints(timeout=3):
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from astribot_msgs.msg import RobotJointState
    context=rclpy.get_default_context();rclpy.init(context=context)
    node=rclpy.create_node('touhu_simulation_identity_probe',context=context)
    executor=SingleThreadedExecutor(context=context);executor.add_node(node)
    topic='/astribot_arm_right/joint_space_states';samples=[];last_received=None;count=0
    def receive(msg):
        nonlocal last_received,count
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        count+=1;last_received={'frame':msg.header.frame_id,'age':time.time()-stamp}
        if msg.header.frame_id=='simulation' and -.1<time.time()-stamp<.3:
            samples.append((stamp,list(msg.position)))
    qos=QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE,
                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subscription=node.create_subscription(RobotJointState,topic,receive,qos)
    try:
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            executor.spin_once(timeout_sec=.05)
            if len(samples)>=2 and samples[-1][0]>samples[0][0]:
                publishers=node.get_publishers_info_by_topic(topic)
                if not publishers or any(p.node_name=='_NODE_NAME_UNKNOWN_' for p in publishers):
                    continue  # DDS endpoint names can arrive after data.
                if len(publishers)!=1 or publishers[0].node_name!='astribot_hal_robot_commu':
                    raise ValueError('仿真ROS右臂发布者不唯一或不属于官方HAL；禁止运动：'+str([(p.node_name,list(p.endpoint_gid)) for p in publishers]))
                if time.time()-samples[-1][0]<.3:return samples[-1][1]
        raise ValueError('未收到官方ROS仿真的连续新鲜关节状态：'+str({'count':count,'last':last_received}))
    finally:
        executor.shutdown();node.destroy_node();context.shutdown()

if __name__=='__main__':
    import json,sys
    print(json.dumps(right_joints(float(sys.argv[1]))))
