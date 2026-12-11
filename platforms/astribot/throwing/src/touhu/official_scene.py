"""Telemetry and explicit pre-round scene reset through the official simulator's HAL cameras and ROS TF.

Object TF is simulation ground truth, never presented as camera detection or
hardware calibration. Robot motion never passes through this module; no local physics or IK.
"""
import base64
import json
import os
import queue
from pathlib import Path
import xml.etree.ElementTree as ET
import threading
import time
from collections import deque
import numpy as np
from .perception import pose_matrix


# HAL camera transport is a simulator driver, not a Supervisor Meta.
HAL_CAMERA_SERVICE='hal/camera/sim/mujoco'

class OfficialScene:
    def __init__(self):
        self.relaxed_timing=os.getenv('TOUHU_SIM_RELAXED_TIMING')=='1'
        self.grasp_local = self.model_grasp_site()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.arrow = None
        self.tool = None
        self.payload_pair = None
        self.frames = {}
        self.depth_frames = deque(maxlen=12)
        self.tool_history = deque(maxlen=300)
        self.error = None
        self.joint_feedback = None
        self.chassis = None
        self.chassis_max_yaw = 0.
        self.reset_epoch = 0
        self.reset_requests = queue.Queue()
        self.history = deque(maxlen=1000)
        self.thread = threading.Thread(target=self._loop, name='official-scene-readonly', daemon=True)
        if __import__('os').getenv('TOUHU_RUNTIME')=='embedded':
            from .deployment_identity import register_scene
            register_scene(self)
        self.thread.start()

    @staticmethod
    def model_grasp_site():
        """Scene site used ONLY for physical validation, never vision targets."""
        scene=Path(__file__).resolve().parents[2]/'sim/official/scene_kinematic.xml'
        site=ET.parse(scene).find(".//site[@name='arrow_grasp']")
        return np.r_[np.array(site.get('pos').split(),float),1.]

    def _loop(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        # Vendor ROS interface (apt/system overlay), not a PyPI dependency.
        from importlib import import_module
        TFMessage=import_module('tf2_msgs.msg').TFMessage
        from sensor_msgs.msg import Image
        from astribot_msgs.srv import RawRequest
        from std_srvs.srv import Empty
        from astribot_msgs.msg import RobotJointState
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from astribot_link import connect
        from .sdk_identity import SimulationGuard, validate_local_driver
        context = rclpy.get_default_context(); node = executor = camera = None
        embedded=os.getenv('TOUHU_RUNTIME')=='embedded'
        camera_guard = None if embedded else SimulationGuard()
        try:
            if embedded:
                from .deployment_identity import require_simulation_mode
                require_simulation_mode()
                # Subscribe directly to the simulator HAL; private discovery
                # metadata and a captured process ID are not camera prerequisites.
                camera=connect(HAL_CAMERA_SERVICE,timeout=5)
                identity={'source':'official_ros_simulation'}
            else:
                metadata = camera_guard.service_metadata(HAL_CAMERA_SERVICE)
                camera = camera_guard.clients[HAL_CAMERA_SERVICE]
                identity = validate_local_driver(metadata)
            for name in ['left_wrist_rgbd']:
                # Official renderer swaps wrist publish names; left_wrist is
                # the model's right camera. No image or extrinsic guessing.
                camera.subscribe('frames/' + name, callback=lambda data, n=name: self._frame(n, data))
            rclpy.init(context=context)
            node = rclpy.create_node('touhu_official_scene_reader', context=context)
            executor = SingleThreadedExecutor(context=context); executor.add_node(node)
            def depth_frame(msg):
                if msg.encoding!='32FC1' or msg.header.frame_id!='simulation':return
                dtype=np.dtype('>f4' if msg.is_bigendian else '<f4')
                a=np.ndarray((msg.height,msg.width),dtype=dtype,buffer=bytes(msg.data),strides=(msg.step,4)).astype(np.float32)
                stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
                with self.lock:self.depth_frames.append({'depth':a,'sim_stamp':stamp,'received_at':time.time()})
            node.create_subscription(Image,'/astribot_whole_body/camera/left_wrist_rgbd/depth',depth_frame,qos_profile_sensor_data)
            reset_client=node.create_client(RawRequest,'/simulation/reset_object_pose')
            world_reset_client=node.create_client(Empty,'/simulation/reset')
            joint_count=0;last_joint_stamp=0
            def joints(msg):
                nonlocal joint_count,last_joint_stamp
                stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
                if msg.header.frame_id!='simulation' or stamp<=last_joint_stamp:return
                joint_count+=1;last_joint_stamp=stamp
                publishers=node.get_publishers_info_by_topic('/astribot_arm_right/joint_space_states')
                with self.lock:self.joint_feedback={'position':list(msg.position),'stamp':stamp,
                    'count':joint_count,'publishers':[p.node_name for p in publishers],'identity':identity,
                    'frame_id':msg.header.frame_id,'received_monotonic':time.monotonic()}
            node.create_subscription(RobotJointState,'/astribot_arm_right/joint_space_states',joints,
                QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            def chassis(msg):
                if msg.header.frame_id!='simulation' or len(msg.position)!=3:return
                value={'position':list(msg.position),'stamp':msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,'received_at':time.time()}
                with self.lock:
                    self.chassis=value
                    self.chassis_max_yaw=max(self.chassis_max_yaw,abs(value['position'][2]))
            node.create_subscription(RobotJointState,'/astribot_chassis/joint_space_states',chassis,
                QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            def receive(msg):
                for t in msg.transforms:
                    if t.child_frame_id not in ('touhu_arrow','arm_right_tool_cam') or t.header.frame_id != '/simulation':
                        continue
                    p, q = t.transform.translation, t.transform.rotation
                    stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
                    value = {'pose': [p.x,p.y,p.z,q.x,q.y,q.z,q.w],
                             'sim_stamp': stamp, 'received_at': time.time()}
                    with self.lock:
                        if t.child_frame_id=='arm_right_tool_cam':
                            self.tool=value;self.tool_history.append(value)
                            self._pair_payload()
                            continue
                        if self.arrow and stamp < self.arrow['sim_stamp']-.5:
                            self.history.clear()  # official simulation reset epoch
                            self.reset_epoch += 1
                            self.chassis_max_yaw = 0.
                            self.tool_history.clear();self.depth_frames.clear();self.payload_pair=None
                        elif self.arrow and stamp <= self.arrow['sim_stamp']:continue
                        self.arrow = value; self.history.append(value)
                        self._pair_payload()
            node.create_subscription(TFMessage, '/tf', receive, qos_profile_sensor_data)
            last_check = 0
            while not self.stop.is_set():
                executor.spin_once(timeout_sec=.01)
                try:command=self.reset_requests.get_nowait()
                except queue.Empty:command=None
                if command:
                    try:
                        if not embedded:validate_local_driver(identity)
                        if time.monotonic()>command['deadline']:raise RuntimeError('Scene reset request expired')
                        whole=command.get('whole_scene',False)
                        client=world_reset_client if whole else reset_client
                        if not client.service_is_ready():raise RuntimeError('Official scene reset unavailable')
                        if whole:request=Empty.Request()
                        else:
                            request=RawRequest.Request();request.request=json.dumps({'touhu_arrow':command['pose']})
                        future=client.call_async(request)
                        def completed(f,c=command):
                            try:
                                result=f.result()
                                response='accepted' if c.get('whole_scene') else result.response
                                if not c.get('whole_scene') and not response.startswith('Processed data:'):raise RuntimeError(response)
                                c['response']=response
                            except Exception as exc:c['error']=str(exc)
                            finally:c['done'].set()
                        future.add_done_callback(completed)
                    except Exception as exc:command['error']=str(exc);command['done'].set()
                if not embedded and time.monotonic()-last_check > .5:
                    validate_local_driver(identity)
                    last_check = time.monotonic()
        except Exception as exc:
            with self.lock:self.error = str(exc)
        finally:
            if executor:executor.shutdown()
            if node:node.destroy_node()
            if context.ok():rclpy.shutdown()
            if camera_guard:camera_guard.close()
            elif camera:camera.close()

    def _frame(self, name, data):
        if not isinstance(data, dict) or data.get('format') not in ('jpeg', 'jpg'):
            return
        if not isinstance(data.get('data'), bytes):return
        with self.lock:
            previous=self.frames.get(name)
            if previous and (data.get('seq'),data.get('timestamp')) == (previous.get('seq'),previous.get('timestamp')):
                return  # Replayed packets do not refresh liveness.
            self.frames[name] = {**data,'received_at':time.time(),'received_monotonic':time.monotonic()}

    def joint_sample(self):
        # Control ticks need only feedback, not JPEG/base64 copies of both views.
        with self.lock:
            return {'scene_telemetry_error':self.error,
                    'official_joint_feedback':dict(self.joint_feedback) if self.joint_feedback else None}

    def snapshot(self):
        with self.lock:
            wrist = self.frames.get('left_wrist_rgbd', {})
            return {'preview': base64.b64encode(wrist.get('data', b'')).decode(),
                    'simulation': {'backend': 'official_sdk_wbc',
                        'preview_stamp': wrist.get('received_at'),
                        'frame_id': wrist.get('seq'),
                        'time_s': (self.arrow or {}).get('sim_stamp'),
                        'source': 'official_simulator_hal_and_tf'},
                    'scene_telemetry_error': self.error,
                    'official_reset_epoch': self.reset_epoch,
                    'official_chassis_max_yaw': self.chassis_max_yaw,
                    'official_joint_feedback': self.joint_feedback, 'official_chassis_feedback': self.chassis}

    def object_pose(self):
        with self.lock:
            if self.error:raise RuntimeError(self.error)
            value = dict(self.arrow) if self.arrow else None
        if not value or (not getattr(self,'relaxed_timing',False) and time.time()-value['received_at'] > .25):
            raise RuntimeError('官方仿真箭矢TF未更新；禁止使用旧场景坐标')
        return value

    def _pair_payload(self):
        # Both measurements come from the same official physics timestamp.
        # Comparing remote SDK FK to a different TF instant can look like slip.
        if self.arrow and self.tool and abs(self.arrow['sim_stamp']-self.tool['sim_stamp'])<.001:
            point=pose_matrix(self.arrow['pose'])@self.grasp_local
            self.payload_pair={'relative':(np.linalg.inv(pose_matrix(self.tool['pose']))@point)[:3],
                               'received_at':min(self.arrow['received_at'],self.tool['received_at'])}

    def payload_relative(self):
        with self.lock:
            pair=self.payload_pair
            if self.error:raise RuntimeError(self.error)
            if not pair or (not getattr(self,'relaxed_timing',False) and time.time()-pair['received_at']>.25):
                raise RuntimeError('同一物理时刻的箭矢/夹爪TF未就绪')
            return pair['relative'].copy()

    def grasp_point(self):
        value = self.object_pose()
        point = (pose_matrix(value['pose']) @ self.grasp_local)[:3]
        return (self.world_to_chassis() @ np.r_[point,1])[:3]

    def world_to_chassis(self):
        # SDK chassis origin has the verified 35 mm model-world Z offset.
        # XY/yaw must follow official base feedback after any chassis movement.
        # Joint headers use wall time while TF uses simulation time; freshness
        # uses reception time, and RGB-D localization also requires a still wrist.
        with self.lock:
            base=dict(self.chassis) if self.chassis else None
            max_yaw=getattr(self,'chassis_max_yaw',0.)
        if not base or (not getattr(self,'relaxed_timing',False) and time.time()-base['received_at']>.25):
            raise RuntimeError('官方底盘位姿未更新，禁止发布抓点')
        x,y,yaw=base['position']
        # Official kinematic chassis publishes integrated BODY displacement,
        # not world XY. This distance experiment permits straight retreat only.
        if max(max_yaw,abs(yaw))>.001:
            raise RuntimeError('底盘发生转向，需要世界底盘TF后才能恢复三维定位')
        if not np.isfinite([x,y,yaw]).all():raise RuntimeError('官方底盘位姿无效')
        T=pose_matrix([x,y,.035,0,0,np.sin(yaw/2),np.cos(yaw/2)])
        return np.linalg.inv(T)

    def stationary_rgbd(self):
        """Independent RGB/depth transports are usable only during a verified still interval.

        Both official products share the same optical raster and mount correction.
        Their timestamps use different clocks; do not claim exact frame pairing.
        No arrow pose enters image localization.
        """
        import cv2
        from .perception import Frame
        now=time.time()
        with self.lock:
            if self.error:raise RuntimeError(self.error)
            rgb=self.frames.get('left_wrist_rgbd')
            depth=self.depth_frames[-1] if self.depth_frames else None
            history=list(self.tool_history)
        if not rgb or not depth or not history:raise RuntimeError('等待官方右腕彩色图、深度图和工具位姿')
        if time.monotonic()-rgb.get('received_monotonic',0)>.35 or now-depth['received_at']>.25 or now-history[-1]['received_at']>.25:
            raise RuntimeError('官方RGB-D或工具位姿过期')
        pose=history[-1]
        if abs(pose['sim_stamp']-depth['sim_stamp'])>.25:raise RuntimeError('深度图与当前仿真时刻相差过大')
        window=[h for h in history if h['received_at']>=now-.5]
        if not window or window[-1]['received_at']-window[0]['received_at']<.35:raise RuntimeError('等待右腕停稳后定位')
        positions=np.array([h['pose'][:3] for h in window]);quats=np.array([h['pose'][3:] for h in window])
        if np.max(np.linalg.norm(positions-positions[-1],axis=1))>.0015 or np.min(abs(quats@quats[-1]))<.99995:
            raise RuntimeError('右腕尚未停稳；暂停发布三维抓点')
        image=cv2.imdecode(np.frombuffer(rgb['data'],np.uint8),cv2.IMREAD_COLOR)
        if image is None or image.shape[:2]!=depth['depth'].shape:raise RuntimeError('官方RGB-D栅格不一致')
        transform=self.world_to_chassis() @ pose_matrix(pose['pose'])
        return Frame(image,depth['depth'],rgb['received_at'],rgb['seq']),transform

    def reset_simulation_for_new_round(self,guard=lambda:None):
        """Explicit simulation-only episode reset, confirmed by a new TF clock epoch.

        The official service resets physics, chassis odometry and camera workers.
        Never infer completion merely from the Empty service acknowledgement.
        """
        with self.lock:epoch=self.reset_epoch
        command={'whole_scene':True,'deadline':time.monotonic()+3,'done':threading.Event()}
        self.reset_requests.put(command)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            guard()
            if command.get('error'):raise RuntimeError(command['error'])
            with self.lock:
                changed=self.reset_epoch>epoch
                base=dict(self.chassis) if self.chassis else None
            if command['done'].is_set() and changed and base and time.time()-base['received_at']<.25 and np.linalg.norm(base['position'])<.002:
                return self.reset_epoch
            time.sleep(.02)
        raise RuntimeError('官方整场景重置未得到新时钟和底盘归零反馈')

    def complete_simulation_reset(self,epoch,confirmed_base=None):
        """Drop pre-reset/in-flight yaw samples only after the new base settles."""
        with self.lock:
            base=confirmed_base if confirmed_base is not None else (self.chassis or {}).get('position')
            if epoch!=self.reset_epoch or base is None or not np.isfinite(base).all() or np.linalg.norm(base)>.001:
                raise RuntimeError('重置坐标周期或底盘归零尚未确认')
            self.chassis_max_yaw=abs(base[2])

    def reset_arrow_for_new_round(self):
        """Official scene setup service, allowed ONLY before grasp starts."""
        scene=Path(__file__).resolve().parents[2]/'sim/official/scene_kinematic.xml'
        body=ET.parse(scene).getroot().find(".//body[@name='touhu_arrow']")
        pose=[float(x) for x in (body.get('pos')+' '+body.get('quat')).split()]
        command={'pose':pose,'deadline':time.monotonic()+3,'done':threading.Event()}
        self.reset_requests.put(command)
        if not command['done'].wait(4):raise RuntimeError('Official scene reset timed out')
        if command.get('error'):raise RuntimeError(command['error'])
        # Response acknowledges queueing; actual TF must subsequently confirm it.
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            value=self.object_pose()
            if np.linalg.norm(np.asarray(value['pose'][:3])-pose[:3])<.02:return
            time.sleep(.02)
        raise RuntimeError('Official scene reset was not observed in object TF')

    def close(self):
        self.stop.set(); self.thread.join(timeout=3)
