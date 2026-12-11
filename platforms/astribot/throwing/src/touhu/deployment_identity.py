"""Live ROS simulation feedback for the RK App; no per-process binding file."""
import os
import time

_scene=None

def require_simulation_mode():
    if os.getenv('TOUHU_OFFICIAL_TARGET')!='sdk_simulation' or os.getenv('TOUHU_SIM_JOINT_BACKEND')!='ros':
        raise ValueError('桌面入口仅支持官方ROS仿真')

def register_scene(scene):
    global _scene
    _scene=scene

def fresh_scene_joints():
    require_simulation_mode()
    if _scene is None:raise ValueError('Official scene reader not initialized')
    state=_scene.joint_sample();f=state.get('official_joint_feedback') or {}
    # Frames are accepted only from the official ROS simulation stream. Use
    # reception time: the PC and RK need not have exactly synchronized clocks.
    if (state.get('scene_telemetry_error') or f.get('count',0)<2
        or f.get('frame_id')!='simulation'
        or f.get('publishers')!=['astribot_hal_robot_commu']
        or not 0<=time.monotonic()-f.get('received_monotonic',0)<.3):
        raise ValueError('官方ROS仿真反馈未就绪、过期或发布者不唯一')
    return f['position']
