"""Keyboard interaction on the existing official SDK worker; simulation only."""
import time
import numpy as np

RADIUS=.15
INPUT_TIMEOUT=.35
BASE_SPEED=.06
YAW_SPEED=.20
ARM_SPEED=.02


def packet(payload):
    if payload.get('input_source') not in ('keyboard','screen'):raise ValueError('仅接受仿真按钮或键盘输入')
    seq=payload.get('seq')
    if type(seq) is not int or seq<0:raise ValueError('输入序号无效')
    values=[]
    for key in ('forward','turn','lateral','vertical'):
        value=payload.get(key,0.) if key=='vertical' else payload.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or abs(value)>1:
            raise ValueError(key+' 必须在[-1,1]内')
        values.append(float(value))
    return seq,values


def target_pose(origin,offset,direction,dt):
    offset=float(np.clip(offset+direction*ARM_SPEED*min(max(dt,0),.03),-RADIUS,RADIUS))
    target=np.array(origin,float).copy();target[1]+=offset
    return target,offset


def target_pose_2d(origin,offset,direction,dt):
    offset=np.asarray(offset,float)+np.asarray(direction,float)*ARM_SPEED*min(max(dt,0),.03)
    length=float(np.linalg.norm(offset))
    if length>RADIUS:offset*=RADIUS/length
    target=np.array(origin,float).copy();target[1:3]+=offset
    return target,offset


def run(controller,robot):
    if controller.mode!='sdk_simulation' or robot.identity is None:
        raise RuntimeError('按钮互动仅允许已核验的官方仿真')
    robot.acquire();b=robot.bot;b.set_head_follow_effector(False)
    if b.set_wbc_tracking_weights(100.,100.,100.)!='success':raise RuntimeError('WBC权重设置失败')
    held=robot.observe();origin=controller.teleop_origin
    target=np.array(held['right_pose']);offset=np.array([controller.teleop_offset,getattr(controller,'teleop_vertical',0.)])
    if origin is not None:target,offset=target_pose_2d(origin,offset,[0,0],0)
    holding=bool(controller.state['holding'])
    if holding and controller.teleop_payload is None:
        # Separate interaction-phase reference; the earlier hold-test drift is
        # retained in its report, never overwritten as a stable grasp result.
        controller.teleop_payload=controller.official_scene.payload_relative()
    reference=controller.teleop_payload
    velocity=np.zeros(3);started=last=time.monotonic();idle_since=None;previous_mode=None
    controller.phase('sdk_teleop','按钮互动：底盘驾驶与末端上下左右微调')
    try:
        while not controller.quit.is_set() and not controller.cancel.is_set():
            now=time.monotonic();dt=min(.03,max(0,now-last));last=now
            if now-started>600:raise RuntimeError('本次按钮互动已达10分钟，请松键后重新开始')
            obs=robot.observe()
            with controller.lock:p=controller.teleop_input
            fresh=p is not None and 0<=now-p['received_at']<INPUT_TIMEOUT
            forward,turn,lateral,vertical=((*p['values'],0.)[:4] if fresh else (0.,0.,0.,0.))
            if (lateral or vertical) and (origin is None or not holding):raise RuntimeError('请先完成取箭并进入准备位，再微调末端')
            active=bool(forward or turn or lateral or vertical)
            idle_since=None if active else (now if idle_since is None else idle_since)
            drift=None
            if holding:
                drift=float(np.linalg.norm(controller.official_scene.payload_relative()-reference))
                if drift>.03:raise RuntimeError('互动期间箭矢相对夹爪移动超过3厘米，已停止')
            if lateral or vertical:
                # Base and arm streams never fight: stop the base first.
                if previous_mode!='aim':b.set_joints_velocity([b.chassis_name],[[0.,0.,0.]])
                velocity[:]=0
                if np.linalg.norm(obs['base_velocity'])<.005:
                    if previous_mode!='aim':b.reset_wbc_first_loop()
                    actual=np.array(obs['right_pose']);error=float(np.linalg.norm(actual[:3]-target[:3]))
                    if error>.03:raise RuntimeError('WBC末端跟随误差超过3厘米')
                    if np.linalg.norm(actual[:3]-np.array(origin[:3]))>RADIUS+.005:
                        raise RuntimeError('实际末端超出15厘米调整范围')
                    target,offset=target_pose_2d(origin,offset,[lateral,vertical],dt if error<.006 else 0)
                    b.set_cartesian_pose(robot.parts,[held['poses'][0],held['poses'][1],target.tolist()],
                        control_way='direct',use_wbc=True,add_default_torso=False,dt=.02)
                    previous_mode='aim'
                mode='aim'
            else:
                wanted=np.array([forward*BASE_SPEED,0.,turn*YAW_SPEED])
                # Ramp starts/turns; a released or stale key sends zero now.
                velocity=np.clip(wanted,velocity-np.array([.15,.15,.5])*dt,velocity+np.array([.15,.15,.5])*dt) if active else np.zeros(3)
                b.set_joints_velocity([b.chassis_name],[velocity.tolist()])
                mode='drive' if active else 'holding';previous_mode='drive'
            controller.teleop_offset=float(offset[0]);controller.teleop_vertical=float(offset[1])
            controller.update(official_teleop={'active':True,'mode':mode,'origin':origin,
                'target_offset_m':float(offset[0]),'target_vertical_m':float(offset[1]),
                'target_radius_m':float(np.linalg.norm(offset)),
                'actual_vertical_m':float(obs['right_pose'][2]-origin[2]) if origin else None,'actual_offset_m':float(obs['right_pose'][1]-origin[1]) if origin else None,
                'radius_m':RADIUS,'base_feedback':obs['base'],'base_velocity':obs['base_velocity'],
                'input_fresh':fresh,'payload_drift_since_interaction_m':drift})
            if idle_since is not None and now-idle_since>.6:break
            controller.quit.wait(max(0,.02-(time.monotonic()-now)))
        if controller.cancel.is_set():controller.phase('stopped','键盘控制已停止，夹爪保持当前状态')
        else:controller.phase('ready45' if origin is not None and holding else 'sdk_ready','已停止移动，可继续按WASD或J/K')
    finally:
        try:b.set_joints_velocity([b.chassis_name],[[0.,0.,0.]])
        finally:
            robot.halt()
            state=dict(controller.state.get('official_teleop') or {});state['active']=False
            controller.update(official_teleop=state)
