"""Pick-to-throw handoff on the existing worker and existing free-body scene.

This adapter is deliberately local MuJoCo only. No SDK or second worker is made.
"""
import json
import time
import numpy as np
from .throwing.embedded_throw import EmbeddedThrowSession
from .throwing.throw_core import ThrowProfile

# Installed T1 v3 URDF limits, shared with the throwing task. Simulation only.
SIM_VELOCITY_LIMITS = [3.,3.,3.,5.,10.,5.,5.]


def run_throw(controller, robot, keyboard_teleop=False):
    c=controller;s=c.sim
    if s is None or getattr(robot,'sim',None) is not s:
        raise RuntimeError('投箭只允许接管取箭使用的同一个本地仿真实例')
    if not c.state['holding'] or not c._contact(robot):
        raise RuntimeError('交接失败：尚未确认双侧接触与持箭稳定性')
    from .controller import ROOT
    profile=ThrowProfile(**json.loads((ROOT/'config/throw.json').read_text()))
    robot.acquire()
    base=robot.observe()
    with s.lock:
        q=s.d.qpos[s.adr].tolist();grip=s.feedback()[0]
        limits=s.m.jnt_range[s.jids].copy()
    now=time.monotonic()
    session=EmbeddedThrowSession(profile,q,grip,limits[:,0].tolist(),limits[:,1].tolist(),
        SIM_VELOCITY_LIMITS,now,pose=base['right_pose'],arrow_present=True)
    c.update(handoff={'source':'successful_pick','same_simulation':True,'same_free_arrow':True,
        'start_q':q,'start_pose':base['right_pose'],'time':time.time()},throw_state=session.snapshot())
    consumed=-1;previous_phase='';begin=now;max_tick=0.;last=now;planar_started=False
    try:
        while True:
            tick=time.monotonic();max_tick=max(max_tick,tick-last);last=tick
            manual_aim=keyboard_teleop and session.core.status=='aiming'
            obs=c._guard(robot,base,vision=False,allow_base=manual_aim)
            if manual_aim:base=obs
            with c.lock:packet=dict(c.throw_input) if c.throw_input else None
            if packet is not None and packet['seq']>consumed:
                if manual_aim and not packet['enabled']:
                    s.drive_command(packet['y'],-packet['x'])
                    session.feed(0,0,False,False,packet['connected'],packet['stamp'])
                else:
                    if keyboard_teleop:s.drive_stop()
                    session.feed(packet['x'],packet['y'],packet['enabled'],packet['trigger'],packet['connected'],packet['stamp'])
                consumed=packet['seq']
            # Fresh evidence measured here, never re-timestamp a cached image.
            if not session.core.released:
                present=c._contact(robot)
                session.set_arrow(present,time.monotonic())
            if session.core.pending_fire and session.aim is not None and session.aim.ready and abs(session.core.x)<=profile.deadzone and abs(session.core.y)<=profile.deadzone:
                from .planar_throw import run_forward_plane
                planar_started=True
                run_forward_plane(c,robot,session,profile)
                return
            # An early trigger is ignored, never passed through to the legacy
            # elbow-only controller if readiness changes during this tick.
            session.core.pending_fire=False
            with s.lock:
                q=s.d.qpos[s.adr].tolist()
                pose=s.observe()['right_pose']
                command=session.step(time.monotonic(),joints=q,pose=pose)
                if command is not None:
                    if command['kind']=='cartesian':robot.move(command['pose'],base['poses'])
                    else:s.target_q=np.asarray(command['joints'],float)
                    if session.core.released:robot.grip(c.config['gripper_open_q'])
            if session.core.released:
                c.update(holding=False,grip={'position':s.feedback()[0],'abs_torque':0.,'contact':False})
            state=session.snapshot();c.update(throw_state=state)
            phase=state['status']
            if phase!=previous_phase:
                c.phase('throw_'+phase,{'aiming':'投前微调：停稳后触发投掷','swing':'前摆投掷','final_hold':'已发送松爪指令，保持投出末态','done':'投箭动作完成；可张爪退回识别位','aborted':'投箭已中止：'+state['reason']}.get(phase,phase))
                previous_phase=phase
            if command is None or phase=='done':
                if phase!='done':
                    robot.halt()
                    raise RuntimeError('投箭中止：'+state['reason'])
                break
            if time.monotonic()-begin>120:raise RuntimeError('投前控制超过120秒，请重新取箭')
            c.cancel.wait(max(0.,.01-(time.monotonic()-tick)))
    except Exception:
        session.abort('host_stop_or_error');robot.halt()
        if not planar_started:c.update(throw_state=session.snapshot())
        else:
            with c.lock:
                state=dict(c.state.get('throw_state') or {});state.update(status='aborted',aim_ready=False)
                c.state['throw_state']=state
        raise
    finally:
        s.drive_stop()
        c.update(throw_timing={'max_tick_s':max_tick,'elapsed_s':time.monotonic()-begin})
