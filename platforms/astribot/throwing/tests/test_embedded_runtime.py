import time
import pytest
from src.touhu import deployment_identity as identity

@pytest.fixture
def scene(monkeypatch):
    monkeypatch.setenv('TOUHU_RUNTIME','embedded')
    monkeypatch.setenv('TOUHU_OFFICIAL_TARGET','sdk_simulation')
    monkeypatch.setenv('TOUHU_SIM_JOINT_BACKEND','ros')
    class Scene:
        def joint_sample(self):return self.state
    value=Scene();value.state={'official_joint_feedback':dict(count=3,frame_id='simulation',
        received_monotonic=time.monotonic(),publishers=['astribot_hal_robot_commu'],position=[0]*7)}
    monkeypatch.setattr(identity,'_scene',value)
    return value

def test_live_simulation_needs_no_pid_or_binding_file(scene):
    from src.touhu.sdk_identity import SimulationGuard
    guard=SimulationGuard()
    assert guard.verify()['drivers']=={'source':'official_ros_simulation'}
    guard.check_live()
    assert guard.clients=={}  # No duplicate Link discovery clients.

def test_stale_or_hardware_feedback_still_rejected(scene,monkeypatch):
    feedback=scene.state['official_joint_feedback']
    assert identity.fresh_scene_joints()==[0]*7
    feedback['received_monotonic']=time.monotonic()-1
    with pytest.raises(ValueError):identity.fresh_scene_joints()
    feedback.update(received_monotonic=time.monotonic(),frame_id='hardware')
    with pytest.raises(ValueError):identity.fresh_scene_joints()
    feedback.update(frame_id='simulation',publishers=['another_controller'])
    with pytest.raises(ValueError):identity.fresh_scene_joints()
    feedback.update(publishers=['astribot_hal_robot_commu'])
    monkeypatch.setenv('TOUHU_OFFICIAL_TARGET','hardware')
    with pytest.raises(ValueError):identity.fresh_scene_joints()

def test_embedded_adapter_routes_without_network():
    from src.embedded_official import EmbeddedOfficialRuntime
    class Controller:
        ACTIONS=('sdk_pick_ready',)
        def snapshot(self):return {'mode':'sdk_simulation'}
        def action(self,name,payload):return {'name':name,'payload':payload}
    runtime=object.__new__(EmbeddedOfficialRuntime);runtime.controller=Controller()
    assert runtime._local_request('/api/state/snapshot')['touhu']['mode']=='sdk_simulation'
    assert runtime._local_request('/api/actions')['actions']==[{'id':'sdk_pick_ready'}]
    assert runtime._local_request('/api/actions/sdk_pick_ready',{'confirmed':True})['payload']=={'confirmed':True}
    with pytest.raises(ValueError):runtime._local_request('http://127.0.0.1:12322/api/actions')


def test_camera_received_clock_and_duplicate_packets(monkeypatch):
    import threading
    from src.touhu.official_scene import OfficialScene
    scene=object.__new__(OfficialScene);scene.lock=threading.Lock();scene.frames={}
    packet={'format':'jpeg','data':b'jpeg','seq':1,'timestamp':1.0}
    scene._frame('left_wrist_rgbd',packet)
    frame=scene.frames['left_wrist_rgbd']
    assert frame['timestamp']==1.0  # Preserve sensor clock for diagnostics.
    assert abs(frame['received_at']-time.time())<.1
    scene._frame('left_wrist_rgbd',packet)
    assert scene.frames['left_wrist_rgbd'] is frame
    scene._frame('left_wrist_rgbd',{**packet,'seq':2,'timestamp':2.0})
    assert scene.frames['left_wrist_rgbd']['seq']==2


def test_sdk_read_start_does_not_wait_for_duplicate_ros_probe(scene):
    from src.touhu.sdk_identity import SimulationGuard
    scene.state['official_joint_feedback']=None
    guard=SimulationGuard()
    guard.verify();guard.check_live()
    # Actual motion preflight still rejects missing simulation feedback.
    with pytest.raises(ValueError):identity.fresh_scene_joints()
