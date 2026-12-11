"""Complete RK runtime: UI, YOLO and SDK/WBC share one App process."""
from .official_runtime import OfficialRuntime

class EmbeddedOfficialRuntime(OfficialRuntime):
    def __init__(self):
        from .touhu.controller import PickController
        self.controller=PickController(mode='sdk_simulation')
        super().__init__('sdk_simulation',transport=self._local_request)

    def _local_request(self,path,payload=None):
        if path=='/api/state/snapshot':return {'touhu':self.controller.snapshot()}
        if path=='/api/actions':return {'actions':[{'id':n} for n in self.controller.ACTIONS]}
        prefix='/api/actions/'
        if path.startswith(prefix):return self.controller.action(path[len(prefix):],payload or {})
        raise ValueError('Unknown embedded action route')

    def _read(self):
        value=super()._read()
        if value.get('scene_telemetry_error'):
            raise ValueError(value['scene_telemetry_error'])
        return value

    def snapshot(self):
        import os,socket
        value=super().snapshot()
        raw=self.controller.snapshot()
        value['rk_runtime']={'host':socket.gethostname(),'pid':os.getpid(),'embedded':True,
            'pc_app_required':False,'sdk_connection':raw.get('sdk_connection'),
            'scene_error':raw.get('scene_telemetry_error'),
            'joint_feedback_count':(raw.get('official_joint_feedback') or {}).get('count'),
            'phase':raw.get('phase')}
        return value

    def close(self):
        try:super().close()
        finally:self.controller.shutdown()
