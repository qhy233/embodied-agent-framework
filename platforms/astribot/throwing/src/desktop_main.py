"""Supervisor entry for the complete Mock RK App, without a PC App service."""
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]

def configure():
    profile=json.loads((ROOT/'config/desktop.json').read_text())
    if profile!={'target':'sdk_simulation','runtime':'embedded'}:
        raise ValueError('桌面入口必须使用RK本地官方仿真完整后端')
    os.environ.pop('TOUHU_UPSTREAM_URL',None)
    os.environ.pop('TOUHU_SCENE_FEEDBACK_URL',None)
    os.environ.pop('ASTRIBOT_ON_SIMULATION_MODE',None)
    os.environ.update(TOUHU_RUNTIME='embedded',TOUHU_TARGET='official_sdk',
        TOUHU_OFFICIAL_TARGET='sdk_simulation',TOUHU_BACKEND='sdk_simulation',
        TOUHU_CONFIG=str(ROOT/'config/pick_sdk_simulation.json'),ROBOT_TYPE='T1',
        TOUHU_SIM_JOINT_BACKEND='ros',TOUHU_OFFICIAL_SCENE_VIEW='1',
        TOUHU_OFFICIAL_LOCALIZATION='yolo_rgbd',TOUHU_SIM_RELAXED_TIMING='1',ROS_DOMAIN_ID='25',
        RMW_IMPLEMENTATION='rmw_fastrtps_cpp',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        FASTRTPS_DEFAULT_PROFILES_FILE=str(ROOT/'config/rk_dds.xml'))

def main():
    # Source installed vendor ROS packages before interpreter startup so native
    # library lookup and generated ROS messages use the RK's ARM64 builds.
    if os.getenv('TOUHU_ROS_BOOTSTRAPPED')!='1':
        import shlex
        setups=['/opt/ros/humble/setup.bash','/opt/astribot_ros/middle_ware/setup.bash','/opt/astribot_ros/software/setup.bash']
        for path in setups:
            if not Path(path).is_file():raise RuntimeError('RK ROS环境缺失：'+path)
        command='; '.join('source '+shlex.quote(p) for p in setups)
        command+='; export TOUHU_ROS_BOOTSTRAPPED=1; exec '+shlex.join([sys.executable,'-m','src.desktop_main',*sys.argv[1:]])
        os.execv('/bin/bash',['bash','-ec',command])
    configure()
    from .main import start
    start()

if __name__=='__main__':main()
