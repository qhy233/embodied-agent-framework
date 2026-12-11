import pytest
from src.shared_simulation import validate_upstream_url


def test_explicit_pc_service_and_loopback():
    assert validate_upstream_url('http://127.0.0.1:12322/')=='http://127.0.0.1:12322'
    assert validate_upstream_url('http://127.0.0.1:12322')=='http://127.0.0.1:12322'


@pytest.mark.parametrize('url',[
    'http://example.com:12322','http://127.0.0.1:12322/api',
    'http://127.0.0.1:12322/?target=real','http://127.0.0.1:22',
    'http://user:pass@127.0.0.1:12322','http://8.8.8.8:12322',
])
def test_desktop_rejects_other_endpoints(url):
    with pytest.raises(ValueError):validate_upstream_url(url)


def test_desktop_selects_only_official_simulation(monkeypatch):
    from src.desktop_main import configure
    for key in ('TOUHU_TARGET','TOUHU_OFFICIAL_TARGET','TOUHU_UPSTREAM_URL','TOUHU_RUNTIME','TOUHU_BACKEND','TOUHU_CONFIG','TOUHU_SIM_JOINT_BACKEND','TOUHU_OFFICIAL_SCENE_VIEW','TOUHU_OFFICIAL_LOCALIZATION','TOUHU_SCENE_FEEDBACK_URL','ASTRIBOT_ON_SIMULATION_MODE','ROBOT_TYPE','ROS_DOMAIN_ID','RMW_IMPLEMENTATION','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','FASTRTPS_DEFAULT_PROFILES_FILE'):
        monkeypatch.setenv(key,'test-placeholder')
    configure()
    import os
    assert os.environ['TOUHU_TARGET']=='official_sdk'
    assert os.environ['TOUHU_OFFICIAL_TARGET']=='sdk_simulation'
    assert 'TOUHU_UPSTREAM_URL' not in os.environ
    assert os.environ['TOUHU_RUNTIME']=='embedded'
