import numpy as np
from src.touhu.hold import HoldMonitor

def test_requires_baseline():
    assert HoldMonitor().measure([0,0,0],[0,0,1]) is None

def test_translation_slip_and_release():
    h=HoldMonitor();h.latch([0,0,0],[0,0,1])
    assert h.measure([.001,0,0],[0,0,1])['stable']
    assert not h.measure([.005,0,0],[0,0,1])['stable']
    h.reset();assert h.measure([0,0,0],[0,0,1]) is None

def test_arrow_rotation_even_without_translation_is_slip():
    h=HoldMonitor();h.latch([0,0,0],[0,0,1]);a=np.deg2rad(5)
    s=h.measure([0,0,0],[np.sin(a),0,np.cos(a)])
    assert not s['stable'] and abs(s['angle_deg']-5)<1e-6

def test_invalid_pose_never_passes():
    h=HoldMonitor();h.latch([0,0,0],[0,0,1])
    assert not h.measure([0,0,0],[0,0,0])['stable']
    assert not h.measure([float('nan'),0,0],[0,0,1])['stable']
