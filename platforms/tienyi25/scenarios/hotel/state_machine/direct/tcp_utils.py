"""Small TCP verification helpers shared by Direct state machines."""
from __future__ import annotations
import time

def wait_for_target(controller,hand,target,*,axes,tolerance_m,timeout_s):
 if not axes or any(axis not in "xyz" for axis in axes):raise ValueError("axes must contain x/y/z")
 indices=[(axis,"xyz".index(axis)) for axis in dict.fromkeys(axes)];deadline=time.monotonic()+float(timeout_s);latest=None;errors={}
 while time.monotonic()<deadline:
  latest=controller.get_end_effector_poses()[hand];errors={axis:abs(float(latest[i])-float(target[i])) for axis,i in indices}
  if all(error<=tolerance_m for error in errors.values()):return latest
  time.sleep(.1)
 raise RuntimeError(f"TCP did not reach target: actual={None if latest is None else latest[:3]}, target={list(target[:3])}, errors={errors}")
