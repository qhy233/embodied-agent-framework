#!/usr/bin/env python3
"""Move one hand TCP by a relative waist-frame X/Y/Z distance using Direct."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys

AGENT_ROOT=Path(__file__).resolve().parents[3]
DIRECT_ROOT=AGENT_ROOT/"grasp/controllers/direct_based"
for path in (AGENT_ROOT,DIRECT_ROOT):
    if str(path) not in sys.path: sys.path.insert(0,str(path))

from direct_station import DirectStation
from state_machine.direct.tcp_utils import wait_for_target

DEFAULT_CONFIG=DIRECT_ROOT/"configuration.toml"

def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand",choices=("left","right"),required=True)
    parser.add_argument("--axis",choices=("x","y","z"),required=True)
    parser.add_argument("--meters",type=float,required=True,help="relative distance in meters")
    parser.add_argument("--max-abs-meters",type=float,default=.60)
    parser.add_argument("--tolerance-m",type=float,default=.01)
    parser.add_argument("--speed",type=float,default=.08)
    parser.add_argument("--acceleration",type=float,default=.08)
    parser.add_argument("--timeout",type=float,default=60.)
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    values=(args.meters,args.max_abs_meters,args.tolerance_m,args.speed,args.acceleration,args.timeout)
    if not all(math.isfinite(v) for v in values): parser.error("numeric arguments must be finite")
    if args.max_abs_meters<=0 or abs(args.meters)>args.max_abs_meters: parser.error("--meters exceeds --max-abs-meters")
    if args.tolerance_m<=0 or args.timeout<=0: parser.error("tolerance and timeout must be positive")
    if not 0<args.speed<=1 or not 0<args.acceleration<=1: parser.error("speed and acceleration must be in (0,1]")
    return args

def main()->int:
    args=parse_args()
    print(f"Direct relative TCP: hand={args.hand} axis={args.axis.upper()} delta={args.meters:+.4f}m")
    print("frame: WAIST_YAW_LINK; current quaternion will be preserved")
    if not args.execute:
        print("dry-run only; add --execute to move the robot")
        return 0
    with DirectStation("pose",args.speed,args.acceleration,args.timeout,args.config.expanduser().resolve()) as station:
        current=[float(v) for v in station.get_end_effector_poses()[args.hand]]
        target=list(current); target["xyz".index(args.axis)]+=args.meters
        print(f"current TCP: {current}")
        print(f"target TCP:  {target}")
        if not station.move_tcp(args.hand,target): raise RuntimeError("Direct relative TCP motion failed")
        actual=wait_for_target(station,args.hand,target,axes="xyz",tolerance_m=args.tolerance_m,timeout_s=args.timeout)
        print(f"reached TCP: {actual}")
    return 0

if __name__=="__main__": raise SystemExit(main())
