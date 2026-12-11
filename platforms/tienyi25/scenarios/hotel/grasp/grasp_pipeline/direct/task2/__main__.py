"""CLI for standalone Direct Task 2 pipelines."""
import argparse
from grasp.controllers.direct_based.direct_station import DirectStation
from . import pick_slippers, pick_towel, pick_water_bottles, put_water_bottles

PIPELINES={"pick-water":pick_water_bottles,"put-water":put_water_bottles,"pick-slippers":pick_slippers,"pick-towel":pick_towel}
def main()->int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("pipeline",choices=PIPELINES); parser.add_argument("--allow-blind-water",action="store_true"); parser.add_argument("--use-delta-align",action="store_true",help="apply the first-water runtime delta to slippers or towel"); parser.add_argument("--execute",action="store_true"); args=parser.parse_args()
    kwargs={"station":None,"execute":args.execute}
    if args.pipeline=="pick-water": kwargs["allow_blind"]=args.allow_blind_water
    if args.pipeline in {"pick-slippers","pick-towel"}: kwargs["use_delta"]=args.use_delta_align
    if not args.execute: return PIPELINES[args.pipeline](**kwargs)
    with DirectStation("all") as station:
        kwargs["station"]=station; return PIPELINES[args.pipeline](**kwargs)
if __name__=="__main__": raise SystemExit(main())
