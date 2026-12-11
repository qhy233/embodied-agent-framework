"""Initial shop motion CLI. Preview by default; execution must be explicitly selected."""
import argparse
import json
from pathlib import Path

from .motion import ShopGraspMotion
from .robot import MoveItRobot
from .vision import capture_product_input, observe_product


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['inspect','capture','observe','approach','withdraw'])
    parser.add_argument('--arm', choices=['left','right'], default='left')
    parser.add_argument('--target', type=Path)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--product-id', type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.task=='approach' and args.target is None:
        parser.error('approach 需要 --target 感知结果.json')
    if args.task in ('inspect','capture','observe') and (args.execute or args.plan_only):
        parser.error('inspect/capture/observe 不发送动作')
    if args.task=='observe' and args.product_id is None:
        parser.error('observe 需要 --product-id 商品整数序号')
    if args.task!='observe' and args.product_id is not None:
        parser.error('--product-id 仅用于 observe')
    settings = json.loads(args.config.read_text(encoding='utf-8'))
    with MoveItRobot(args.arm, settings) as robot:
        if args.task=='inspect':
            report = robot.inspect()
        elif args.task=='capture':
            report = capture_product_input(robot,settings)
        elif args.task=='observe':
            report = observe_product(robot,settings,args.product_id)
        else:
            motion = ShopGraspMotion(robot, settings)
            if args.task=='approach':
                report = motion.approach(json.loads(args.target.read_text(encoding='utf-8')),
                                         execute=args.execute, plan_only=args.plan_only)
            else:
                report = motion.withdraw(execute=args.execute, plan_only=args.plan_only)
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.write_text(content+'\n', encoding='utf-8')
    print(content)


if __name__=='__main__':
    main()
