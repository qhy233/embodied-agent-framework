"""Operator-run slow product grasp test; execution requires --execute."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

import numpy as np

from .geometry import pose, withdrawal_geometry
from .motion import ShopGraspMotion
from .robot import MoveItRobot
from .vision import observe_product, write_json


def web_status(settings):
    with urllib.request.urlopen(settings['web_status_url'],timeout=settings['service_timeout_s']) as response:
        return json.load(response)


def confirm(message):
    if input(message+' 输入 yes 继续，其他输入退出：').strip().lower()!='yes':
        raise RuntimeError('操作者结束测试；不自动松爪或回位')


def announce_step(message):
    print('连续执行：',message)


def describe_selection(perception):
    print('识别状态：',perception['status'],'；选中候选：',perception.get('selected_candidate_id'))
    for candidate in perception.get('candidates',[]):
        print('候选',candidate['candidate_id'],'表面深度（米）：',candidate.get('surface_depth_m'),
              '像素：',candidate.get('pixel_uv'),'通道内：',candidate.get('in_grasp_corridor'))
    if 'grasp_corridor_x_px' in perception:
        print('选取区域横向像素：',perception['grasp_corridor_x_px'])
    print('标注图（红十字为选中点）：',perception.get('preview'))


def plan_product_approach(robot, settings, test, report, plan_key, output):
    side = test.get('target_side', 'center')
    selection = {'target_side': side} if side != 'center' else {}
    perception = observe_product(robot, settings, test['product_id'], **selection)
    report['target_side'] = side
    report['observation'] = perception
    write_json(output, report)
    describe_selection(perception)
    motion = ShopGraspMotion(robot, settings)
    report[plan_key] = motion.approach(perception, plan_only=True)
    write_json(output, report)
    return motion, perception


def close_right(settings,test):
    before=web_status(settings)
    if before['dry_run'] or not before['motion_allowed'] or before['active_task'] is not None:
        raise RuntimeError('网页真实运动不可用或已有任务；未发送夹爪命令')
    previous=before['state']['grippers']['right']['sample_time']
    url=urllib.parse.urljoin(settings['web_status_url'],'/api/motion/gripper')
    request=urllib.request.Request(url,data=json.dumps({'side':'right','position':test['right_close_position']}).encode(),
                                   headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(request,timeout=settings['service_timeout_s']) as response:
        result=json.load(response)
    if not result.get('sent'):
        raise RuntimeError('网页未确认发送夹爪目标；不继续抬升')
    started=time.monotonic()
    deadline=started+test['gripper_feedback_timeout_s']
    while time.monotonic()<deadline:
        status=web_status(settings)
        grip=status['state']['grippers']['right']
        if (grip['sample_time']>previous and grip['age_seconds']<=settings['feedback_max_age_s']
                and time.monotonic()-started>=test['gripper_observe_seconds']):
            return {'command':result,'feedback':grip,'settings':status['gripper_settings']['right']}
        time.sleep(0.1)
    raise TimeoutError('闭爪后没有得到新鲜反馈；不自动重发，不继续抬升')


def run_test(robot,settings,test,*,execute,output,ask=confirm):
    close_position = test.get('right_close_position')
    if execute and close_position is None:
        raise ValueError('该商品缺少右夹爪闭合目标，请提供 --close-position')
    report={'execution_requested':execute,'completed':False,'product_id':test['product_id'],
            'right_close_position':close_position}
    motion, perception = plan_product_approach(robot, settings, test, report, 'approach_plan', output)
    status=web_status(settings)
    report['right_gripper_settings']=status['gripper_settings']['right']
    write_json(output,report)
    print('机身表面点：',perception['wall_base_xyz_m'])
    print('表面到 TCP 偏置（米）：',report['approach_plan']['surface_to_tcp_offset_m'])
    print('MoveIt速度比例：', settings['moveit_velocity_scale'],
          '闭合目标：', '待设置' if close_position is None else f'{close_position:.0%}')
    print('夹爪力度/速度沿用网页当前设置：',report['right_gripper_settings'])
    print('右夹爪当前开合：',status['state']['grippers']['right']['position']*100,'%')
    if not execute:
        print('仅识别和规划，未执行。现场测试需显式加入 --execute。')
        return report
    if status['dry_run'] or not status['motion_allowed'] or status.get('active_task') is not None:
        raise RuntimeError('网页真实运动不可用或已有活动任务')
    ask('确认选中的商品、横移及前进路线有空间、右夹爪已张开，商品和底盘未移动。')
    report['approach']=motion.approach(perception,execute=True)
    write_json(output,report)
    ask(f"接近已完成。确认两指已包围可夹持部位，将右夹爪闭合到 {test['right_close_position']*100:g}%。")
    report['close']=close_right(settings,test)
    write_json(output,report)
    print('闭爪反馈（位置/电流不等于夹稳证明）：',report['close']['feedback'])
    ask('请现场确认商品已夹稳、上方及退出方向有空间，再执行抬升和水平退出。')
    report['withdraw']=motion.withdraw(execute=True)
    report['completed']=True
    write_json(output,report)
    print('测试完成，保持当前位置和夹爪，不自动松爪或回准备位姿。记录：',output)
    return report


def run_stage(stage,robot,settings,test,*,execute,output,ask=confirm):
    """One requested stage only; no automatic next stage or implicit extra lift."""
    report={'stage':stage,'execution_requested':execute,'completed':False}
    if stage=='approach':
        motion, perception = plan_product_approach(robot, settings, test, report, 'plan', output)
        print('表面到 TCP 偏置（米）：',report['plan']['surface_to_tcp_offset_m'],
              '；预计前进（米）：',report['plan']['forward_distance_m'])
        print('本次目标：',perception['wall_base_xyz_m'])
        if execute:
            status = web_status(settings)
            if status['dry_run'] or not status['motion_allowed'] or status['active_task'] is not None:
                raise RuntimeError('网页真实运动不可用或已有活动任务')
            ask('只执行对准和接近。请确认选中的目标、横移及前进路线有空间、夹爪已张开，商品和底盘未移动。')
            report['result']=motion.approach(perception,execute=True)
    elif stage=='close':
        status=web_status(settings)
        report['close_position']=test['right_close_position']
        report['gripper_settings']=status['gripper_settings']['right']
        write_json(output,report)
        print('闭合目标：',test['right_close_position']*100,'%；沿用力度/速度：',report['gripper_settings'])
        if execute:
            ask('只闭合右夹爪。请确认夹指已经包围可夹取部位。')
            report['result']=close_right(settings,test)
    else:
        snapshot=robot.snapshot(settings['base_frame'])
        start=np.asarray(snapshot['base_tcp'],dtype=float)
        target=start.copy()
        if stage=='lift':
            up=np.asarray(settings['up_axis_base'],dtype=float)
            target[:3,3]+=settings['lift_m']*up/np.linalg.norm(up)
        elif stage=='retreat':
            geometry=withdrawal_geometry(start,settings)
            target[:3,3]+=settings['retreat_m']*np.asarray(geometry['retreat_axis_base'])
        else:
            raise ValueError('未知测试阶段')
        report['start_base']=pose(start)
        report['target_base']=pose(target)
        waypoint=pose(np.asarray(snapshot['plan_base'])@target)
        report['plan']=robot.cartesian([waypoint],mode='plan')
        write_json(output,report)
        print('本段 TCP 位移（米）：',(target[:3,3]-start[:3,3]).tolist())
        if execute:
            ask('只执行本段 '+stage+'。请确认已夹稳且该方向有空间。')
            robot.prepare()
            report['result']=ShopGraspMotion(robot,settings).move_stage(stage,target,snapshot)
    report['completed']=True
    write_json(output,report)
    print('本段结束；不自动执行下一段。记录：',output)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--no-confirm',action='store_true',help='连续执行，不等待 yes；仍需 --execute 才发送动作')
    parser.add_argument('--product-id',type=int,help='覆盖本次商品编号；未指定时采用测试配置中的编号')
    parser.add_argument('--close-position',type=float,help='仅本次右夹爪闭合目标，0=全开，1=全闭')
    parser.add_argument('--stage',choices=('all','approach','close','lift','retreat'),default='all')
    parser.add_argument('--target-side', choices=('left', 'center', 'right'),
                        help='approach 或 all 使用的腕部画面选点区域，默认中央通道')
    parser.add_argument('--config',type=Path,default=Path(__file__).with_suffix('.json'))
    args=parser.parse_args()
    if args.target_side is not None and args.stage not in ('approach', 'all'):
        parser.error('--target-side 只用于 --stage approach 或 all')
    ask=announce_step if args.no_confirm else confirm
    test=json.loads(args.config.read_text(encoding='utf-8'))
    if args.product_id is not None:
        test['product_id']=args.product_id
    if args.target_side is not None:
        test['target_side']=args.target_side
    settings=json.loads((args.config.parent/test['motion_config']).read_text(encoding='utf-8'))
    catalog_path = settings.get('product_detector_config')
    if catalog_path:
        catalog = json.loads(Path(catalog_path).read_text(encoding='utf-8'))
        product = next((item for item in catalog['products']
                        if item['product_id'] == test['product_id']), None)
        if product is None:
            parser.error('未知商品序号')
        test['right_close_position'] = product.get('right_close_position')
    if args.close_position is not None:
        test['right_close_position']=args.close_position
    close_position = test.get('right_close_position')
    if close_position is not None and not 0 <= close_position <= 1:
        parser.error('右夹爪闭合目标必须在 0..1 范围内')
    if close_position is None and (args.stage == 'close' or (args.stage == 'all' and args.execute)):
        parser.error('该商品缺少右夹爪闭合目标，请提供 --close-position')
    for key in ('moveit_velocity_scale','moveit_acceleration_scale','moveit_timeout_s'):
        settings[key]=test[key]
    output_dir=args.config.parent/test['results_directory']/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output_dir.mkdir(parents=True)
    output=output_dir/'report.json'
    print('本次记录目录：',output_dir)
    if args.stage=='close':
        run_stage(args.stage,None,settings,test,execute=args.execute,output=output,ask=ask)
    else:
        with MoveItRobot('right',settings) as robot:
            if args.stage=='all':
                run_test(robot,settings,test,execute=args.execute,output=output,ask=ask)
            else:
                run_stage(args.stage,robot,settings,test,execute=args.execute,output=output,ask=ask)


if __name__=='__main__':
    main()
