import { useCallback, useEffect, useRef, useState } from 'react';
import { Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle, Input } from '@astribot/ui';
import { Crosshair, Gamepad2, Clock, Hand, Square, ArrowUp, ArrowDown, ArrowLeft, ArrowRight, TriangleAlert, CheckCircle2 } from 'lucide-react';
import { useApp } from './use-app';
import './app.css';
import { keyboardPacket, sharedKeyboardPacket, officialScreenPacket } from './keyboard';
import { useTranslation } from './use-translation';

export type AppComponentProps = { appId: string; onExit: () => void };
const LABELS: Record<string, string> = { completed_unverified:'投掷动作已完成', interactive:'按钮控制', ready45:'45°起投姿态就绪', picking:'正在取箭并准备', picked:'持箭中（未投掷）', resetting:'正在重置仿真取箭', driving:'底盘驾驶', idle:'等待持箭', checking:'检查仿真连接', preparing:'准备起投姿态', prepared:'起投姿态就绪', connecting:'连接控制器', aiming:'末端调整', planning:'规划正前方轨迹', windup:'对齐并后摆', settling:'后摆停稳', swing:'前摆投掷', final_hold:'完成轨迹', done:'本轮指令完成', aborted:'已中断', error:'控制错误' };
const INITIAL = { x:0,y:0,enable:false,trigger:false,connected:true };

export default function MyApp({ appId }: AppComponentProps) {
  const { appState, callApi } = useApp(appId);
  const t=useTranslation();
  const [hasArrow,setHasArrow]=useState(false);
  const [areaReady,setAreaReady]=useState(false);
  const [pending,setPending]=useState(false);
  const [error,setError]=useState('');
  const [padName,setPadName]=useState('未检测到标准手柄');
  const [virtual,setVirtual]=useState(false);
  const [keyboard,setKeyboard]=useState(true);
  const keys=useRef(new Set<string>());
  const buttonControl=useRef({press:(_code:string)=>{},release:()=>{}});
  const [enabled,setEnabled]=useState(false);
  const [axes,setAxes]=useState([0,0]);
  const session=useRef('');const sequence=useRef(0);
  const input=useRef({...INITIAL});const pulse=useRef(false);
  const automatic=useRef(false);
  const throwLatch=useRef(false);const throwCancel=useRef(false);
  const [movementPressed,setMovementPressed]=useState(false);
  const busyRef=useRef(false);
  const status=String(appState.status ?? 'loading');
  const busy=Boolean(appState.busy);busyRef.current=busy;
  const mock=appState.mode==='mock';
  const simulation=appState.mode==='simulation';
  const official=appState.mode==='official_sdk';
  const shared=appState.mode==='shared_simulation'||official;
  const screenControl=mock||simulation||shared;
  const latestState=useRef(appState);latestState.current=appState;
  const pendingRef=useRef(pending);pendingRef.current=pending;
  const keyBlocked=useRef(false);
  const basePose=(appState.shared_base_pose??[0,0,0]) as number[];
  const profile=(appState.profile ?? {}) as {swing_s?:number;release_delay_s?:number;elbow_delta?:number};
  const offset=(appState.aim_offset_m ?? [0,0,0]) as number[];
  const plane=(appState.shared_planar_throw??{}) as {swing_s?:number};
  const duration=shared ? (plane.swing_s??profile.swing_s??.3) : (profile.swing_s??.5);
  const frameFresh=Boolean(appState.shared_connected)&&typeof appState.shared_frame_age_s==='number'&&appState.shared_frame_age_s<2;
  const release=profile.release_delay_s ?? 0.215;
  const officialVision=(appState.official_vision??{}) as {message?:string;ready?:boolean;tail_max_confidence?:number;axis_max_confidence?:number;tail_threshold?:number;axis_threshold?:number;frame_id?:number;infer_ms?:number;frame_age_s?:number};
  const throwGate=(appState.official_throw_gate??{}) as {ready?:boolean;locked?:boolean;message?:string;reset_id?:string};
  const throwLocked=Boolean(throwGate.locked)||throwLatch.current;
  const teleop=(appState.official_teleop??{}) as {active?:boolean;mode?:string;target_offset_m?:number;actual_offset_m?:number;target_vertical_m?:number;actual_vertical_m?:number;target_radius_m?:number};

  const observedReset=useRef<string|undefined>(undefined);
  useEffect(()=>{
    if(throwGate.reset_id&&throwGate.reset_id!==observedReset.current){
      observedReset.current=throwGate.reset_id;throwLatch.current=false;throwCancel.current=false;
      keys.current.clear();setMovementPressed(false);
    }
  },[throwGate.reset_id]);

  const stop=useCallback(async()=>{
    if(throwLatch.current)throwCancel.current=true;
    const token=session.current;
    automatic.current=false;session.current='';keys.current.clear();input.current={...INITIAL};pulse.current=false;setEnabled(false);
    if(shared&&!token)return;
    try { await callApi('POST','/api/actions/stop_throw',{session:token}); } catch(e) {setError(String(e));}
  },[callApi,shared]);

  useEffect(()=>{
    if (!busy && ['done','aborted','error'].includes(status)) {
      automatic.current=false;session.current='';setHasArrow(false);setAreaReady(false);setEnabled(false);input.current={...INITIAL};
    }
  },[busy,status]);

  useEffect(()=>{
    let cancelled=false;let inFlight=false;
    const timer=window.setInterval(async()=>{
      if(automatic.current||official)return;
      const pad=Array.from(navigator.getGamepads?.() ?? []).find(p=>p?.connected && p.mapping==='standard');
      setPadName(pad?.id ?? '未检测到标准手柄');
      const packet=shared && keyboard ? sharedKeyboardPacket(keys.current) : screenControl && keyboard ? keyboardPacket(keys.current) : screenControl && virtual ? {...input.current,trigger:pulse.current,connected:true} : {
        x:pad?.axes[2] ?? 0,y:-(pad?.axes[3] ?? 0),
        enable:pad?.buttons[4]?.pressed ?? false,
        trigger:pad?.buttons[2]?.pressed ?? false,
        connected:Boolean(pad && pad.axes.length>=4 && pad.buttons.length>=5),
      };
      setAxes([packet.x,packet.y]);
      if (pad?.buttons[1]?.pressed && session.current) {void stop();return;}
      if (document.visibilityState!=='visible' || !document.hasFocus()) {
        if(session.current) void stop();
        return;
      }
      if(inFlight||cancelled)return;
      if(!packet.x&&!packet.y&&!packet.trigger)keyBlocked.current=false;
      if (!session.current) {
        if(shared&&keyboard&&!busyRef.current&&!pendingRef.current&&!keyBlocked.current&&latestState.current.shared_connected&&(packet.x||packet.y||(packet.enable&&packet.trigger))) {
          inFlight=true;
          try {
            const result=await callApi<{session:string}>('POST','/api/actions/shared_pick',{operation:'manual',confirmed:true,arm:packet.enable});
            sequence.current=0;session.current=result.session;setError('');
          } catch(e) {keyBlocked.current=true;setError(String(e));}
          finally {inFlight=false;}
        }
        return;
      }
      inFlight=true;
      try {
        const reply=await callApi<{ended?:boolean}>('POST','/api/actions/controller_input',{...packet,input_source:screenControl&&keyboard?'keyboard':screenControl&&virtual?'virtual':'gamepad',session:session.current,seq:++sequence.current});
        if(reply.ended){session.current='';keyBlocked.current=true;}
        if (packet.trigger && screenControl && virtual) pulse.current=false;
      } catch(e) {
        // End-of-round can race SSE by one refresh; the visible state reports outcome.
        session.current='';keyBlocked.current=true;
        if (busyRef.current) setError(`遥控输入已停止：${String(e)}`);
      } finally {inFlight=false;}
    },50);
    const loseFocus=()=>{if(session.current&&!automatic.current) void stop();};
    window.addEventListener('blur',loseFocus);
    document.addEventListener('visibilitychange',loseFocus);
  return ()=>{cancelled=true;window.clearInterval(timer);window.removeEventListener('blur',loseFocus);document.removeEventListener('visibilitychange',loseFocus);if(session.current&&!automatic.current&&!official) void stop();};
  },[callApi,screenControl,shared,official,virtual,keyboard,stop]);

  useEffect(()=>{
    if(!official)return;
    let disposed=false, inFlight=false, owned='', generation=0;
    const locked=()=>throwLatch.current||Boolean((latestState.current.official_throw_gate as {locked?:boolean}|undefined)?.locked);
    const clear=()=>{generation++;keys.current.clear();setMovementPressed(false);if(locked()){owned='';return;}if(owned){owned='';void stop();}};
    const pump=async()=>{
      if(locked()){owned='';keys.current.clear();return;}
      if(disposed||inFlight||document.visibilityState!=='visible'||!document.hasFocus())return;
      const packet=officialScreenPacket(keys.current);
      const active=Boolean(packet.forward||packet.turn||packet.lateral||packet.vertical);
      if(!active)keyBlocked.current=false;
      if(!owned&&!active)return;
      if(!owned&&(busyRef.current||pendingRef.current||keyBlocked.current))return;
      inFlight=true;
      try {
        if(!owned){
          if(!latestState.current.official_teleop_available)throw Error('官方仿真按钮控制尚未就绪');
          if((packet.lateral||packet.vertical)&&!latestState.current.official_teleop_arm_ready)throw Error('请先完成取箭并进入准备位，再微调末端');
          const epoch=generation;
          const result=await callApi<{session:string}>('POST','/api/actions/shared_pick',{operation:'teleop'});
          if(locked()){owned='';return;}
          if(disposed||epoch!==generation){await callApi('POST','/api/actions/stop_throw',{session:result.session});return;}
          owned=result.session;session.current=owned;sequence.current=0;automatic.current=false;setError('');
        }
        // Re-read keys after session creation so a released key cannot become latched.
        const reply=await callApi<{ended?:boolean}>('POST','/api/actions/controller_input',{
          ...officialScreenPacket(keys.current),session:owned,seq:++sequence.current});
        if(locked()){owned='';return;}
        if(reply.ended){owned='';session.current='';keyBlocked.current=active;}
      }catch(e){if(locked()){owned='';return;}keyBlocked.current=true;setError(String(e));if(owned){owned='';void stop();}}
      finally{inFlight=false;}
    };
    buttonControl.current={
      press:(code:string)=>{
        if(locked()||(!owned&&(busyRef.current||pendingRef.current)))return;
        keys.current.clear();keys.current.add(code);setMovementPressed(true);void pump();
      },
      release:()=>{keys.current.clear();setMovementPressed(false);void pump();},
    };
    const down=(e:KeyboardEvent)=>{if(e.code==='Escape'){clear();void stop();}};
    const up=()=>{};
    const hidden=()=>{if(document.visibilityState!=='visible')clear();};
    const timer=window.setInterval(()=>void pump(),100);
    window.addEventListener('keydown',down);window.addEventListener('keyup',up);window.addEventListener('blur',clear);
    document.addEventListener('visibilitychange',hidden);
    return()=>{disposed=true;clear();window.clearInterval(timer);window.removeEventListener('keydown',down);window.removeEventListener('keyup',up);window.removeEventListener('blur',clear);document.removeEventListener('visibilitychange',hidden);};
  },[official,callApi,stop]);

  useEffect(()=>{
    keys.current.clear();
    if(official||!screenControl||(!keyboard&&!shared))return;
    const down=(e:KeyboardEvent)=>{
      if(e.code==='Escape'){keys.current.clear();if(busyRef.current)void stop();return;}
      const target=e.target as HTMLElement|null;
      if(target?.closest('input,textarea,select,[contenteditable="true"]'))return;
      if(official||automatic.current||(!busyRef.current&&!shared)||!keyboard)return;
      if(['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','KeyW','KeyA','KeyS','KeyD','ShiftLeft','ShiftRight','Space'].includes(e.code)){
        e.preventDefault();keys.current.add(e.code);
      }
    };
    const up=(e:KeyboardEvent)=>{keys.current.delete(e.code);};
    const clear=()=>keys.current.clear();
    window.addEventListener('keydown',down);window.addEventListener('keyup',up);window.addEventListener('blur',clear);
    return ()=>{window.removeEventListener('keydown',down);window.removeEventListener('keyup',up);window.removeEventListener('blur',clear);clear();};
  },[screenControl,keyboard,shared,official,stop]);

  async function sharedAction(operation:string) {
    setPending(true);setError('');
    if(['auto','check','pick','pick_ready','pick_reset'].includes(operation))automatic.current=true;
    try {
      const result=await callApi<{session?:string}>('POST','/api/actions/shared_pick',{operation,confirmed:['auto','drive','restart','pick','pick_ready','pick_reset'].includes(operation)||areaReady});
      if(result.session){sequence.current=0;keys.current.clear();session.current=result.session;}
      if(operation==='pick_reset'){throwLatch.current=false;throwCancel.current=false;}
      if(['pick_reset','pick_ready'].includes(operation))setMovementPressed(false);
      if(operation==='drive'||operation==='restart'){setAreaReady(false);setHasArrow(false);}
    }catch(e){if(['auto','check','pick','pick_ready','pick_reset'].includes(operation))automatic.current=false;setError(String(e));}finally{setPending(false);}
  }
  async function commitThrow() {
    if(throwLatch.current||movementPressed||!throwGate.ready||busyRef.current||pendingRef.current)return;
    // Close keyboard input synchronously, before any asynchronous request/SSE.
    throwLatch.current=true;throwCancel.current=false;keys.current.clear();setMovementPressed(false);automatic.current=true;
    pendingRef.current=true;setPending(true);setError('');
    try {
      const result=await callApi<{session:string}>('POST','/api/actions/shared_pick',{operation:'throw',confirmed:true});
      session.current=result.session;sequence.current=0;
      if(throwCancel.current)await stop();
    } catch(e) {
      // Keep movement locked after an uncertain response: the backend may
      // already have accepted the throw. Explicit reset starts a new round.
      setError(`投出请求未确认，请查看当前状态；移动保持锁定：${String(e)}`);
    } finally {pendingRef.current=false;setPending(false);}
  }
  async function simulationAction(prepare:boolean) {
    setPending(true);setError('');
    try {await callApi('POST',`/api/actions/${prepare?'prepare_simulation':'check_simulation'}`,prepare?{confirmed:true}:{});}
    catch(e){setError(String(e));} finally{setPending(false);}
  }
  async function enter() {
    setPending(true);setError('');
    try {
      const r=await callApi<{session:string}>('POST','/api/actions/enter_throw_mode',{arrow_present:hasArrow,confirmed:areaReady,arrow_source:'operator',keyboard_teleop:shared&&keyboard});
      sequence.current=0;session.current=r.session;
    } catch(e){setError(String(e));} finally{setPending(false);}
  }
  async function missing() {
    try {await callApi('POST','/api/actions/arrow_status',{session:session.current,present:false});setHasArrow(false);}
    catch(e){setError(String(e));}
  }
  function point(x:number,y:number){input.current={...input.current,x,y};}
  const pickHint = !appState.shared_connected ? '取箭暂不可用：仿真服务未连接。' : busy || pending ? '正在执行操作，请等待完成。' : appState.shared_holding ? '已持箭，请进入投掷模式。' : !areaReady ? '取箭前请先勾选下方“底盘已停止，投掷区域与姿态已确认”。此时不用勾选“我确认右手已夹住箭”。' : !appState.shared_target_ready ? '请开启箭矢识别，等待“箭身定位稳定”后取箭。' : '准备就绪，可以点击“在此仿真中取箭”。';
  const releaseActual=appState.release_dispatch_elapsed_s;
  const fault=String(appState.error || appState.reason || '');

    const moveButton=(label:string,code:string,arm=false)=> <Button variant="outline" className="h-14 touch-none select-none"
    disabled={throwLocked||pending||!appState.shared_connected||!appState.official_teleop_available||(busy&&appState.shared_phase!=='sdk_teleop')||(arm&&!appState.official_teleop_arm_ready)}
    onPointerDown={e=>{if(e.button!==0)return;e.preventDefault();e.currentTarget.setPointerCapture(e.pointerId);buttonControl.current.press(code);}}
    onPointerUp={()=>buttonControl.current.release()} onPointerCancel={()=>buttonControl.current.release()}
    onLostPointerCapture={()=>buttonControl.current.release()} onPointerLeave={()=>buttonControl.current.release()}
    onKeyDown={e=>{if(!e.repeat&&(e.key==='Enter'||e.key===' ')){e.preventDefault();buttonControl.current.press(code);}}}
    onKeyUp={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();buttonControl.current.release();}}}
    onContextMenu={e=>e.preventDefault()}>{label}</Button>;

  return <main className="throw-page h-full overflow-y-auto bg-gradient-to-b from-primary/5 via-background to-background p-6">
    <div className="mx-auto max-w-5xl space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div><p className="text-sm font-medium text-primary">遥控投壶</p><h1 className="mt-2 flex items-center gap-2 text-2xl font-semibold"><Crosshair className="size-6 text-primary"/>{official?t('取箭与投掷'):'瞄准，然后投出'}</h1></div>
        <div className="flex gap-2"><Badge variant="outline">{official?'官方仿真 · '+(appState.shared_connected?'已连接':'连接中'):shared?'共享MuJoCo · 实时物理仿真':mock?'Mock · 无硬件运动':simulation?'MuJoCo · SDK仿真':'真实SDK模式'}</Badge><Badge variant={status==='error'?'destructive':'secondary'}>{LABELS[status] ?? '正在连接后端…'}</Badge></div>
      </header>
      {shared && <Card><CardHeader><CardTitle>{official?t('官方取投控制'):t('实时仿真画面')}</CardTitle><CardDescription>{official?t('取箭到准备位后，可移动机器人、微调右臂，再点击投出。'):t('画面与按键连接同一个取箭/投箭实例。请只在一个页面操控。当前本地逆解，非官方WBC。')}</CardDescription></CardHeader>
        <CardContent className="space-y-4">
          <div className="rounded-lg border bg-primary/5 p-4 space-y-3">
            <div className="flex flex-wrap gap-3">
              {official&&<Button variant="outline" disabled={busy||pending||!appState.shared_connected} onClick={()=>void sharedAction('check')}>{t('检查连接')}</Button>}
              {official&&<Button disabled={busy||pending||!appState.shared_connected||!appState.official_ready_available||!officialVision.ready||Boolean(appState.shared_holding)} onClick={()=>void sharedAction('pick_ready')}>{appState.official_pick_running?t('正在取箭并进入准备位…'):t('取箭并进入准备位')}</Button>}
              {official&&<Button variant="outline" disabled={busy||pending||!appState.shared_connected||!appState.official_pick_reset_available} onClick={()=>void sharedAction('pick_reset')}>{t('重置仿真取箭')}</Button>}
              <Button variant="destructive" disabled={!busy||!appState.shared_owned} onClick={()=>void stop()}><Square className="mr-2 size-4"/>{t('停止')}</Button>
            </div>
            {(Boolean(appState.shared_auto_running)||(official&&busy))&&<p role="status">{official?(LABELS[status]??'正在连接…'):String(appState.shared_message??'')}</p>}
          </div>
          {official&&<p className="text-sm text-muted-foreground">{t('等待抓点稳定后点击“取箭并进入准备位”。重新开始时，点击“重置仿真取箭”自动归位。')}</p>}
          {official&&<div className="rounded-lg border bg-primary/5 p-4 space-y-2">
            <p className="font-medium">底盘移动与 TCP 微调</p>
            <div className="grid gap-6 md:grid-cols-2">
              <div className="space-y-2"><p className="font-medium">底盘</p><div className="grid grid-cols-3 gap-2">
                <span/>{moveButton('↑ 前进','KeyW')}<span/>
                {moveButton('↶ 左转','KeyA')}<Button variant="destructive" onClick={()=>void stop()}>停止</Button>{moveButton('↷ 右转','KeyD')}
                <span/>{moveButton('↓ 后退','KeyS')}<span/>
              </div></div>
              <div className="space-y-2"><p className="font-medium">夹爪末端 TCP</p><div className="grid grid-cols-3 gap-2">
                <span/>{moveButton('↑ 上移','TcpUp',true)}<span/>
                {moveButton('← 左移','KeyJ',true)}<Button variant="destructive" onClick={()=>void stop()}>停止</Button>{moveButton('→ 右移','KeyK',true)}
                <span/>{moveButton('↓ 下移','TcpDown',true)}<span/>
              </div></div>
            </div>
            <p className="text-sm text-muted-foreground">按住方向按钮移动，松开即停。鼠标移出按钮、切换窗口或失去连接时停止；Esc 也可停止。底盘左右为转向，TCP 左右以机器人自身为准。</p>
            <div className="flex flex-wrap items-center gap-3">
              <Button size="lg" disabled={throwLocked||movementPressed||pending||busy||!appState.shared_connected||!throwGate.ready} onClick={()=>void commitThrow()}>{throwLocked?t('投出已锁定'):t('投出')}</Button>
              <p role="status" className={throwGate.ready&&!throwLocked?'text-sm text-success':'text-sm text-muted-foreground'}>{throwLocked?t('移动控制已禁用；完成或停止后，重置下一轮恢复。'):String(throwGate.message??'完成取箭准备、松开方向按钮后等待停稳。')}</p>
            </div>
            <p className="text-sm text-muted-foreground">到达准备位后即可微调；停稳后点击“投出”。取箭和投出期间禁止方向控制。</p>
            <p className="text-sm">TCP 左右偏移 {((teleop.target_offset_m??0)*100).toFixed(1)} cm · 上下偏移 {((teleop.target_vertical_m??0)*100).toFixed(1)} cm · 距原点 {((teleop.target_radius_m??0)*100).toFixed(1)} / 15 cm</p>
            <p role="status" className="text-sm">{throwLocked?'投出流程已锁定':teleop.active?'方向控制中，松开按钮停止':appState.official_teleop_arm_ready?'准备位已就绪，可以调整底盘或 TCP。':'完成取箭到准备位后可微调 TCP。'}</p>
          </div>}
          {official&&appState.official_localization==='official_yolo_rgbd'&&<div className="rounded-lg border p-3 space-y-1 text-sm" role="status"><p className="font-medium">{t('箭矢识别')} · {appState.shared_holding?t('持箭阶段'):officialVision.ready?t('抓点已稳定'):t('等待可信抓点')}</p><p>{appState.shared_holding?t('箭已提起；夹爪遮挡时无需重新识别抓点。重新取箭前请先重置仿真。'):(officialVision.message || t('请保持相机视野清晰，等待抓点稳定。'))}</p></div>}
          <Badge variant={frameFresh?'secondary':'destructive'}>{frameFresh?t('腕部相机实时画面'):t('等待腕部相机画面')}</Badge>
          <div className="max-w-xl">
            <figure className="overflow-hidden rounded-xl border bg-muted"><figcaption className="p-2 text-sm">{t('右腕相机')}</figcaption>{appState.shared_preview?<img className="w-full" alt={t('右腕实时画面')} src={`data:image/jpeg;base64,${String(appState.shared_preview)}`}/>:<p className="p-6 text-muted-foreground">{t('开启识别后显示腕部画面')}</p>}</figure>
          </div>
          <p role="status" className="text-sm">{official?(LABELS[status]??'正在连接…'):String(appState.shared_message??'')}</p>
          {!official&&<><div className="rounded-lg border p-3 space-y-2">
            <p className="font-medium">{t('WASD移动底盘 · Shift＋WASD调整末端')}</p>
            <p className="text-sm text-muted-foreground">{t('直接按W/S前进后退、A/D转向；持箭后按Shift＋WASD调整末端。松键停车，Shift＋空格投掷，Esc停止。取箭和前摆期间不接受底盘输入。')}</p>
            <p className="text-sm">X {Number(basePose[0]).toFixed(2)} m · Y {Number(basePose[1]).toFixed(2)} m · {t('朝向')} {(Number(basePose[2])*180/Math.PI).toFixed(1)}°</p>
            <div className="flex flex-wrap gap-2"><Button variant="outline" disabled={!busy} onClick={()=>void stop()}>{t('停止当前控制（Esc）')}</Button>
            <Button variant="secondary" disabled={busy||pending||!appState.shared_connected||!appState.shared_restart_available} onClick={()=>void sharedAction('restart')}>{t('重新开始一轮（仿真重置）')}</Button></div>
            <p className="text-sm text-muted-foreground">{t('重新开始会将底盘、手臂和箭矢恢复到初始场景，并重新识别。底盘为仿真运动学移动，不含导航避障。')}</p>
          </div>
          <div className="flex flex-wrap gap-2"><Button variant="outline" disabled={busy||pending||!appState.shared_connected} onClick={()=>void sharedAction('scan')}>{t('开启箭矢识别')}</Button><Button aria-describedby="pick-hint" disabled={busy||pending||!appState.shared_connected||!areaReady||!appState.shared_target_ready||Boolean(appState.shared_holding)} onClick={()=>void sharedAction('start')}>{t('在此仿真中取箭')}</Button><Button variant="outline" disabled={busy||pending||!areaReady||!appState.shared_connected} onClick={()=>void sharedAction('reset')}>{t('张爪并退回识别位')}</Button></div>
          <p id="pick-hint" role="status" className="rounded-lg bg-muted p-3 text-sm">{t(pickHint)}</p>
          <p className="text-sm text-muted-foreground">{t('先确认区域并取箭。持箭后直接WASD移动底盘，Shift＋WASD调整末端；保持Shift、松开方向键停稳后，按空格投掷。')}</p>
          {!appState.shared_throw_available&&<p className="text-sm text-warning">{t('仿真服务正在更新投箭接口；画面可查看，投箭暂不可用。')}</p>}
          </>}
        </CardContent></Card>}
      {simulation && <Card><CardHeader><CardTitle>仿真连接与起投准备</CardTitle><CardDescription>先检查连接，再让模拟右臂缓慢移到起投位。此模式保留真机标定锁。</CardDescription></CardHeader><CardContent className="space-y-3">
        <div className="flex flex-wrap gap-3"><Button variant="outline" disabled={busy||pending} onClick={()=>void simulationAction(false)}>检查仿真连接</Button><Button variant="secondary" disabled={busy||pending||appState.simulation_check!=='passed'} onClick={()=>void simulationAction(true)}>模拟右臂移到起投位（4秒）</Button></div>
        <p className="text-sm text-muted-foreground">连接检查：{({unchecked:'尚未检查',checking:'检查中',passed:'通过',failed:'未通过'} as Record<string,string>)[String(appState.simulation_check)] ?? '尚未检查'}。检查不会申请控制权或发送运动。</p>
        {appState.simulation_check==='failed' && <p role="alert" className="rounded-lg bg-destructive/10 p-3 text-destructive">{fault}</p>}
        <p className="text-sm">实际关节反馈：{Array.isArray(appState.measured_joints)&&appState.measured_joints.length ? appState.measured_joints.map((v:number)=>v.toFixed(3)).join(' / ') : '尚未取得'}</p>
        <p className="text-sm text-muted-foreground">{t("使用官方 SDK 仿真连接后，键盘控制右臂末端；进入模式时记录调整原点。")}</p>
      </CardContent></Card>}
      {!official&&<><div className="grid gap-6 md:grid-cols-2">
        <Card><CardHeader><CardTitle className="flex items-center gap-2"><Hand className="size-5 text-primary"/>01 · 接收持箭状态</CardTitle><CardDescription>取箭由另一模块完成。每轮重新确认；夹爪闭合本身不能证明夹住了箭。</CardDescription></CardHeader>
          <CardContent className="space-y-4">
            <label className="flex items-center gap-3"><Input type="checkbox" className="size-4" checked={hasArrow} disabled={busy} onChange={e=>setHasArrow(e.target.checked)}/>我确认右手已夹住箭</label>
            <label className="flex items-center gap-3"><Input type="checkbox" className="size-4" checked={areaReady} disabled={busy} onChange={e=>setAreaReady(e.target.checked)}/>底盘已停止，投掷区域与姿态已确认</label>
            <Button onClick={()=>void enter()} disabled={busy || pending || !hasArrow || !areaReady || (!mock&&!simulation&&!shared&&!appState.hardware_calibrated) || (shared&&(!appState.shared_throw_available||!appState.shared_holding||appState.shared_phase!=='success')) || (simulation&&appState.simulation_check!=='passed')}>{pending?'正在进入…':'进入投掷模式'}</Button>
            {!mock&&!simulation&&!shared&&!appState.hardware_calibrated && <p className="rounded-lg bg-warning/10 p-3 text-sm text-warning">当前T1轨迹尚未标定，真实运动入口锁定。</p>}
            <div className="flex flex-wrap gap-2"><Button variant="outline" disabled={!busy} onClick={()=>void missing()}>没有夹住箭 / 掉箭</Button><Button variant="destructive" onClick={()=>void stop()} disabled={!busy}><Square className="mr-2 size-4"/>停止本轮</Button></div>
          </CardContent></Card>
        <Card><CardHeader><CardTitle className="flex items-center gap-2"><Gamepad2 className="size-5 text-primary"/>{t("02 · 右臂末端调整")}</CardTitle><CardDescription>{t("真机：按住LB，右摇杆上下左右移动末端；松开摇杆停稳后按X投掷，B停止。")}</CardDescription></CardHeader>
          <CardContent className="space-y-4"><p className="truncate text-sm text-muted-foreground">{padName}</p>
            <div className="grid grid-cols-2 gap-3"><div className="rounded-lg bg-muted p-3"><ArrowUp className="mb-2 size-4 text-muted-foreground"/>上下偏移 <strong>{((offset[2]??0)*100).toFixed(1)} cm</strong></div><div className="rounded-lg bg-muted p-3"><ArrowRight className="mb-2 size-4 text-muted-foreground"/>左右偏移 <strong>{(-(offset[1]??0)*100).toFixed(1)} cm</strong></div></div>
            <p className="text-sm text-muted-foreground">摇杆：{axes.map(x=>x.toFixed(2)).join(' / ')} · 松开方向输入保持末端位置</p>
            <p className="text-sm">目标距原点 <strong>{(Number(appState.aim_distance_m??0)*100).toFixed(1)} / 15.0 cm</strong> · 实际 {(Number(appState.aim_measured_distance_m??0)*100).toFixed(1)} cm</p>
            <p className="text-sm text-muted-foreground">{t("上下左右合成位移不超过15cm；保持前后位置与末端朝向。投掷后解除调整范围约束。")}</p>
            {busy && <p role="status" className="text-sm">{String(appState.aim_message??'')}{appState.aim_at_limit?' · 已到15cm边界':''}</p>}
            {screenControl && <label className="flex items-center gap-3"><Input type="checkbox" className="size-4" checked={keyboard} disabled={busy} onChange={e=>{setKeyboard(e.target.checked);setVirtual(false);}}/>{t("使用键盘控制（Shift + 方向键/WASD，Shift + 空格投掷，Esc停止）")}</label>}
            {screenControl && <div className="space-y-3 border-t pt-3"><label className="flex items-center gap-3"><Input type="checkbox" className="size-4" checked={virtual} disabled={busy} onChange={e=>{setVirtual(e.target.checked);setKeyboard(false);}}/>使用屏幕模拟手柄</label>
              {virtual && <><label className="flex items-center gap-3"><Input type="checkbox" className="size-4" checked={enabled} onChange={e=>{setEnabled(e.target.checked);input.current.enable=e.target.checked;}}/>模拟按住LB</label>
                <div className="flex gap-2">{[[0,1,ArrowUp,'上'],[0,-1,ArrowDown,'下'],[-1,0,ArrowLeft,'左'],[1,0,ArrowRight,'右']].map(([x,y,Icon,label])=>{const I=Icon as typeof ArrowUp;return <Button key={String(label)} variant="outline" aria-label={`模拟向${label}`} onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);point(Number(x),Number(y));}} onPointerUp={()=>point(0,0)} onPointerCancel={()=>point(0,0)} onLostPointerCapture={()=>point(0,0)} disabled={!busy}><I className="size-4"/></Button>;})}</div>
                <Button variant="outline" disabled={!busy || status!=='aiming' || !enabled || !appState.aim_ready} onClick={()=>{pulse.current=true;}}>模拟X：投掷一次</Button></>}
            </div>}
          </CardContent></Card>
      </div>
      <Card><CardHeader><CardTitle className="flex items-center gap-2"><Clock className="size-5 text-primary"/>{shared?t('03 · 正前方平面投掷'):t('03 · 固定肘部轨迹与延时释放')}</CardTitle><CardDescription>{shared?t('先用2秒对齐并后摆，停稳0.5秒，再由肩肘腕共同完成前摆。夹爪左右坐标固定，松爪从前摆开始计时；偏移较大时按关节限速延长前摆。手动投掷时需持续按住Shift。'):t('从调整后实际关节姿态前摆，保留其余关节位置。释放时间从前摆开始计算，不从后摆或点击时刻计算。')}</CardDescription></CardHeader>
        <CardContent className="space-y-4"><div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-lg bg-muted p-3">前摆时间<p className="mt-1 text-xl font-semibold">{duration.toFixed(3)} s</p></div>
          <div className="rounded-lg bg-muted p-3">释放延时<p className="mt-1 text-xl font-semibold">{release.toFixed(3)} s</p></div>
          <div className="rounded-lg bg-muted p-3">{shared?t('前摆圆弧'):t('肘部增量')}<p className="mt-1 text-xl font-semibold">{((shared?Math.abs(profile.elbow_delta??0):(profile.elbow_delta??0))*180/Math.PI).toFixed(1)}°</p></div>
          <div className="rounded-lg bg-muted p-3">释放指令发送<p className="mt-1 text-xl font-semibold">{typeof releaseActual==='number'?`${releaseActual.toFixed(3)} s`:'尚未发送'}</p></div>
        </div>
        {status==='done' && <p role="status" className="flex gap-2 text-success"><CheckCircle2 className="size-5"/>本轮投掷完成。重置后可开始下一轮。</p>}
        <p className="flex gap-2 text-sm text-muted-foreground"><TriangleAlert className="size-4 shrink-0"/>手动模式下，画面失焦、手柄断开或输入超时会中断本轮。软件停止不能替代物理急停；释放指令时间不等于箭矢实际脱离时间。</p>
        {(error||fault) && <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-destructive">{error||fault}</p>}
        {Boolean(appState.stop_hold_error || appState.cleanup_error) && <p role="alert" className="text-destructive">保持/释放控制权未确认：{String(appState.stop_hold_error || appState.cleanup_error)}</p>}
        {status==='idle' && <p className="text-sm text-muted-foreground">暂无投掷记录。先确认持箭，再进入投掷模式。</p>}
      </CardContent></Card></>}
      {official&&(error||fault)&&<p role="alert" className="rounded-lg bg-destructive/10 p-3 text-destructive">{error||fault}</p>}
    </div>
  </main>;
}
