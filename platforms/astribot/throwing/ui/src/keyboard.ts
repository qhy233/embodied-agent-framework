/** Keyboard is enabled only by the simulation/Mock view. */
export function keyboardPacket(keys: ReadonlySet<string>) {
  const pressed=(...codes:string[])=>codes.some(code=>keys.has(code));
  return {
    x:Number(pressed('ArrowRight','KeyD'))-Number(pressed('ArrowLeft','KeyA')),
    y:Number(pressed('ArrowUp','KeyW'))-Number(pressed('ArrowDown','KeyS')),
    enable:pressed('ShiftLeft','ShiftRight'),
    trigger:pressed('Space'),connected:true,
  };
}

/** Separate driving mode: W/S translate and A/D rotate. No throw key. */
export function drivePacket(keys: ReadonlySet<string>) {
  return {x:Number(keys.has('KeyD'))-Number(keys.has('KeyA')),
    y:Number(keys.has('KeyW'))-Number(keys.has('KeyS')),
    enable:true,trigger:false,connected:true};
}

/** Shared simulator: Shift selects arm; bare WASD always selects base. */
export function sharedKeyboardPacket(keys: ReadonlySet<string>) {
  const shift=keys.has('ShiftLeft')||keys.has('ShiftRight');
  if(shift)return keyboardPacket(keys);
  return {...drivePacket(keys),enable:false};
}

/** Official SDK: body-frame chassis velocity and a horizontal WBC offset. */
export function officialKeyboardPacket(keys: ReadonlySet<string>) {
  return {forward:Number(keys.has('KeyW'))-Number(keys.has('KeyS')),
    turn:Number(keys.has('KeyA'))-Number(keys.has('KeyD')),
    lateral:Number(keys.has('KeyJ'))-Number(keys.has('KeyK')),
    input_source:'keyboard'};
}

/** Screen buttons use the same session/watchdog as the official SDK control. */
export function officialScreenPacket(keys: ReadonlySet<string>) {
  return {...officialKeyboardPacket(keys),
    vertical:Number(keys.has('TcpUp'))-Number(keys.has('TcpDown')),input_source:'screen'};
}
