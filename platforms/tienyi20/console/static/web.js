"use strict";

const BODY_HEIGHT_MIN = 0.455;

let GROUPS = {};

const state = {
  latestStatus: null,
  toastTimer: null,
  initializedGroups: new Set(),
  initializedGrippers: new Set(),
  gripperCurrentHistory: { left: [], right: [] },
  gripperSend: {
    left: { timer: null, inFlight: false, pending: null },
    right: { timer: null, inFlight: false, pending: null },
  },
  initializedBody: false,
  holdRequestRunning: false,
  statusRequestRunning: false,
  statusFailureSince: null,
  jointStepRunning: false,
};

function byId(id) {
  return document.getElementById(id);
}

function formatNumber(value, digits = 2) {
  return Number.isFinite(value) ? value.toFixed(digits) : "--";
}

function signedDegrees(value) {
  return `${value > 0 ? "+" : ""}${value}°`;
}

function showToast(message, isError = false) {
  const toast = byId("toast");
  toast.textContent = message;
  toast.classList.toggle("error", isError);
  toast.classList.add("visible");
  window.clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => toast.classList.remove("visible"), 3600);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json") ? await response.json() : {};
  if (!response.ok) {
    throw new Error(payload.error || `请求失败 (${response.status})`);
  }
  return payload;
}

function post(path, payload = {}) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

function buildJointPanels() {
  Object.entries(GROUPS).forEach(([group, spec]) => {
    const panel = byId(`${group}-group`);
    const legEnabled = spec.control_enabled ?? spec.test_step_enabled;
    const rows = spec.joints.map(([label, motorId, lower, upper], index) => `
      <tr>
        <td class="joint-label">${label}<small>ID ${motorId}</small><small class="joint-limit ${group === "leg" ? 'leg-conditional' : ''}" ${group === "leg" ? `id="leg-range-${index}"` : ''}>${group === "leg" ? "原始控制量<br>模型范围见下方" : `${spec.blocked_reason ? "文档范围" : "允许范围"}<br>${signedDegrees(lower)} ～ ${signedDegrees(upper)}`}</small></td>
        <td class="current" id="${group}-current-${index}">--</td>
        <td><input class="joint-target" id="${group}-target-${index}" type="number" ${group === "leg" ? 'disabled title="原始控制量只读；不能直接套用模型关节上下限"' : `min="${lower}" max="${upper}" title="允许范围: ${signedDegrees(lower)} ～ ${signedDegrees(upper)}"`} step="0.1" value="0" inputmode="decimal" aria-label="${spec.title} ${label} ${group === "leg" ? "原始控制量（只读）" : "目标角度"}"></td>
        <td><button class="step-button" data-motion="true" ${group === "leg" ? 'data-leg-test="true"' : ''} data-step-group="${group}" data-step-index="${index}" data-step-direction="-1" title="减小目标角度" aria-label="减小 ${label} 目标角度">-</button></td>
        <td><button class="step-button" data-motion="true" ${group === "leg" ? 'data-leg-test="true"' : ''} data-step-group="${group}" data-step-index="${index}" data-step-direction="1" title="增大目标角度" aria-label="增大 ${label} 目标角度">+</button></td>
      </tr>`).join("");
    panel.innerHTML = `
      <header><h2>${spec.title}</h2></header>
      <p class="inline-warning">${group === "leg" ? (legEnabled ? '腿部按文档模型范围控制：first −24°～52°，second −100°～29°。步长可输入；目标按 51/52 耦合换算校验。' : '腿部适配配置已保存；本次启动未开放腿部控制。原始控制量和后端换算的模型角分别显示。') : '± 从实时反馈单轴点动；0° 是关节零位，可在所示范围内继续向负方向点动。目标框用于发送整组，'}</p>
      ${group === "leg" && legEnabled ? `<label class="compact-field">腿部步长 <input id="leg-test-step" type="number" min="0.1" step="0.1" value="${spec.test_step_deg || 3}" aria-label="腿部步长"> °</label>` : ''}
      <table class="joint-table">
        <thead><tr><th>关节 / ID</th><th class="current-heading">当前 °</th><th>目标 °</th><th colspan="2"></th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      ${group === "leg" ? '<div id="leg-model-feedback" class="leg-model-readout">模型换算：等待有效反馈</div>' : ''}
      <div class="group-actions">
        <button class="button" data-sync-group="${group}">本组目标=当前</button>
        <button class="button primary" data-send-group="${group}" data-motion="true">发送整组</button>
      </div>`;
  });

  document.querySelectorAll("[data-step-group]").forEach((button) => {
    button.addEventListener("click", () => {
      const group = button.dataset.stepGroup;
      const index = Number(button.dataset.stepIndex);
      const direction = Number(button.dataset.stepDirection);
      stepJoint(group, index, direction);
    });
  });
  document.querySelectorAll("[data-sync-group]").forEach((button) => {
    button.addEventListener("click", () => syncGroupTargets(button.dataset.syncGroup));
  });
  document.querySelectorAll("[data-send-group]").forEach((button) => {
    button.addEventListener("click", () => sendJointGroup(button.dataset.sendGroup));
  });
}

function buildGripperPanel(side) {
  const isLeft = side === "left";
  const panel = byId(`${side}-gripper-panel`);
  panel.innerHTML = `
    <header><h2>${isLeft ? "左" : "右"}夹爪</h2></header>
    <div class="gripper-values"><span id="${side}-gripper-current">当前: --</span><span id="${side}-gripper-target-text">目标: 0%</span></div>
    <input id="${side}-gripper-range" type="range" min="0" max="1" step="0.01" value="0" aria-label="${isLeft ? "左" : "右"}夹爪目标">
    <div class="gripper-current-readout">
      <strong id="${side}-motor-current">电机电流: --</strong>
      <span id="${side}-motor-current-peak">窗口峰值: --</span>
      <button class="button" data-current-clear="${side}">清空曲线</button>
    </div>
    <svg class="gripper-current-chart" viewBox="0 0 320 110" role="img" aria-label="${isLeft ? "左" : "右"}夹爪最近30秒电机电流">
      <path class="current-axis" d="M 38 8 V 88 H 314"></path>
      <text id="${side}-current-scale" x="2" y="14">--</text>
      <text x="12" y="90">0</text>
      <text x="38" y="106">-30 s</text><text x="280" y="106">现在</text>
      <path id="${side}-current-line" class="current-line" d=""></path>
    </svg>
    <p class="gripper-force-note">电机电流单位 mA，约 10 mA 分辨率；曲线随网页约每 0.5 秒采样，可能漏掉短暂峰值。电流不等于握力，不能单独判定夹稳。</p>
    <label class="compact-field gripper-force-field">力度设定
      <input id="${side}-gripper-force" type="number" min="0" max="255" step="1" inputmode="numeric" aria-label="${isLeft ? "左" : "右"}夹爪力度">
      <span id="${side}-gripper-force-saved">读取中</span>
    </label>
    <div class="gripper-actions gripper-force-actions">
      <button class="button" data-gripper-force-save="${side}">保存力度</button>
      <button class="button" data-gripper-force-apply="${side}" data-motion="true">按当前目标应用</button>
    </div>
    <p class="gripper-force-note">0～255 为力度设定值，并非实际握力。保存不触发动作；应用会重新发送面板上的开合目标。</p>
    <div class="gripper-actions">
      <button class="button" data-gripper-open="${side}" data-motion="true">全开</button>
      <button class="button" data-gripper-close="${side}" data-motion="true">全闭</button>
    </div>`;
  panel.querySelector("[data-current-clear]").addEventListener("click", () => {
    state.gripperCurrentHistory[side] = [];
    byId(`${side}-current-line`).setAttribute("d", "");
    byId(`${side}-motor-current-peak`).textContent = "窗口峰值: --";
  });
  byId(`${side}-gripper-range`).addEventListener("input", () => {
    updateGripperTargetText(side);
    queueGripperSend(side);
  });
  byId(`${side}-gripper-force`).addEventListener("input", (event) => {
    event.target.dataset.dirty = "true";
  });
  panel.querySelector("[data-gripper-force-save]").addEventListener("click", () => {
    saveGripperForce(side).catch(error => showToast(error.message, true));
  });
  panel.querySelector("[data-gripper-force-apply]").addEventListener("click", async () => {
    try {
      await saveGripperForce(side);
      queueGripperSend(side, { immediate: true, notify: true });
    } catch (error) {
      showToast(error.message, true);
    }
  });
  panel.querySelector("[data-gripper-open]").addEventListener("click", () => setAndSendGripper(side, 0));
  panel.querySelector("[data-gripper-close]").addEventListener("click", () => setAndSendGripper(side, 1));
}

function updateGripperCurrent(side, feedback) {
  const now = performance.now();
  const current = feedback?.current_ma;
  const valid = Number.isFinite(current) && Number.isFinite(feedback?.age_seconds) && feedback.age_seconds <= 1;
  byId(`${side}-motor-current`).textContent = valid
    ? `电机电流: ${current.toFixed(0)} mA` : "电机电流: 无有效反馈";
  const history = state.gripperCurrentHistory[side];
  // Do not repeat a frozen sample; leave a gap when feedback is missing.
  if (!valid || history.at(-1)?.sample !== feedback.sample_time) {
    history.push({ time: now, value: valid ? current : null, sample: feedback?.sample_time });
  }
  while (history.length && history[0].time < now - 30000) history.shift();
  const values = history.filter(p => p.value !== null).map(p => p.value);
  const peak = values.length ? Math.max(...values) : null;
  const scale = Math.max(100, Math.ceil((peak ?? 0) / 100) * 100);
  byId(`${side}-motor-current-peak`).textContent = peak === null ? "窗口峰值: --" : `窗口峰值: ${peak.toFixed(0)} mA`;
  byId(`${side}-current-scale`).textContent = scale;
  let drawing = false;
  const path = history.map(p => {
    if (p.value === null) { drawing = false; return ""; }
    const command = drawing ? "L" : "M";
    drawing = true;
    return `${command}${(38 + (p.time - now + 30000) / 30000 * 276).toFixed(1)},${(88 - p.value / scale * 80).toFixed(1)}`;
  }).join(" ");
  byId(`${side}-current-line`).setAttribute("d", path);
}

async function saveGripperForce(side) {
  const input = byId(`${side}-gripper-force`);
  const force = readNumber(input, "夹爪力度");
  const result = await post("/api/settings/gripper", { side, force });
  if (Number(input.value) === force) input.dataset.dirty = "false";
  byId(`${side}-gripper-force-saved`).textContent = `已设 ${result.force}`;
  showToast(`${side === "left" ? "左" : "右"}夹爪力度 ${result.force}${result.saved ? " 已保存" : " 已更新（本次会话）"}，尚未发送动作。`);
}

function buildTcpPanel(side) {
  const panel = byId(`${side}-tcp-panel`);
  const displaySide = side === "left" ? "左臂" : "右臂";
  const rows = ["x", "y", "z"].map((axis) => `
    <div class="tcp-axis-row">
      <strong>${axis.toUpperCase()}</strong>
      <button class="button" data-tcp-quick="${side}:${axis}:-1" data-motion="true">-</button>
      <button class="button" data-tcp-quick="${side}:${axis}:1" data-motion="true">+</button>
    </div>`).join("");
  panel.innerHTML = `
    <header><h2>${displaySide} TCP 末端微调 · MoveIt</h2></header>
    <p id="${side}-moveit-status" class="hint">MoveIt执行器未连接</p>
    <div id="${side}-tcp-pose" class="tcp-pose">TCP XYZ（waist_pitch_link）mm\n--</div>
    <fieldset class="tcp-frame-selector" aria-label="${displaySide} TCP 位移坐标系">
      <label>
        <input type="radio" name="${side}-tcp-frame" value="waist" checked>
        <span>机身坐标（waist_pitch_link）</span>
      </label>
      <label>
        <input type="radio" name="${side}-tcp-frame" value="tcp">
        <span>夹爪坐标</span>
      </label>
    </fieldset>
    <label class="compact-field">点动步长 <input id="${side}-tcp-step" type="number" min="0.1" step="0.1" value="1"> mm</label>
    <div class="tcp-axis-grid">${rows}</div>
    <div class="form-grid three-columns">
      <label>dx mm<input id="${side}-tcp-dx" type="number" step="0.1" value="0"></label>
      <label>dy mm<input id="${side}-tcp-dy" type="number" step="0.1" value="0"></label>
      <label>dz mm<input id="${side}-tcp-dz" type="number" step="0.1" value="0"></label>
    </div>
    <p class="hint">使用官方 MoveIt 笛卡尔路径；速度比例沿用姿态全局设置。先连接共享执行器，Dry run 只预览目标请求。</p>
    <div class="button-row">
      <button class="button" data-tcp-connect="${side}">连接 MoveIt</button>
      <button class="button" data-tcp-plan="${side}">仅规划 XYZ</button>
    </div>
    <button class="button primary full-width" data-tcp-send="${side}" data-motion="true">执行 XYZ 微调</button>`;
  panel.querySelector("[data-tcp-connect]").onclick = async () => {
    try {
      await post("/api/postures/connect", {});
      await refreshStatus();
      showToast("TCP 与姿态共用的 MoveIt 执行器已连接。");
    } catch (error) { showToast(error.message, true); }
  };
  panel.querySelector("[data-tcp-plan]").onclick = () => sendTcp(side,
    readNumber(byId(`${side}-tcp-dx`), "dx"), readNumber(byId(`${side}-tcp-dy`), "dy"),
    readNumber(byId(`${side}-tcp-dz`), "dz"), true);
  panel.querySelectorAll("[data-tcp-quick]").forEach((button) => {
    button.addEventListener("click", () => {
      const [targetSide, axis, direction] = button.dataset.tcpQuick.split(":");
      const delta = { x: 0, y: 0, z: 0 };
      delta[axis] = Number(direction) * readNumber(byId(`${targetSide}-tcp-step`), "点动步长");
      sendTcp(targetSide, delta.x, delta.y, delta.z);
    });
  });
  panel.querySelector("[data-tcp-send]").addEventListener("click", () => {
    sendTcp(
      side,
      readNumber(byId(`${side}-tcp-dx`), "dx"),
      readNumber(byId(`${side}-tcp-dy`), "dy"),
      readNumber(byId(`${side}-tcp-dz`), "dz"),
    );
  });
}

function readNumber(input, name) {
  if (input.value.trim() === "") throw new Error(`${name} 不能为空。`);
  const value = Number(input.value);
  if (!Number.isFinite(value)) {
    throw new Error(`${name} 必须是数值。`);
  }
  return value;
}

async function stepJoint(group, index, direction) {
  if (state.jointStepRunning) return;
  state.jointStepRunning = true;
  try {
    const step = group === "leg" ? readNumber(byId("leg-test-step"), "腿部步长") : readNumber(byId("joint-step"), "关节步长");
    const result = group === "leg"
      ? await post("/api/motion/leg/step", {index, direction, step_deg: step})
      : await post("/api/motion/joint/step", {group, index, delta_deg: direction * step});
    const motor = GROUPS[group].joints[index][1];
    const command = Object.values(result.plan?.topics || {}).flat().find(c => c.name === motor);
    if (command) byId(`${group}-target-${index}`).value = (command.pos * 180 / Math.PI).toFixed(3);
    showToast(`ID ${motor} ${result.sent ? "已发送" : "仅预览"}；${group === "leg" ? `${step}° 腿部目标，请等待到位` : "单轴相对实时反馈点动"}`);
    refreshStatus();
  } catch (error) {
    showToast(error.message, true);
  } finally {
    state.jointStepRunning = false;
  }
}

function currentGroupValues(group) {
  const values = state.latestStatus?.state?.groups?.[group]?.values_deg;
  return state.latestStatus?.state?.groups?.[group]?.valid && Array.isArray(values) ? values : null;
}

function syncGroupTargets(group) {
  const values = currentGroupValues(group);
  if (!values) {
    showToast(`${GROUPS[group].title} 尚无当前状态。`, true);
    return;
  }
  values.forEach((value, index) => {
    byId(`${group}-target-${index}`).value = Number(value).toFixed(2);
  });
  state.initializedGroups.add(group);
}

function syncAllTargets(showMessage = true) {
  Object.keys(GROUPS).forEach(syncGroupTargets);
  ["left", "right"].forEach((side) => {
    const position = state.latestStatus?.state?.grippers?.[side]?.position;
    if (Number.isFinite(position)) {
      byId(`${side}-gripper-range`).value = position;
      updateGripperTargetText(side);
      state.initializedGrippers.add(side);
    }
  });
  const body = state.latestStatus?.state?.body;
  if (Number.isFinite(body?.height) && Number.isFinite(body?.pitch_deg)) {
    byId("body-height-target").value = Math.max(body.height, BODY_HEIGHT_MIN).toFixed(3);
    byId("body-pitch-target").value = body.pitch_deg;
    state.initializedBody = true;
  }
  if (showMessage) showToast("目标值已同步为当前状态。");
}

async function sendJointGroup(group) {
  try {
    const values = GROUPS[group].joints.map(([, , lower, upper], index) => {
      const value = readNumber(byId(`${group}-target-${index}`), "目标角度");
      if (value < lower || value > upper) {
        throw new Error(`整组目标中 ID ${GROUPS[group].joints[index][1]} / ${GROUPS[group].joints[index][0]} 为 ${value}°，超出 [${lower}, ${upper}]°。仅移动其他轴请使用该轴 ±。`);
      }
      return value;
    });
    await post("/api/motion/joint", { group, values_deg: values });
    showToast(`${GROUPS[group].title} 已提交。`);
    refreshStatus();
  } catch (error) {
    showToast(error.message, true);
  }
}

function updateGripperTargetText(side) {
  const position = Number(byId(`${side}-gripper-range`).value);
  byId(`${side}-gripper-target-text`).textContent = `目标: ${Math.round(position * 100)}%`;
}

function queueGripperSend(side, { immediate = false, notify = false } = {}) {
  const channel = state.gripperSend[side];
  const position = readNumber(byId(`${side}-gripper-range`), "夹爪目标");
  channel.pending = {
    position,
    notify: notify || Boolean(channel.pending?.notify),
  };
  window.clearTimeout(channel.timer);
  channel.timer = null;
  if (channel.inFlight) return;
  channel.timer = window.setTimeout(
    () => flushGripperSend(side),
    immediate ? 0 : 100,
  );
}

async function flushGripperSend(side) {
  const channel = state.gripperSend[side];
  if (channel.inFlight || channel.pending === null) return;
  const request = channel.pending;
  channel.pending = null;
  channel.timer = null;
  channel.inFlight = true;
  try {
    await post("/api/motion/gripper", { side, position: request.position });
    if (request.notify) {
      showToast(`${side === "left" ? "左" : "右"}夹爪已提交。`);
      refreshStatus();
    }
  } catch (error) {
    showToast(error.message, true);
  } finally {
    channel.inFlight = false;
    if (channel.pending !== null) {
      channel.timer = window.setTimeout(() => flushGripperSend(side), 100);
    }
  }
}

function setAndSendGripper(side, value) {
  byId(`${side}-gripper-range`).value = value;
  updateGripperTargetText(side);
  queueGripperSend(side, { immediate: true, notify: true });
}

async function holdPosition() {
  if (state.holdRequestRunning) return;
  const button = byId("hold-position-button");
  state.holdRequestRunning = true;
  button.disabled = true;
  try {
    const payload = await post("/api/motion/hold");
    if (payload.sent) {
      showToast(`已停止 JSON 位姿并保持当前位置: ${payload.json_motion.file}`);
      window.setTimeout(async () => {
        await refreshStatus();
        syncAllTargets(false);
      }, 600);
    } else {
      showToast("Dry run 已开启，保持命令未发送。", true);
    }
  } catch (error) {
    showToast(error.message, true);
  } finally {
    state.holdRequestRunning = false;
    await refreshStatus();
  }
}

async function sendBody() {  try {
    const height = readNumber(byId("body-height-target"), "height");
    const pitchDeg = readNumber(byId("body-pitch-target"), "pitch");
    if (height < BODY_HEIGHT_MIN || height > 1) {
      throw new Error(`height 必须在 ${BODY_HEIGHT_MIN.toFixed(3)} 到 1.000 之间。`);
    }
    await post("/api/motion/body", { height, pitch_deg: pitchDeg });
    showToast("height / pitch 已提交。");
    refreshStatus();
  } catch (error) {
    showToast(error.message, true);
  }
}

async function sendTcp(side, dx, dy, dz, planningOnly = false) {
  try {
    const frameInput = document.querySelector(`input[name="${side}-tcp-frame"]:checked`);
    const coordinateFrame = frameInput?.value || "waist";
    const result = await post(planningOnly ? "/api/tcp/plan" : "/api/motion/tcp", {
      side,
      dx_mm: dx,
      dy_mm: dy,
      dz_mm: dz,
      coordinate_frame: coordinateFrame,
    });
    showToast(result.accepted ? (result.planning_only ? "MoveIt仅规划任务已接受，不执行运动。" : "MoveIt TCP任务已接受，结果见执行状态。") :
      (result.plan?.target_xyzw_m ? "Dry run：目标已预览，尚未进行MoveIt规划。" : "Dry run：仅预览位移请求，请连接MoveIt读取实际TCP。"));
    if (result.plan) byId("command-preview").textContent = JSON.stringify(result.plan, null, 2);
    refreshStatus();
  } catch (error) {
    showToast(error.message, true);
  }
}

function updateStateView(status) {
  state.latestStatus = status;
  const jointSpeeds = status.joint_speed_settings;
  if (jointSpeeds) {
    for (const [id, key] of [["joint-default-speed", "default_speed_rad_s"], ["joint-max-speed", "max_speed_rad_s"]]) {
      const input = byId(id);
      if (document.activeElement !== input && input.dataset.dirty !== "true") input.value = jointSpeeds[key];
    }
    byId("joint-speed-saved").textContent = `已设 ${jointSpeeds.default_speed_rad_s} rad/s（${formatNumber(jointSpeeds.default_speed_rad_s * 180 / Math.PI)}°/s），上限 ${jointSpeeds.max_speed_rad_s} rad/s`;
  }

  const connected = Boolean(status.connected);
  const connection = byId("connection-state");
  connection.textContent = connected ? "反馈订阅已连接" : "未连接";
  const validCount = Object.values(status.state?.groups || {}).filter(g => g.valid).length;
  byId("safety-banner").textContent = `${status.demo ? "离线演示 · 模拟数据" : "天轶 2.0 Pro · 姿态控制台"} | 实时反馈 ${validCount}/5 组 | ${status.motion_allowed ? (status.dry_run ? "Dry run：仅预览命令" : "真实运动模式") : "Dry run：真实运动已锁定"}`;
  byId("command-preview").textContent = status.last_plan ? JSON.stringify(status.last_plan, null, 2) : "尚无命令预览";
  connection.classList.toggle("connected", connected);
  const holdButton = byId("hold-position-button");
  holdButton.disabled =
    !connected ||
    state.holdRequestRunning ||
    Boolean(status.hold_requested) ||
    !Boolean(status.json_motion);
  holdButton.classList.toggle("holding", Boolean(status.hold_requested));
  const age = status.state?.age_seconds;
  byId("state-age").textContent = Number.isFinite(age) ? `状态: ${age.toFixed(1)}s` : "状态: --";

  const dryRun = Boolean(status.dry_run);
  const toggle = byId("dry-run-toggle");
  if (document.activeElement !== toggle) {
    toggle.checked = dryRun;
  }
  toggle.disabled = !status.motion_allowed;
  toggle.title = status.motion_allowed ? "" : "只读或离线演示模式不允许真实运动";
  toggle.closest(".dry-run-control").classList.toggle("real-motion", !dryRun);

  Object.entries(GROUPS).forEach(([group, spec]) => {
    const values = status.state?.groups?.[group]?.values_deg;
    if (!Array.isArray(values) || !status.state.groups[group].valid) {
      spec.joints.forEach((_, index) => {
        const error = status.state?.groups?.[group]?.motors?.[index]?.error;
        byId(`${group}-current-${index}`).textContent = error ? `电机报错 ${error}` : "无有效反馈";
      });
      state.initializedGroups.delete(group);
      return;
    }
    values.forEach((value, index) => {
      const valueDeg = Number(value);
      byId(`${group}-current-${index}`).textContent = `${formatNumber(valueDeg, 2)}°`;
      if (!state.initializedGroups.has(group)) {
        byId(`${group}-target-${index}`).value = valueDeg.toFixed(2);
      }
    });
    state.initializedGroups.add(group);
  });

  const legModel = byId("leg-model-feedback");
  const legState = status.state?.groups?.leg;
  if (legModel) {
    const model = status.state?.leg_model;
    if (legState?.valid && model) {
      const control = status.leg_control || status.leg_test;
      const progress = control?.error || (control?.pending ? "已发送，等待到位" : control?.last_result) || (control?.enabled ? "腿部联动控制已开启" : "本次启动仅显示");
      const lines = Object.entries(model.model_deg).map(([name,value]) => {
        const bounds = model.model_limits_deg[name];
        const label = name === "first_leg_pitch_joint" ? "第一腿关节 first" : "第二腿关节 second";
        return `${label}：${formatNumber(value)}°\n模型范围 ${signedDegrees(bounds[0])} ～ ${signedDegrees(bounds[1])}`;
      });
      legModel.textContent = `天轶 2.0 耦合腿部 · 后端统一换算\n${lines.join('\n')}\n${model.model_within_limits ? "换算值落在模型范围内" : "换算值超出模型范围，请继续核查"}\n${progress}`;
      ['51_with_52_fixed', '52_with_51_fixed'].forEach((key,index) => {
        const interval = model.conditional_motor_ranges_deg[key];
        byId(`leg-range-${index}`).textContent = `模型联动范围\n${formatNumber(interval[0],1)}°～${formatNumber(interval[1],1)}°`;
      });
    } else {
      legModel.textContent = "模型换算：无有效实时反馈";
      [0,1].forEach(index => { byId(`leg-range-${index}`).textContent = "模型联动范围\n等待有效反馈"; });
    }
  }

  ["left", "right"].forEach((side) => {
    const settings = status.gripper_settings?.[side];
    const forceInput = byId(`${side}-gripper-force`);
    if (settings) {
      byId(`${side}-gripper-force-saved`).textContent = `已设 ${settings.force}`;
      if (document.activeElement !== forceInput && forceInput.dataset.dirty !== "true") {
        forceInput.value = settings.force;
      }
    }
    updateGripperCurrent(side, status.state?.grippers?.[side]);
    const position = status.state?.grippers?.[side]?.position;
    if (!Number.isFinite(position) || status.state.grippers[side].age_seconds > 1) {
      byId(`${side}-gripper-current`).textContent = "当前: 无有效反馈";
      state.initializedGrippers.delete(side);
      return;
    }
    byId(`${side}-gripper-current`).textContent = `当前: ${Math.round(position * 100)}%`;
    if (!state.initializedGrippers.has(side)) {
      byId(`${side}-gripper-range`).value = position;
      updateGripperTargetText(side);
      state.initializedGrippers.add(side);
    }
  });

  const body = status.state?.body;
  if (Number.isFinite(body?.height) && Number.isFinite(body?.pitch_deg)) {
    byId("body-height-current").textContent = `height: ${Number(body.height).toFixed(3)}`;
    byId("body-pitch-current").textContent = `pitch: ${formatNumber(Number(body.pitch_deg), 2)}°`;
    if (!state.initializedBody) {
      byId("body-height-target").value = Math.max(body.height, BODY_HEIGHT_MIN).toFixed(3);
      byId("body-pitch-target").value = body.pitch_deg;
      state.initializedBody = true;
    }
  }

  ["left", "right"].forEach((side) => {
    const planning = status.moveit_planner;
    byId(`${side}-moveit-status`).textContent = planning?.ready
      ? (status.posture_connected ? "正式MoveIt及轨迹控制器已就绪" : "正式MoveIt已就绪，请连接执行器")
      : "正式MoveIt服务尚未就绪，请运行 ./run.sh 并查看 moveit.log";
    const tcp = status.state?.tcp?.[side];
    const pose = byId(`${side}-tcp-pose`);
    if (!Array.isArray(tcp?.xyz_mm)) {
      pose.textContent = "TCP XYZ（waist_pitch_link）mm\n--";
      return;
    }
    const [x, y, z] = tcp.xyz_mm;
    const quat = Array.isArray(tcp.quaternion) ? tcp.quaternion.map((v) => Number(v).toFixed(3)).join(", ") : "--";
    pose.textContent = `TCP XYZ（waist_pitch_link）mm\nX ${Number(x).toFixed(1)}   Y ${Number(y).toFixed(1)}   Z ${Number(z).toFixed(1)}\nQuat [${quat}]`;
  });

  ["head", "left", "right"].forEach((key) => {
    const camera = status.cameras?.[key];
    const cameraStatus = byId(`${key}-camera-status`);
    if (camera?.available) {
      cameraStatus.textContent = `${camera.label} ${Number(camera.age_seconds).toFixed(1)}s`;
    } else if (camera?.subscribed) {
      cameraStatus.textContent = "等待图像";
    } else {
      cameraStatus.textContent = "未订阅";
    }
  });

  byId("chassis-reason").textContent = status.chassis?.reason || "底盘接口状态未知。";
  byId("execute-pose-button").disabled = !connected;
  byId("preview-pose-button").disabled = !connected;
  const captureGroups = selectedPoseGroups();
  byId("save-current-pose-button").disabled = !connected || !captureGroups.length || captureGroups.some(g => !status.state?.groups?.[g]?.valid);
  updateTask(status.active_task, status.last_task);
  updateLogs(status.logs || []);
}

function updateTask(activeTask, lastTask) {
  const pill = byId("motion-state");
  const task = activeTask || lastTask;
  pill.className = "status-pill";
  if (!task) {
    pill.textContent = "空闲";
  } else if (activeTask) {
    pill.textContent = `执行中: ${task.title}`;
    pill.classList.add("running");
  } else if (task.state === "error" || task.state === "failed") {
    pill.textContent = `失败: ${task.title}`;
    pill.classList.add("error");
  } else {
    pill.textContent = `${({previewed:"目标预览（未规划）",planned:"仅规划完成",completed:"执行完成",cancelled:"后续步骤已取消",sent:"已发送",running:"执行中"})[task.state] || task.state}: ${task.title}`;
  }
  document.querySelectorAll("[data-motion='true']").forEach((button) => {
    const isTcp = Boolean(button.closest(".tcp-panel"));
      button.disabled = Boolean(activeTask) || !state.latestStatus?.connected || Boolean((state.latestStatus?.leg_control || state.latestStatus?.leg_test)?.pending);
      if (isTcp && !state.latestStatus?.dry_run && !state.latestStatus?.posture_connected) button.disabled = true;
    const group = button.closest(".joint-panel")?.id?.replace("-group", "");
    if (group && (!state.latestStatus?.state?.groups?.[group]?.valid || GROUPS[group].blocked_reason)) button.disabled = true;
    if (group && GROUPS[group].blocked_reason) button.title = GROUPS[group].blocked_reason;
    if (group === "leg" && button.dataset.legTest) {
      const test = state.latestStatus?.leg_control || state.latestStatus?.leg_test;
      button.disabled = Boolean(activeTask) || !GROUPS.leg.test_step_enabled || !state.latestStatus?.connected || !state.latestStatus?.state?.groups?.leg?.valid || Boolean(test?.pending || test?.cooldown || test?.error);
      button.title = test?.error || (GROUPS.leg.test_step_enabled ? "腿部按所选步长点动；等待到位后再操作" : GROUPS.leg.blocked_reason);
    }
  });
  document.querySelectorAll("[data-tcp-plan]").forEach(button => {
    button.disabled = Boolean(activeTask) || !state.latestStatus?.posture_connected;
  });
}

function updateLogs(logs) {
  const output = byId("log-output");
  const nearBottom = output.scrollTop + output.clientHeight >= output.scrollHeight - 30;
  const text = logs.map((entry) => `[${entry.time}] ${entry.message}`).join("\n");
  if (output.textContent !== text) {
    output.textContent = text;
    if (nearBottom) output.scrollTop = output.scrollHeight;
  }
}

async function refreshStatus() {
  if (state.statusRequestRunning) return;
  state.statusRequestRunning = true;
  try {
    const status = await api("/api/status", { signal: AbortSignal.timeout(5000) });
    updateStateView(status);
    state.statusFailureSince = null;
  } catch (error) {
    const now = performance.now();
    if (state.statusFailureSince === null) state.statusFailureSince = now;
    if (state.latestStatus && now - state.statusFailureSince < 10000) {
      byId("connection-state").textContent = "状态查询延迟，正在重试";
      byId("state-age").textContent = "状态更新延迟；发送前由服务端检查实时反馈";
      return;
    }
    ["left", "right"].forEach(side => updateGripperCurrent(side, null));
    byId("connection-state").textContent = "服务连接中断";
    byId("safety-banner").textContent = `连接中断，停止提交新命令：${error.message}`;
    state.initializedGroups.clear();
    document.querySelectorAll("[data-motion], #execute-pose-button, #preview-pose-button, #save-current-pose-button").forEach(b => b.disabled = true);
  } finally {
    state.statusRequestRunning = false;
  }
}

async function refreshPoseFiles() {
  try {
    const payload = await api("/api/poses");
    const select = byId("pose-select");
    const previous = select.value;
    select.replaceChildren();
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = payload.files.length ? "请选择 JSON 姿态" : "项目内没有 JSON 文件";
    select.appendChild(placeholder);
    payload.files.forEach((file) => {
      const option = document.createElement("option");
      option.value = file;
      option.textContent = file;
      select.appendChild(option);
    });
    if (payload.files.includes(previous)) select.value = previous;
  } catch (error) {
    showToast(error.message, true);
  }
}

async function executePoseFile() {
  const file = byId("pose-select").value;
  if (!file) {
    showToast("请选择 JSON 位姿文件。", true);
    return;
  }
  try {
    await post("/api/motion/pose", { file });
    showToast(`JSON 位姿已提交: ${file}`);
    refreshStatus();
  } catch (error) {
    showToast(error.message, true);
  }
}

async function saveCurrentPose() {
  const filename = byId("pose-save-name").value.trim();
  try {
    const payload = await post("/api/poses/save", { filename, groups: selectedPoseGroups(), include_grippers: byId("pose-include-grippers").checked });
    showToast(`当前位姿已保存: ${payload.file}`);
    await refreshPoseFiles();
    byId("pose-select").value = payload.file;
  } catch (error) {
    showToast(error.message, true);
  }
}

function selectedPoseGroups() {
  return Array.from(document.querySelectorAll("#pose-capture-groups input:checked"), input => input.value);
}

async function previewPoseFile() {
  const file = byId("pose-select").value;
  if (!file) { showToast("请选择 JSON 位姿文件。", true); return; }
  try {
    const result = await post("/api/poses/preview", {file});
    byId("command-preview").textContent = JSON.stringify(result.plan, null, 2);
    showToast(`位姿已校验预览，未发送: ${file}`);
    refreshStatus();
  } catch (error) { showToast(error.message, true); }
}

function refreshCameraImages() {
  if (!state.latestStatus) return;
  ["head", "left", "right"].forEach((key) => {
    if (!state.latestStatus.cameras?.[key]?.available) return;
    const image = byId(`camera-${key}`);
    image.src = `/api/cameras/${key}.jpg?t=${Date.now()}`;
  });
}

function configureTabs() {
  document.querySelectorAll(".tab-button").forEach((button) => {
    button.addEventListener("click", () => {
      const target = button.dataset.tab;
      document.querySelectorAll(".tab-button").forEach((item) => item.classList.toggle("active", item === button));
      document.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.toggle("active", panel.id === `tab-${target}`));
    });
  });
}

function configureSystemActions() {
  for (const id of ["joint-default-speed", "joint-max-speed"]) {
    byId(id).addEventListener("input", event => { event.target.dataset.dirty = "true"; });
  }
  byId("save-joint-speed-button").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      const settings = {
        default_speed_rad_s: readNumber(byId("joint-default-speed"), "默认速度"),
        max_speed_rad_s: readNumber(byId("joint-max-speed"), "速度上限"),
      };
      const result = await post("/api/settings/joint-speed", settings);
      for (const [id, key] of [["joint-default-speed", "default_speed_rad_s"], ["joint-max-speed", "max_speed_rad_s"]]) {
        if (Number(byId(id).value) === settings[key]) byId(id).dataset.dirty = "false";
      }
      showToast(`关节速度${result.saved ? "已保存" : "已更新（本次会话）"}，后续动作生效；未发送动作。`);
      refreshStatus();
    } catch (error) {
      showToast(error.message, true);
    } finally {
      button.disabled = false;
    }
  });

  byId("connect-button").addEventListener("click", async () => {
    try {
      const response = await post("/api/connect");
      showToast(response.message || "Station 已连接。");
      refreshStatus();
    } catch (error) {
      showToast(error.message, true);
    }
  });
  byId("disconnect-button").addEventListener("click", async () => {
    try {
      const response = await post("/api/disconnect");
      showToast(response.message || "已断开。");
      refreshStatus();
    } catch (error) {
      showToast(error.message, true);
    }
  });
  byId("refresh-state-button").addEventListener("click", async () => {
    try {
      await post("/api/state/refresh");
      showToast("状态刷新已请求。");
      refreshStatus();
    } catch (error) {
      showToast(error.message, true);
    }
  });
  byId("dry-run-toggle").addEventListener("change", async (event) => {
    const nextDryRun = event.target.checked;
    try {
      await post("/api/settings", { dry_run: nextDryRun });
      showToast(nextDryRun ? "Dry run 已开启。" : "真实运动控制已开启。", !nextDryRun);
      refreshStatus();
    } catch (error) {
      event.target.checked = !nextDryRun;
      showToast(error.message, true);
    }
  });
  byId("sync-targets-button").addEventListener("click", () => syncAllTargets());
  byId("hold-position-button").addEventListener("click", holdPosition);
  byId("body-send-button").addEventListener("click", sendBody);
  byId("start-cameras-button").addEventListener("click", async () => {
    try {
      await post("/api/cameras/start");
      showToast("已请求订阅；未配置或未启动的相机请查看日志。");
      refreshStatus();
    } catch (error) {
      showToast(error.message, true);
    }
  });
  byId("stop-cameras-button").addEventListener("click", async () => {
    try {
      await post("/api/cameras/stop");
      showToast("相机订阅已停止。");
      refreshStatus();
    } catch (error) {
      showToast(error.message, true);
    }
  });
  byId("refresh-poses-button").addEventListener("click", refreshPoseFiles);
  byId("execute-pose-button").addEventListener("click", executePoseFile);
  byId("preview-pose-button").addEventListener("click", previewPoseFile);
  byId("save-current-pose-button").addEventListener("click", saveCurrentPose);
}

async function init() {
  try { GROUPS = (await api("/api/schema")).groups; }
  catch (error) { showToast(error.message, true); return; }
  if (GROUPS.leg?.blocked_reason) {
    GROUPS.leg.blocked_reason = GROUPS.leg.test_step_enabled ? "已适配耦合腿部，使用 ± 联动控制；目标框只读，整组手动控制禁用，JSON 姿态支持腿部" : "腿部配置已保存，本次启动未开放联动控制";
  }
  buildJointPanels();
  buildGripperPanel("left");
  buildGripperPanel("right");
  buildTcpPanel("left");
  buildTcpPanel("right");
  Object.entries(GROUPS).forEach(([group, spec]) => {
    if (spec.blocked_reason) {
      const note = document.createElement("p"); note.className = "inline-warning"; note.textContent = spec.blocked_reason;
      byId(`${group}-group`).appendChild(note);
    }
  });
  configureTabs();
  configureSystemActions();
  refreshStatus();
  refreshPoseFiles();
  configurePostures();
  window.setInterval(refreshStatus, 500);
  window.setInterval(refreshCameraImages, 200);
}


async function refreshPostures() {
  const settings = await api("/api/postures");
  const select = byId("posture-alias"), previous = select.value;
  select.replaceChildren();
  for (const [alias, entry] of Object.entries(settings.aliases)) {
    const option = document.createElement("option");
    option.value = alias;
    option.textContent = alias + " · " + entry.file;
    option.title = entry.description || "";
    select.appendChild(option);
  }
  if (previous in settings.aliases) select.value = previous;
  byId("posture-scale").value = settings.speed_scale;
  byId("posture-connect").textContent = settings.connected ? "MoveIt 已连接" : "连接共享 MoveIt 执行器";
}
function configurePostures() {
  const actions = {
    "posture-reload": ["/api/postures/reload", () => ({})],
    "posture-speed": ["/api/postures/speed", () => ({speed_scale:Number(byId("posture-scale").value)})],
    "posture-connect": ["/api/postures/connect", () => ({})],
    "posture-disconnect": ["/api/postures/disconnect", () => ({})],
    "posture-preview": ["/api/postures/preview", () => ({alias:byId("posture-alias").value})],
    "posture-move": ["/api/postures/move", () => ({alias:byId("posture-alias").value})],
  };
  for (const [id, [url, payload]] of Object.entries(actions)) {
    byId(id).onclick = async () => {
      byId(id).disabled = true;
      try {
        const result = await post(url, payload());
        if (result.plan) byId("command-preview").textContent = JSON.stringify(result.plan, null, 2);
        showToast(result.accepted ? "姿态任务已接受" : result.plan ? "目标与阶段已预览，未进行MoveIt规划" : "设置已更新");
        await refreshPostures();
      } catch (error) { showToast(error.message, true); }
      finally { byId(id).disabled = false; }
    };
  }
  byId("posture-cancel").onclick = async () => {
    try {
      const job = await api("/api/postures/status");
      if (job) {
        await post("/api/postures/cancel", {id:job.id});
        showToast("已请求取消：身体轨迹可取消当前目标；MoveIt双臂调用只取消后续步骤，以反馈为准。");
      }
    } catch (error) { showToast(error.message, true); }
  };
  refreshPostures().catch(error => showToast(error.message, true));
  window.setInterval(async () => {
    try {
      const job = await api("/api/postures/status");
      if (job) byId("posture-job").textContent =
        job.title + " · " + job.state + " · 阶段 " + job.stage + "/" + job.stage_count +
        (job.body_sample ? " · 插值 " + job.body_sample : "") +
        (job.cancel_requested && job.state === "running" ? " · 已请求取消后续步骤，当前MoveIt调用仍在等待" : "") +
        (job.error ? " · " + job.error : "");
    } catch (error) { byId("posture-job").textContent = error.message; }
  }, 1000);
}

init();
