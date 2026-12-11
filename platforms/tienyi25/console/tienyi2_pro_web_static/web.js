"use strict";

const BODY_HEIGHT_MIN = 0.455;

const GROUPS = {
  head: {
    title: "头部 3 关节",
    joints: [
      ["偏航 Yaw", 1, -90, 90],
      ["俯仰 Pitch", 2, -25, 25],
      ["横滚 Roll", 3, -26, 26],
    ],
  },
  left_arm: {
    title: "左臂 7 关节",
    joints: [
      ["肩俯仰", 11, -170, 170],
      ["肩横滚", 12, -15, 150],
      ["肩偏航", 13, -170, 170],
      ["肘俯仰", 14, -150, 15],
      ["肘偏航", 15, -170, 170],
      ["腕俯仰", 16, -45, 60],
      ["腕横滚", 17, -95, 95],
    ],
  },
  right_arm: {
    title: "右臂 7 关节",
    joints: [
      ["肩俯仰", 21, -170, 170],
      ["肩横滚", 22, -150, 15],
      ["肩偏航", 23, -170, 170],
      ["肘俯仰", 24, -150, 15],
      ["肘偏航", 25, -170, 170],
      ["腕俯仰", 26, -45, 60],
      ["腕横滚", 27, -95, 95],
    ],
  },
  waist: {
    title: "腰部 2 关节",
    joints: [
      ["腰偏航", 31, -180, 180],
      ["腰俯仰", 32, 0, 125],
    ],
  },
  leg: {
    title: "腿部 2 关节",
    joints: [
      ["腿关节 1", 51, -115, 0],
      ["腿关节 2", 52, 0, 125],
    ],
  },
};

const state = {
  token: "",
  latestStatus: null,
  toastTimer: null,
  initializedGroups: new Set(),
  initializedGrippers: new Set(),
  gripperSend: {
    left: { timer: null, inFlight: false, pending: null },
    right: { timer: null, inFlight: false, pending: null },
  },
  initializedBody: false,
  holdRequestRunning: false,
  statusRequestRunning: false,
};

function byId(id) {
  return document.getElementById(id);
}

function formatNumber(value, digits = 2) {
  return Number.isFinite(value) ? value.toFixed(digits) : "--";
}

function showToast(message, isError = false) {
  const toast = byId("toast");
  toast.textContent = message;
  toast.classList.toggle("error", isError);
  toast.classList.add("visible");
  window.clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => toast.classList.remove("visible"), 3600);
}

function readToken() {
  const query = new URLSearchParams(window.location.search);
  const fromUrl = query.get("token");
  if (fromUrl) {
    window.sessionStorage.setItem("tienyi-web-token", fromUrl);
    query.delete("token");
    const cleanUrl = `${window.location.pathname}${query.toString() ? `?${query}` : ""}`;
    window.history.replaceState({}, "", cleanUrl);
  }
  state.token = fromUrl || window.sessionStorage.getItem("tienyi-web-token") || "";
  if (!state.token) {
    showToast("缺少访问令牌。请使用服务终端输出的完整 URL 打开页面。", true);
  }
}

async function api(path, options = {}) {
  if (!state.token) {
    throw new Error("缺少访问令牌。请重新从服务终端复制 URL。 ");
  }
  const headers = { "X-Tienyi-Token": state.token, ...(options.headers || {}) };
  const response = await fetch(path, { ...options, headers });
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
    const rows = spec.joints.map(([label, motorId, lower, upper], index) => `
      <tr>
        <td class="joint-label">${label}<small>ID ${motorId}</small></td>
        <td class="current" id="${group}-current-${index}">--</td>
        <td><input class="joint-target" id="${group}-target-${index}" type="number" min="${lower}" max="${upper}" step="0.1" value="0" inputmode="decimal"></td>
        <td><button class="step-button" data-step-group="${group}" data-step-index="${index}" data-step-direction="-1" title="减小目标角度" aria-label="减小 ${label} 目标角度">-</button></td>
        <td><button class="step-button" data-step-group="${group}" data-step-index="${index}" data-step-direction="1" title="增大目标角度" aria-label="增大 ${label} 目标角度">+</button></td>
      </tr>`).join("");
    panel.innerHTML = `
      <header><h2>${spec.title}</h2></header>
      <table class="joint-table">
        <thead><tr><th>关节 / ID</th><th class="current-heading">当前 °</th><th>目标 °</th><th colspan="2"></th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <div class="group-actions">
        <button class="button" data-sync-group="${group}">本组目标=当前</button>
        <button class="button primary" data-send-group="${group}" data-motion="true">发送</button>
      </div>`;
  });

  document.querySelectorAll("[data-step-group]").forEach((button) => {
    button.addEventListener("click", () => {
      const group = button.dataset.stepGroup;
      const index = Number(button.dataset.stepIndex);
      const direction = Number(button.dataset.stepDirection);
      adjustJointTarget(group, index, direction);
      sendJointGroup(group);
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
    <div class="gripper-actions">
      <button class="button" data-gripper-open="${side}" data-motion="true">全开</button>
      <button class="button" data-gripper-close="${side}" data-motion="true">全闭</button>
    </div>`;
  byId(`${side}-gripper-range`).addEventListener("input", () => {
    updateGripperTargetText(side);
    queueGripperSend(side);
  });
  panel.querySelector("[data-gripper-open]").addEventListener("click", () => setAndSendGripper(side, 0));
  panel.querySelector("[data-gripper-close]").addEventListener("click", () => setAndSendGripper(side, 1));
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
    <header><h2>${displaySide} TCP 末端微调</h2></header>
    <div id="${side}-tcp-pose" class="tcp-pose">TCP XYZ（机身）mm\n--</div>
    <fieldset class="tcp-frame-selector" aria-label="${displaySide} TCP 位移坐标系">
      <label>
        <input type="radio" name="${side}-tcp-frame" value="waist" checked>
        <span>机身坐标</span>
      </label>
      <label>
        <input type="radio" name="${side}-tcp-frame" value="tcp">
        <span>夹爪坐标</span>
      </label>
    </fieldset>
    <label class="compact-field">点动步长 <input id="${side}-tcp-step" type="number" min="0.1" max="10" step="0.1" value="1"> mm</label>
    <div class="tcp-axis-grid">${rows}</div>
    <div class="form-grid three-columns">
      <label>dx mm<input id="${side}-tcp-dx" type="number" min="-20" max="20" step="0.1" value="0"></label>
      <label>dy mm<input id="${side}-tcp-dy" type="number" min="-20" max="20" step="0.1" value="0"></label>
      <label>dz mm<input id="${side}-tcp-dz" type="number" min="-20" max="20" step="0.1" value="0"></label>
    </div>
    <button class="button primary full-width" data-tcp-send="${side}" data-motion="true">执行 XYZ 微调</button>`;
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
  const value = Number(input.value);
  if (!Number.isFinite(value)) {
    throw new Error(`${name} 必须是数值。`);
  }
  return value;
}

function adjustJointTarget(group, index, direction) {
  const input = byId(`${group}-target-${index}`);
  const step = readNumber(byId("joint-step"), "关节步长");
  const [, , lower, upper] = GROUPS[group].joints[index];
  const next = Math.min(upper, Math.max(lower, readNumber(input, "目标角度") + direction * step));
  input.value = next.toFixed(3);
}

function currentGroupValues(group) {
  const values = state.latestStatus?.state?.groups?.[group]?.values_deg;
  return Array.isArray(values) ? values : null;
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
        throw new Error(`${GROUPS[group].joints[index][0]} 超出范围。`);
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

async function sendTcp(side, dx, dy, dz) {
  try {
    const frameInput = document.querySelector(`input[name="${side}-tcp-frame"]:checked`);
    const coordinateFrame = frameInput?.value || "waist";
    await post("/api/motion/tcp", {
      side,
      dx_mm: dx,
      dy_mm: dy,
      dz_mm: dz,
      coordinate_frame: coordinateFrame,
    });
    const frameLabel = coordinateFrame === "tcp" ? "夹爪坐标" : "机身坐标";
    showToast(`${side === "left" ? "左" : "右"}臂 TCP 微调已提交（${frameLabel}）。`);
    refreshStatus();
  } catch (error) {
    showToast(error.message, true);
  }
}

function updateStateView(status) {
  state.latestStatus = status;
  const connected = Boolean(status.connected);
  const connection = byId("connection-state");
  connection.textContent = connected ? "已连接" : "未连接";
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
  toggle.closest(".dry-run-control").classList.toggle("real-motion", !dryRun);

  Object.entries(GROUPS).forEach(([group, spec]) => {
    const values = status.state?.groups?.[group]?.values_deg;
    if (!Array.isArray(values)) return;
    values.forEach((value, index) => {
      const valueDeg = Number(value);
      byId(`${group}-current-${index}`).textContent = `${formatNumber(valueDeg, 2)}°`;
      if (!state.initializedGroups.has(group)) {
        byId(`${group}-target-${index}`).value = valueDeg.toFixed(2);
      }
    });
    state.initializedGroups.add(group);
  });

  ["left", "right"].forEach((side) => {
    const position = status.state?.grippers?.[side]?.position;
    if (!Number.isFinite(position)) return;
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
    const tcp = status.state?.tcp?.[side];
    const pose = byId(`${side}-tcp-pose`);
    if (!Array.isArray(tcp?.xyz_mm)) {
      pose.textContent = "TCP XYZ（机身）mm\n--";
      return;
    }
    const [x, y, z] = tcp.xyz_mm;
    const quat = Array.isArray(tcp.quaternion) ? tcp.quaternion.map((v) => Number(v).toFixed(3)).join(", ") : "--";
    pose.textContent = `TCP XYZ（机身）mm\nX ${Number(x).toFixed(1)}   Y ${Number(y).toFixed(1)}   Z ${Number(z).toFixed(1)}\nQuat [${quat}]`;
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
  } else if (task.state === "error") {
    pill.textContent = `失败: ${task.title}`;
    pill.classList.add("error");
  } else {
    pill.textContent = `完成: ${task.title}`;
  }
  document.querySelectorAll("[data-motion='true']").forEach((button) => {
    button.disabled = Boolean(activeTask);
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
  if (state.statusRequestRunning || !state.token) return;
  state.statusRequestRunning = true;
  try {
    updateStateView(await api("/api/status"));
  } catch (error) {
    if (state.latestStatus !== null) showToast(error.message, true);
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
    const payload = await post("/api/poses/save", { filename });
    showToast(`当前位姿已保存: ${payload.file}`);
    await refreshPoseFiles();
    byId("pose-select").value = payload.file;
  } catch (error) {
    showToast(error.message, true);
  }
}

function refreshCameraImages() {
  if (!state.token || !state.latestStatus) return;
  ["head", "left", "right"].forEach((key) => {
    if (!state.latestStatus.cameras?.[key]?.available) return;
    const image = byId(`camera-${key}`);
    image.src = `/api/cameras/${key}.jpg?token=${encodeURIComponent(state.token)}&t=${Date.now()}`;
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
    if (!nextDryRun && !window.confirm("确认关闭 Dry run 并允许真实机器人运动？")) {
      event.target.checked = true;
      return;
    }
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
      showToast("相机订阅已启动。");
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
  byId("save-current-pose-button").addEventListener("click", saveCurrentPose);
}

function init() {
  readToken();
  buildJointPanels();
  buildGripperPanel("left");
  buildGripperPanel("right");
  buildTcpPanel("left");
  buildTcpPanel("right");
  configureTabs();
  configureSystemActions();
  refreshStatus();
  refreshPoseFiles();
  window.setInterval(refreshStatus, 500);
  window.setInterval(refreshCameraImages, 200);
}

init();
