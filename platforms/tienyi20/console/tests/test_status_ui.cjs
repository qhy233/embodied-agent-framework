const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync(process.argv[2] || require('node:path').join(__dirname, '../static/web.js'), 'utf8').replace(/\ninit\(\);\s*$/, '\n');
let now = 100;
const elements = new Map();
const buttons = [{ disabled: false }, { disabled: false }];
const context = vm.createContext({
  console, performance: { now: () => now },
  AbortSignal: { timeout: ms => ({ ms }) },
  document: {
    getElementById: id => {
      if (!elements.has(id)) elements.set(id, { textContent: '' });
      return elements.get(id);
    },
    querySelectorAll: () => buttons,
  },
});
vm.runInContext(source, context);
async function run(code) { return vm.runInContext(`(async () => { ${code} })()`, context); }
(async () => {
  await run(`
    api = async () => { throw new Error('timeout'); };
    updateGripperCurrent = () => {};
    updateStateView = status => {
      state.latestStatus = status;
      document.querySelectorAll().forEach(b => b.disabled = false);
    };
    state.latestStatus = { connected: true };
    await refreshStatus();
  `);
  assert(buttons.every(b => !b.disabled), 'one delayed poll must not disable controls');
  assert.match(elements.get('connection-state').textContent, /延迟/);
  now += 10001;
  await run('await refreshStatus();');
  assert(buttons.every(b => b.disabled), 'persistent loss must disable controls');
  await run('api = async () => ({ connected: true }); await refreshStatus();');
  assert(buttons.every(b => !b.disabled), 'fresh status must restore controls');
  assert.equal(await run('return state.statusFailureSince;'), null);
  await run(`state.latestStatus = null; api = async () => { throw new Error('offline'); }; await refreshStatus();`);
  assert(buttons.every(b => b.disabled), 'no initial status must never enable controls');
  console.log('PASS: transient delay, sustained loss, recovery, and initial offline state');
})().catch(error => { console.error(error); process.exitCode = 1; });
