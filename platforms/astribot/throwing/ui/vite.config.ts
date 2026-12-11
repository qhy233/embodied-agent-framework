import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// 宿主 app 通过 import map 提供的共享依赖——不要打包进来。
// 运行时它们会解析到宿主的实例（同一个 React、同一份 stores）。
// platform-client 1.17.1-407+ 同时提供 @astribot/ui 与 stores 子路径。
const SHARED_EXTERNALS = [
  'react',
  'react/jsx-runtime',
  'react-dom',
  '@astribot/ui',
  '@astribot/ui/stores',
];

const isMock = process.env.VITE_MOCK === 'true';
const viteBase = process.env.VITE_BASE ?? (isMock ? './' : '/');

// mock 开发（`astribot app dev --mock`）：前端经 /app/<port> 访问本地 mock 后端
// （CLI 同时拉起的 python 进程）。stores 拼出的地址是 `${origin}/app/<port>/api/...`，
// 这里把它代理到本地后端端口（由 CLI 经 VITE_APP_PORT 注入）。
const mockPort = process.env.VITE_APP_PORT;
const mockProxy =
  isMock && mockPort
    ? {
        [`/app/${mockPort}`]: {
          target: `http://127.0.0.1:${mockPort}`,
          changeOrigin: true,
          rewrite: (p: string) => p.replace(`/app/${mockPort}`, ''),
        },
      }
    : undefined;

export default defineConfig({
  plugins: [react()],
  base: viteBase,
  server: mockProxy ? { proxy: mockProxy } : undefined,
  // @astribot/ui/stores 已是瘦身版，运行时不再传递依赖 @astribot/cloud-client
  // / @astribot/os-sdk（平台重依赖已在 astribot_ui_kit 中剥离），mock 模式下
  // 直接使用真实 stores，无需再为平台 peer 依赖打桩。
  ...(isMock
    ? {}
    : {
        build: {
          lib: {
            entry: 'src/App.tsx',
            formats: ['es'],
            fileName: 'component',
          },
          rollupOptions: {
            external: SHARED_EXTERNALS,
          },
          outDir: 'dist',
          emptyOutDir: true,
        },
      }),
});
