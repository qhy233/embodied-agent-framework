import astribotPreset from '@astribot/ui/tailwind-preset';

/** @type {import('tailwindcss').Config} */
export default {
  // 复用 astribot_ui_kit 发布的 preset（design token / fontFamily / borderRadius
  // 全部由 @astribot/ui/tailwind-preset 提供，与宿主 CSS 变量对齐），避免在此重复维护。
  presets: [astribotPreset],
  content: ['./src/**/*.{ts,tsx}', './node_modules/@astribot/ui/dist/**/*.js'],
};
