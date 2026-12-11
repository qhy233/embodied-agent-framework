import os
from typing import Optional, Type

from robot.utils.config import Config


def run_controller_entrypoint(controller_cls: Type) -> None:
    api_key = os.getenv("ZHIPUAI_API_KEY")
    if not api_key:
        print("请设置智谱AI API密钥:")
        print("export ZHIPUAI_API_KEY='CHANGE_ME'")
        api_key = input("或者在这里输入API密钥: ").strip()
        if not api_key:
            print("未设置API密钥，程序退出")
            return

    robot_ip_left = Config.ROBOT_IP_LEFT
    robot_ip_right = Config.ROBOT_IP_RIGHT
    use_voice_input = resolve_voice_input_mode()
    print_voice_mode_hint(use_voice_input)

    try:
        print("\n🚀 正在初始化语音机器人控制器...")
        controller = controller_cls(
            robot_ip_left=robot_ip_left,
            robot_ip_right=robot_ip_right,
            zhipuai_api_key=api_key,
            device="cpu",
            use_voice_input=use_voice_input,
        )
        print_controller_banner(controller, robot_ip_left, robot_ip_right)
        controller.run()
    except Exception as exc:
        print(f"程序启动失败: {exc}")
        import traceback

        traceback.print_exc()


def resolve_voice_input_mode() -> Optional[bool]:
    print("\n🎛️ 请选择输入模式:")
    print("1. 语音输入 (使用麦克风)")
    print("2. 文本输入 (键盘输入)")
    print("3. 自动检测 (有音频设备时使用语音输入)")
    forced_mode = os.getenv("USE_VOICE_INPUT", "").lower()
    if forced_mode in {"0", "false", "text"}:
        print("🔧 检测到 USE_VOICE_INPUT 环境变量，强制使用文本输入")
        return False
    if forced_mode in {"1", "true", "voice"}:
        print("🔧 检测到 USE_VOICE_INPUT 环境变量，强制使用语音输入")
        return True
    if forced_mode == "auto":
        print("🔧 检测到 USE_VOICE_INPUT=auto，使用自动检测")
        return None
    return False


def print_voice_mode_hint(use_voice_input: Optional[bool]) -> None:
    if use_voice_input or use_voice_input is None:
        print("\n🎯 VAD模式说明:")
        print("✅ 使用优化版Silero VAD（音频累积+重采样）")
        print("📍 核心功能：持续监听 → 音频累积 → 重采样 → Silero检测 → 智能回溯")
        print("💡 如果Silero VAD失败，会自动回退到环形缓冲区+基础VAD模式")


def print_controller_banner(controller, robot_ip_left: str, robot_ip_right: str) -> None:
    print("\n" + "=" * 60)
    print("🤖 语音机器人控制器初始化完成！")
    if controller.recorder:
        if hasattr(controller.recorder, "advanced_vad") and controller.recorder.advanced_vad:
            if controller.recorder.advanced_vad.vad_available:
                print("🎯 VAD模式: Silero VAD优化版（音频累积+重采样）")
                print("⚡ 智能语音检测已启用，适合嘈杂环境")
            else:
                print("🎯 VAD模式: 环形缓冲区 + 基础VAD（回退模式）")
                print("⚡ 智能缓冲录音已启用，解决背景噪声问题")
        else:
            print("🎯 VAD模式: 传统基础VAD")
        print(f"🎤 音频输入: {controller.recorder.audio_manager.sample_rate}Hz")
    else:
        print("⌨️ 输入模式: 文本输入")

    print(f"🔗 机器人地址: {robot_ip_left} 和 {robot_ip_right}")
    print("=" * 60)
    print("\n📖 使用说明:")
    if controller.wake_matcher:
        print("1. 机器人处于休眠状态，请先说唤醒词：'家卡同学'")
        print("2. 唤醒后可以说动作指令或进行聊天")
        print("3. 说退下指令让机器人重新进入休眠：'退下'、'休息'等")
    else:
        print("1. 直接说话或输入指令")
        print("2. 支持动作指令和聊天对话")

    if controller.recorder and hasattr(controller.recorder, "advanced_vad") and controller.recorder.advanced_vad:
        if controller.recorder.advanced_vad.vad_available:
            print("4. Silero VAD会智能识别语音，环形缓冲区确保录音完整性")
        else:
            print("4. 环形缓冲区+智能回溯会自动过滤背景噪声，只保存纯净语音")

    print("5. 按 Ctrl+C 退出程序")
    print()
