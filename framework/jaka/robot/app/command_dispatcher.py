import os
import tempfile
import threading
import time
from typing import Any

from tools.logging.task_logger import log_error, log_info, log_success, log_warning

from robot.control.executor import SkillRuntime


class CommandDispatcher:
    """State machine and command routing for the voice robot controller."""

    SIMPLE_ACTIONS = {"greet", "shake_head", "nod", "bow"}

    def __init__(self, controller: Any) -> None:
        self.controller = controller

    def process_voice_command(self) -> bool:
        self.controller._input_start_time = time.time()
        text = self.get_voice_input()
        if not text:
            return False
        if self.controller.robot_state == "sleeping":
            return self.handle_sleeping_state(text)
        if self.controller.robot_state == "awake":
            return self.handle_awake_state(text)
        self.controller.robot_state = "sleeping"
        return False

    def get_voice_input(self) -> str:
        controller = self.controller
        if not controller.recorder:
            prompt = (
                "请输入唤醒词（家卡同学）或输入'stats'查看计时统计: "
                if controller.robot_state == "sleeping"
                else "请输入动作指令或退下指令，或输入'stats'查看计时统计: "
            )
            text = input(prompt).strip()
            if text.lower() == "stats":
                controller._show_timing_stats()
                return ""
            controller._input_end_time = time.time()
            return text

        try:
            if controller.robot_state == "sleeping":
                print("😴 机器人休眠中，请说唤醒词...")
                print("🎤 请说：家卡同学")
            else:
                print("👂 机器人等待指令中...")
                print("🎤 请说动作指令：回到待机位置、上下摆动、左右摆动、摇头")
                print("💤 或说退下指令：退下、休息、再见等")
                print("📊 或说'统计'查看计时统计")

            controller.recorder.start_recording(use_vad=True)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                audio_filename = tmp_file.name
            controller.artifacts.register_temp_audio(audio_filename)

            if not controller.recorder.save_audio(audio_filename):
                print("录音失败")
                controller.artifacts.discard_temp_audio(audio_filename)
                return ""

            try:
                if not controller.recognizer:
                    print("语音识别不可用")
                    return ""
                asr_start_time = time.time()
                try:
                    text = controller.recognizer.recognize(audio_filename)
                except Exception as asr_error:
                    print(f"⚠️ SenseVoice语音识别失败: {asr_error}")
                    return ""

                asr_end_time = time.time()
                controller._input_end_time = asr_end_time
                if hasattr(controller, "_input_start_time"):
                    total_input_duration = asr_end_time - controller._input_start_time
                    print(f"⏱️ 语音输入耗时: {total_input_duration:.2f}秒")
                print(f"🎯 SenseVoice语音识别结果: {text}")
                print(f"⏱️ 语音转文字耗时: {asr_end_time - asr_start_time:.2f}秒")

                if not controller.use_voice_input and (
                    "统计" in text or "计时" in text or "时间" in text
                ):
                    controller._show_timing_stats()
                    return ""
                return text
            finally:
                try:
                    if os.path.exists(audio_filename):
                        os.unlink(audio_filename)
                        controller.artifacts.discard_temp_audio(audio_filename)
                        print(f"🗑️ 已删除临时录音文件: {os.path.basename(audio_filename)}")
                except Exception as exc:
                    print(f"⚠️ 删除临时录音文件失败: {exc}")
        finally:
            if controller.recorder:
                controller.recorder.cleanup()

    def handle_sleeping_state(self, text: str) -> bool:
        controller = self.controller
        if not controller.wake_matcher:
            return self.process_action_command(text)

        log_info("🎤 休眠状态: 检测唤醒词...")
        wake_detected, _ = controller.wake_matcher.detect_wake_word(text)
        if not wake_detected:
            log_warning(f"😴 非唤醒词，继续休眠: '{text}'")
            print("😴 机器人还在休眠中，请说唤醒词：JAKA同学")
            return False

        log_success(f"🎉 唤醒词检测成功: '{text}'")
        print("🎉 机器人被唤醒！")
        print("🤖 你好！我已准备好接受您的指令。")
        self.play_and_execute_action("你好，我是家卡同学，很高兴见到你！", "greet")
        controller.robot_state = "awake"
        log_success("✅ 机器人状态切换: sleeping → awake")
        print("✅ 机器人已唤醒，准备接收指令")
        return True

    def play_and_execute_action(self, audio_text: str, action: str) -> bool:
        result_holder = {"success": False}

        def play_audio_thread() -> None:
            self.controller._play_cached_audio(audio_text)

        def execute_action_thread() -> None:
            print(f"模拟执行动作 in _play_and_execute_action: {action}")
            success = True
            print(f"{'✅' if success else '❌'} {action}动作执行{'成功' if success else '失败'}")
            result_holder["success"] = success

        audio_thread = threading.Thread(target=play_audio_thread)
        action_thread = threading.Thread(target=execute_action_thread)
        audio_thread.start()
        action_thread.start()
        audio_thread.join()
        action_thread.join()
        return result_holder["success"]

    def handle_awake_state(self, text: str) -> bool:
        controller = self.controller
        if not text.strip():
            log_warning("⚠️ 唤醒状态: 未识别到有效文本")
            print("未识别到有效文本")
            return False

        log_info("🎤 唤醒状态: 检测退下指令...")
        if controller.wake_matcher and controller.wake_matcher.detect_dismiss_command(text):
            log_success(f"👋 退下指令检测成功: '{text}'")
            print("🤖 好的，我去休息了。需要时请叫我！")
            self.play_and_execute_action("好的，我去休息了。需要时请叫我！", "nod")
            controller.robot_state = "sleeping"
            log_success("✅ 机器人状态切换: awake → sleeping")
            print("😴 机器人已进入休眠状态")
            return True

        log_info("💬 唤醒状态: 处理指令命令...")
        return self.process_action_command(text)

    def process_action_command(self, text: str) -> bool:
        controller = self.controller
        total_start_time = time.time()
        print(f"⏱️ 开始处理指令: {text[:30]}...")
        log_info(f"🔄 开始处理指令: {text}")

        if any(kw in text for kw in controller.intro_keywords):
            intro_text = (
                "我是人工智能助手，专为提供信息、解答疑问和协助解决问题而设计。"
                "我可以处理各种查询，并尽力提供准确、有用的回答。"
            )
            log_info("📝 自我介绍请求检测到")
            print(f"🤖 {intro_text}")
            tts_play_start_time = time.time()
            audio_file_path = controller._play_cached_audio(intro_text)
            audio_duration = (
                controller.audio_player.get_audio_duration(audio_file_path)
                if audio_file_path and os.path.exists(audio_file_path)
                else 0.0
            )
            true_response_time = (tts_play_start_time - total_start_time) - audio_duration
            print(f"🚀 自我介绍响应准备完成，耗时: {tts_play_start_time - total_start_time:.2f}秒")
            print(f"🎯 真正的响应准备时间（减去播放时长）: {true_response_time:.2f}秒")
            return True

        text_gen_start_time = time.time()
        print("🧠 正在调用LLM处理指令...")
        log_info("🧠 调用LLM处理指令...")
        llm_start_time = time.time()
        command_result = controller.processor.process_command(text)
        intent = command_result.get("intent", "unknown")
        action = command_result.get("action", "unknown")
        confidence = command_result.get("confidence", 0)
        description = command_result.get("description", "未知")
        llm_end_time = time.time()
        llm_duration = llm_end_time - llm_start_time
        print(f"⏱️ LLM处理耗时: {llm_duration:.2f}秒，总文本生成耗时: {llm_end_time - text_gen_start_time:.2f}秒")
        log_success(f"✅ LLM推理完成: intent={intent}, action={action}, confidence={confidence:.2f}")

        tts_prepare_start_time = time.time()

        def tts_ready_callback() -> None:
            print(f"⏱️ LLM到TTS音频准备好耗时: {time.time() - tts_prepare_start_time:.2f}秒")

        tts_start_time = time.time()
        audio_file_path = None

        if intent == "command":
            print(f"🎯 识别动作: {description} (置信度: {confidence:.2f})")
            print("开始异步TTS生成和播放（同时预热VAD）...")
        elif intent == "chat" and confidence == 1:
            print(f"家卡：{description}")
            print("🎵 开始异步TTS生成和播放（同时预热VAD）...")
            audio_file_path = controller._play_cached_audio(description, tts_ready_callback=tts_ready_callback)
        else:
            print("❓ 录制到环境噪声，无法识别")

        tts_play_start_time = time.time()
        tts_prepare_duration = tts_play_start_time - tts_start_time

        if intent == "command" and (action == "unknown" or confidence != 1):
            print("❓ 抱歉，我不理解这个指令，请重新说一遍")
            log_warning(f"⚠️ 指令识别失败: action={action}, confidence={confidence}")
            error_audio_path = controller._play_cached_audio("抱歉，我不理解这个指令，请重新说一遍")
            error_audio_duration = (
                controller.audio_player.get_audio_duration(error_audio_path)
                if error_audio_path and os.path.exists(error_audio_path)
                else 0.0
            )
            error_true_response_time = (tts_play_start_time - total_start_time) - error_audio_duration
            print(f"📊 错误响应统计: 响应准备:{error_true_response_time:.2f}s | 音频时长:{error_audio_duration:.2f}s")
            log_error("❌ 指令处理失败: 返回错误提示音")
            return False

        if intent == "command":
            success = self._execute_command_action(text, action, tts_ready_callback)
            if success:
                print("✅ 动作执行成功")
                log_success(f"✅ 动作执行成功: {action}")
                if controller.robot_state == "awake":
                    print("👂 等待下一个指令...")
            else:
                print("❌ 动作执行失败")
                log_error(f"❌ 动作执行失败: {action}")
        else:
            print("💬 聊天对话，跳过机器人动作执行")
            log_info("💬 处理聊天对话（无需动作执行）")
            success = True

        audio_duration = (
            controller.audio_player.get_audio_duration(audio_file_path)
            if audio_file_path and os.path.exists(audio_file_path)
            else 0.0
        )
        true_response_time = (tts_play_start_time - total_start_time) - audio_duration
        print(
            f"📊 性能统计: LLM:{llm_duration:.2f}s | TTS准备:{tts_prepare_duration:.2f}s | "
            f"音频时长:{audio_duration:.2f}s | 响应准备:{true_response_time:.2f}s"
        )
        print(f"🚀 从用户输入到TTS开始播放，总耗时: {tts_play_start_time - total_start_time:.2f}秒")
        print(f"🎯 真正的响应准备时间（减去播放时长）: {true_response_time:.2f}秒")
        return success

    def _execute_command_action(self, text: str, action: str, tts_ready_callback) -> bool:
        controller = self.controller
        if action in self.SIMPLE_ACTIONS:
            log_info(f"🎬 执行简单动作: {action}")
            self.play_and_execute_action("好的", action)
            return True

        log_info(f"🧠 复杂任务，交给智能体规划: {text}")
        controller._play_cached_audio("好的，我正在思考如何完成这个任务", tts_ready_callback=tts_ready_callback)
        try:
            if controller.task_processor_mode == "function_call":
                log_info("🔧 使用 Function Call 模式执行任务")
                fc_result = controller.taskprocessor.process_long_horizon_task(text, controller.navigator)
                if fc_result.get("ok"):
                    log_success("✅ Function Call 任务执行成功")
                    controller._play_cached_audio("任务已完成")
                    return True
                log_error(f"❌ Function Call 任务执行失败: {fc_result.get('error')}")
                controller._play_cached_audio("抱歉，任务执行过程中遇到了问题")
                return False

            plan = controller.planner.make_long_horizon_plan(goal=text, world_model=controller.world_model)
            log_success(f"✅ 计划生成成功: {plan.plan_id}")
            runtime = SkillRuntime(navigator=controller.navigator, world_model=controller.world_model)
            result = controller.task_executive.run_plan(plan, runtime)
            if result.success:
                log_success("✅ 任务执行成功")
                controller._play_cached_audio("任务已完成")
                return True
            log_error(f"❌ 任务执行失败: {result.failure_reason}")
            controller._play_cached_audio("抱歉，任务执行过程中遇到了问题")
            return False
        except Exception as exc:
            log_error(f"❌ 规划或执行异常: {exc}")
            controller._play_cached_audio("抱歉，我无法完成这个任务")
            return False
