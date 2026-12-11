import os
import time
import multiprocessing as mp
import threading
import signal
from typing import Optional, Dict, Any
import random
from dotenv import load_dotenv
import os


load_dotenv()

import rclpy

os.environ["TORCH_HUB_OFFLINE"] = (
    "1"  # 强制torch hub离线模式,silero-vad模型就不需要联网加载权重
)
import torch
import sys

# 将当前目录和voice目录注册为系统路径
current_dir = os.path.abspath(os.path.dirname(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

voice_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "voice"))
if voice_dir not in sys.path:
    sys.path.insert(0, voice_dir)

print("VRC (流式,VAD,win) running...")

# ================================
# 依赖安装检查
# ================================

# 依赖检查已集成到DependencyManager类中

# 先导入 utils.task_logger 以避免与 voice.utils 冲突
from tools.logging.task_logger import log_info, log_success, log_warning, log_error

from robot.utils.config import Config
from robot.utils.deps import DependencyManager
from robot.audio.TTS import TextToSpeechEngine
from robot.audio.ASR import SenseVoiceRecognizer
from robot.agents.VLM import RobotCommandProcessor, TaskProcessor as BehaviorTreeTaskProcessor
from robot.agents.function_call import FunctionCallTaskProcessor
from robot.audio.PinyinMatcher import PinyinMatcher
from robot.audio.audio_utils import SimplifiedVoiceRecorder, SimplifiedAudioPlayer
from robot.app.command_dispatcher import CommandDispatcher
from robot.app.startup import run_controller_entrypoint
from robot.utils.runtime_artifacts import RuntimeArtifactManager
from action_sequence.navigate import Navigate
from action_sequence.gripper_controller import GripperController
from action_sequence.taskexecutor import TaskExecutor

# New Architecture Imports
from robot.agents.planner import BehaviorPlanner
from robot.agents.task_executive import TaskExecutive
from robot.control.executor import SkillExecutor, SkillRuntime
from robot.control.world_model import WorldModel
from robot.control.recovery_manager import RecoveryManager

TASK_PROCESSOR_MODE = os.getenv("TASK_PROCESSOR_MODE", "behavior_tree").lower()
TaskProcessor = FunctionCallTaskProcessor if TASK_PROCESSOR_MODE == "function_call" else BehaviorTreeTaskProcessor

# 设置环境
Config.setup_environment()

deps = DependencyManager()
if not deps._get_check_result():
    print("⚠️ 依赖检测失败，请检查依赖项")



# ================================
# 主控制器
# ================================

class VoiceRobotController:
    """语音机器人控制器主类"""

    def __init__(
        self,
        robot_ip_left: str = Config.ROBOT_IP_LEFT,
        robot_ip_right: str = Config.ROBOT_IP_RIGHT,
        zhipuai_api_key: Optional[str] = os.getenv("ZHIPUAI_API_KEY"),
        device: str = "cpu",
        use_voice_input: Optional[bool] = None,
    ):
        """初始化语音机器人控制器"""

        self.artifacts = RuntimeArtifactManager(os.getcwd())
        # 启动时清理旧临时文件
        self._cleanup_old_temp_files()

        # 性能优化：添加缓存机制
        self.tts_cache = {}
        self.device_cache = {}
        self.response_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

        # 计时功能：测量从回答完成到可以接收下一个问题的时间
        self.timing_stats = {
            "total_cycles": 0,
            "total_time": 0.0,
            "min_time": float("inf"),
            "max_time": 0.0,
            "recent_times": [],  # 最近10次的计时数据
        }
        self.audio_play_end_time = None
        self.ready_for_next_input_time = None
        self.use_voice_input = use_voice_input

        # 初始化组件
        self._init_components(use_voice_input, device, zhipuai_api_key)

        # 机器人状态管理
        self.robot_state = "awake"  # sleeping: 休眠状态, awake: 唤醒状态

        # 性能优化：预缓存常用音频
        if Config.PRELOAD_COMMON_AUDIO:
            self._preload_common_audio()

        # 初始化机器人控制器
        self.navigator = Navigate()
        self.gripper = GripperController('/dev/ttyUSB0')
        # 确保在创建任何 rclpy Node 之前初始化 rclpy；若已初始化则忽略异常
        try:
            rclpy.init()
        except Exception:
            # 已经初始化或其它初始化错误由上层处理
            pass
        # self.task_executor = TaskExecutor(
        #     navigator=self.navigator,
        #     gripper_controller=self.gripper,
        #     node=None  
        # )
        self.taskprocessor = TaskProcessor(navigator=self.navigator)
        self.task_processor_mode = TASK_PROCESSOR_MODE

        # Initialize New Architecture Components
        self.world_model = WorldModel()
        self.recovery_manager = RecoveryManager(world_model=self.world_model)
        self.skill_executor = SkillExecutor(
            navigator=self.navigator,
            gripper_controller=self.gripper
        )
        self.planner = BehaviorPlanner()
        self.task_executive = TaskExecutive(
            executor=self.skill_executor,
            world_model=self.world_model,
            recovery_manager=self.recovery_manager
        )

        # 自我介绍关键词
        self.intro_keywords = Config.INTRO_KEYWORDS
        self.command_dispatcher = CommandDispatcher(self)

        # 初始化饮料货架定位器
        # self.obj_locater = ObjectLocalization()

        # 注册信号处理器
        signal.signal(signal.SIGINT, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """处理Ctrl+C信号，清理运行时音频文件"""
        print("\n🛑 收到退出信号，正在清理音频文件...")
        self._cleanup_session_audio()
        print("✅ 音频文件清理完成")
        try:
            rclpy.shutdown()
        except Exception:
            pass
        exit(0)

    def _cleanup_session_audio(self):
        """清理本次运行生成的音频文件，保留预制音频"""
        if not (self.artifacts.session_audio_files or self.artifacts.temp_audio_files):
            print("📁 没有需要清理的运行时音频文件")
            return

        cleaned_count, failed_count = self.artifacts.cleanup_session_audio()
        print(
            f"📊 清理完成: 成功删除 {cleaned_count} 个文件，失败 {failed_count} 个文件"
        )

    def _cleanup_old_temp_files(self):
        """清理旧的临时音频文件"""
        cleaned_count, temp_cleaned_count = self.artifacts.cleanup_old_temp_audio()
        if cleaned_count > 0:
            print(f"📊 启动时清理了 {cleaned_count} 个旧临时文件")
        else:
            print("📁 没有发现需要清理的旧临时文件")
        if temp_cleaned_count > 0:
            print(f"📊 启动时清理了 {temp_cleaned_count} 个系统临时文件")

    def _get_persistent_audio_path(self, text: str, category: str = "common") -> str:
        """获取持久化音频文件路径"""
        return self.artifacts.get_persistent_audio_path(text, category)

    def _check_persistent_audio(
        self, text: str, category: str = "common"
    ) -> Optional[str]:
        """检查是否存在持久化的音频文件"""
        audio_path = self._get_persistent_audio_path(text, category)
        if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
            self.artifacts.register_persistent_audio(audio_path)
            return audio_path
        return None

    def _save_persistent_audio(
        self, text: str, audio_path: str, category: str = "common"
    ):
        """保存音频文件为持久化文件"""
        persistent_path = self._get_persistent_audio_path(text, category)
        try:
            import shutil

            shutil.copy2(audio_path, persistent_path)
            self.artifacts.register_persistent_audio(persistent_path)
            print(f"💾 已保存持久化音频: {os.path.basename(persistent_path)}")
        except Exception as e:
            print(f"❌ 保存持久化音频失败: {e}")

    def _init_components(
        self,
        use_voice_input: Optional[bool],
        device: str,
        zhipuai_api_key: Optional[str],
    ):
        """初始化各个组件"""
        # 初始化录音器 - 使用简化的跨平台版本
        if use_voice_input is None:
            self.recorder = SimplifiedVoiceRecorder()
            print(
                f"🔧 输入模式: {'语音输入' if self.recorder else '文本输入'} (自动检测)"
            )
        elif use_voice_input:
            self.recorder = SimplifiedVoiceRecorder()
            print("🎤 输入模式: 语音输入 (用户选择)")
        else:
            self.recorder = None
            print("⌨️ 输入模式: 文本输入 (用户选择)")

        # 将控制器引用传递给录音器（用于计时功能）
        if self.recorder:
            setattr(self.recorder, "controller", self)

        # 初始化其他组件
        self.recognizer = SenseVoiceRecognizer(device=device)
        print("✅ SenseVoice语音识别已启用")

        self.processor = RobotCommandProcessor()
        self.tts_engine = TextToSpeechEngine()
        self.audio_player = SimplifiedAudioPlayer()

        # 初始化唤醒词检测器
        self.wake_matcher = None # PinyinMatcher()
        print("✅ 唤醒词功能已禁用 (文本交互模式)")

    def _preload_common_audio(self):
        """预加载常用音频，优先使用持久化文件"""
        print("🔄 预加载常用音频...")

        for phrase in Config.COMMON_PHRASES:
            try:
                # 首先检查是否有持久化的音频文件
                persistent_path = self._check_persistent_audio(phrase, "common")
                if persistent_path:
                    self.tts_cache[phrase] = persistent_path
                    print(f"📁 使用持久化音频: {phrase[:20]}...")
                else:
                    # 如果没有持久化文件，生成新的音频文件
                    audio_path = self.tts_engine.text_to_speech(phrase)
                    if audio_path:
                        self.tts_cache[phrase] = audio_path
                        self.artifacts.register_session_audio(audio_path)
                        # 保存为持久化文件
                        self._save_persistent_audio(phrase, audio_path, "common")
            except Exception as e:
                print(f"⚠️ 预加载音频失败: {phrase[:10]}... - {e}")

        print(f"✅ 预加载完成，缓存了 {len(self.tts_cache)} 个音频")

    def _get_cached_tts(self, text: str) -> str:
        """获取缓存的TTS音频文件路径"""
        if text in self.tts_cache:
            self.cache_hits += 1
            return self.tts_cache[text]

        self.cache_misses += 1
        audio_path = self.tts_engine.text_to_speech(text)
        if audio_path:
            self.tts_cache[text] = audio_path
            # 将运行时生成的音频文件添加到清理列表
            self.artifacts.register_session_audio(audio_path)
        return audio_path

    def _play_cached_audio(self, text: str, tts_ready_callback=None):
        """用户输入结束3秒后播放拖延语，主回答音频生成后等待拖延语播放完成再衔接"""
        audio_path = None
        tts_done = threading.Event()

        def tts_task():
            nonlocal audio_path
            audio_path = self._get_cached_tts(text)
            tts_done.set()

        t = threading.Thread(target=tts_task)
        t.start()

        # # 3秒后播放拖延语（无论TTS是否完成）
        # delay_timer = threading.Timer(3.0, lambda: self._play_delay_phrase_and_set_flag(delay_played))
        # delay_timer.start()

        # 等待TTS完成
        tts_done.wait()

        # # 取消延迟定时器（如果TTS在3秒内完成）
        # delay_timer.cancel()

        # # 如果拖延语已播放，等待其播放完成
        # if delay_played.is_set():
        #     print("⏳ 等待拖延语播放完成...")
        #     # 等待拖延语播放完成（大约2-3秒）
        #     time.sleep(2.5)

        if tts_ready_callback:
            tts_ready_callback()

        if audio_path:
            print("🎵 播放正式回答...")
            self.audio_player.play_audio_file(audio_path)
            # 回答完成，开始计时
            self._start_response_cycle_timing()
        else:
            print(f"🗣️ 音频生成失败: {text[:20]}...")

        return audio_path

    def _play_audio_async_with_vad_warmup(self, text: str, tts_ready_callback=None):
        """异步播放音频，同时预热VAD系统"""

        # 创建音频播放线程
        def audio_play_thread():
            try:
                self._play_streaming_tts(text, tts_ready_callback=tts_ready_callback)
            except Exception as e:
                print(f"⚠️ 异步音频播放失败: {e}")

        # 创建VAD预热线程
        def vad_warmup_thread():
            try:
                # 在音频播放的同时预热VAD系统
                if self.recorder:
                    adv_vad = getattr(self.recorder, "advanced_vad", None)
                    if adv_vad is not None:
                        print("🔥 后台预热VAD系统...")
                        # 重置VAD状态，准备下一轮录音
                        if hasattr(adv_vad, "reset"):
                            adv_vad.reset()
                        # 预检查音频设备健康状态
                        if hasattr(self.recorder, "_check_audio_device_health"):
                            self.recorder._check_audio_device_health()
                        # 设置预热标志，下次录音时可以快速启动
                        setattr(self.recorder, "_vad_prewarmed", True)
                        print("✅ VAD系统预热完成")
                        # 系统准备就绪，结束计时
                        self._end_response_cycle_timing()
            except Exception as e:
                print(f"⚠️ VAD预热失败: {e}")

        # 启动音频播放线程
        audio_thread = threading.Thread(target=audio_play_thread, daemon=True)
        audio_thread.start()

        # 启动VAD预热线程
        vad_thread = threading.Thread(target=vad_warmup_thread, daemon=True)
        vad_thread.start()

        # 等待音频播放完成（但不阻塞主线程）
        audio_thread.join()

    def _play_streaming_tts(self, text: str, tts_ready_callback=None):
        """智能流式TTS：按句子分割，并行生成，连续播放"""
        if not text.strip():
            return
        sentences = self._split_by_sentences(text)
        if len(sentences) == 1:
            self._play_cached_audio(text, tts_ready_callback=tts_ready_callback)
            return
        print(f"🎵 开始智能流式TTS播放 ({len(sentences)}个句子)")
        audio_paths = self._generate_audio_parallel(sentences)
        if tts_ready_callback:
            tts_ready_callback()
        self._play_audio_sequence(audio_paths)

    def _split_by_sentences(self, text: str) -> list:
        """按句子分割文本，保持语义完整性"""
        if not text:
            return []

        # 句子结束标点符号
        sentence_endings = ["。", "！", "？", "；"]

        sentences = []
        current_sentence = ""

        for char in text:
            current_sentence += char

            # 遇到句子结束标点时分割
            if char in sentence_endings:
                if current_sentence.strip():
                    sentences.append(current_sentence.strip())
                current_sentence = ""

        # 添加最后一个句子（如果没有结束标点）
        if current_sentence.strip():
            sentences.append(current_sentence.strip())

        return sentences

    def _generate_audio_parallel(self, sentences: list) -> list:
        """并行生成所有音频文件"""
        import concurrent.futures

        audio_paths = []
        lock = threading.Lock()

        def generate_single_audio(sentence: str, index: int):
            """生成单个音频文件"""
            try:
                print(f"🔄 生成音频 {index+1}/{len(sentences)}: {sentence[:20]}...")

                # 为每个线程生成唯一的文件名，避免冲突
                timestamp = int(time.time() * 1000) + index
                filename = f"tts_{timestamp}.wav"
                path = os.path.join(self.tts_engine.recordings_dir, filename)

                # 直接调用TTS引擎生成音频，避免缓存冲突
                audio_path = self.tts_engine.text_to_speech(sentence.strip())

                # 验证音频文件是否真正生成成功
                if (
                    audio_path
                    and os.path.exists(audio_path)
                    and os.path.getsize(audio_path) > 0
                ):
                    # 将生成的音频文件添加到清理列表
                    self.artifacts.register_session_audio(audio_path)
                    with lock:
                        audio_paths.append((index, audio_path))
                    print(f"✅ 音频 {index+1} 生成完成: {os.path.basename(audio_path)}")
                    return audio_path
                else:
                    print(f"❌ 音频 {index+1} 生成失败: 文件不存在或为空")
                    with lock:
                        audio_paths.append((index, None))
                    return None
            except Exception as e:
                print(f"❌ 音频 {index+1} 生成失败: {e}")
                with lock:
                    audio_paths.append((index, None))
                return None

        # 使用线程池并行生成（优化线程数提高速度）
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(sentences), 6)
        ) as executor:
            futures = []
            for i, sentence in enumerate(sentences):
                if sentence.strip():
                    future = executor.submit(generate_single_audio, sentence, i)
                    futures.append(future)

            # 等待所有音频生成完成
            concurrent.futures.wait(futures)

        # 按原始顺序排序音频路径
        audio_paths.sort(key=lambda x: x[0])
        result_paths = [path for _, path in audio_paths]

        # 统计成功生成的音频数量
        successful_count = sum(1 for path in result_paths if path is not None)
        print(f"📊 音频生成统计: {successful_count}/{len(sentences)} 个音频生成成功")

        return result_paths

    def _play_audio_sequence(self, audio_paths: list):
        """连续播放音频序列 - 确保顺序播放，避免并发冲突"""
        if not audio_paths:
            return

        # 过滤掉无效的音频路径
        valid_audio_paths = [
            path
            for path in audio_paths
            if path and os.path.exists(path) and os.path.getsize(path) > 0
        ]

        if not valid_audio_paths:
            print("❌ 没有有效的音频文件可以播放")
            return

        print(f"🎤 开始连续播放 {len(valid_audio_paths)} 个有效音频文件")

        for i, audio_path in enumerate(valid_audio_paths):
            try:
                print(
                    f"🔊 播放音频 {i+1}/{len(valid_audio_paths)}: {os.path.basename(audio_path)}"
                )

                # 确保每个音频都完全播放完毕再播放下一个
                success = self.audio_player.play_audio_file(audio_path)

                if success:
                    print(f"✅ 音频 {i+1} 播放完成")
                else:
                    print(f"❌ 音频 {i+1} 播放失败")

                # 在音频之间添加小间隔，确保资源完全释放
                if i < len(valid_audio_paths) - 1:

                    time.sleep(0.2)  # 200ms间隔

            except Exception as e:
                print(f"❌ 播放音频 {i+1} 时发生错误: {e}")
                continue

        # 所有音频播放完成，开始计时
        self._start_response_cycle_timing()

    def _split_text_by_commas(self, text: str) -> list:
        """按逗号分割文本，保持语义完整性（保留用于兼容性）"""
        if not text:
            return []

        # 中文标点符号
        chinese_punctuation = ["，", "。", "！", "？", "；", "："]

        segments = []
        current_segment = ""

        for char in text:
            current_segment += char

            # 遇到逗号或其他标点符号时分割
            if char in chinese_punctuation:
                if current_segment.strip():
                    segments.append(current_segment.strip())
                current_segment = ""

        # 添加最后一个片段
        if current_segment.strip():
            segments.append(current_segment.strip())

        return segments

    def process_voice_command(self) -> bool:
        """处理单次语音指令（状态机模式）"""
        return self.command_dispatcher.process_voice_command()

    def _get_voice_input(self) -> str:
        """获取语音输入或文本输入并用ASR转换成文本"""
        return self.command_dispatcher.get_voice_input()

    def _handle_sleeping_state(self, text: str) -> bool:
        """处理休眠状态的输入"""
        return self.command_dispatcher.handle_sleeping_state(text)

    # 同时播放音频和执行动作
    def _play_and_execute_action(self, audio_text: str, action: str) -> bool:
        """同时播放音频和执行动作"""
        return self.command_dispatcher.play_and_execute_action(audio_text, action)

    def _handle_awake_state(self, text: str) -> bool:
        """处理正常聊天或动作指令或退下指令"""
        return self.command_dispatcher.handle_awake_state(text)

    # 主要在这里调用后面视觉和实机执行的接口
    def _process_action_command(self, text: str) -> bool:
        """处理动作指令"""
        return self.command_dispatcher.process_action_command(text)

        # 性能监控 - 在函数最开头定义，确保所有代码路径都能访问
        total_start_time = time.time()
        print(f"⏱️ 开始处理指令: {text[:30]}...")
        log_info(f"🔄 开始处理指令: {text}")

        # 检查是否为自我介绍请求
        if any(kw in text for kw in self.intro_keywords):
            intro_text = "我是人工智能助手，专为提供信息、解答疑问和协助解决问题而设计。我可以处理各种查询，并尽力提供准确、有用的回答。"
            log_info(f"📝 自我介绍请求检测到")
            print(f"🤖 {intro_text}")

            # 记录TTS开始播放的时间
            tts_play_start_time = time.time()
            audio_file_path = self._play_cached_audio(intro_text)

            # 性能监控 - 自我介绍分支的响应准备时间
            response_prepare_duration = tts_play_start_time - total_start_time

            # 计算音频播放时长
            audio_duration = 0.0
            if audio_file_path and os.path.exists(audio_file_path):
                audio_duration = self.audio_player.get_audio_duration(audio_file_path)

            # 计算真正的响应准备时间（减去音频播放时长）
            true_response_time = response_prepare_duration - audio_duration

            print(f"🚀 自我介绍响应准备完成，耗时: {response_prepare_duration:.2f}秒")
            print(f"🎯 真正的响应准备时间（减去播放时长）: {true_response_time:.2f}秒")
            return True

        # 时间统计
        text_gen_start_time = time.time()

        # 使用大模型识别动作
        print("🧠 正在调用LLM处理指令...")
        log_info(f"🧠 调用LLM处理指令...")
        llm_start_time = time.time()
        command_result = self.processor.process_command(text)
        intent = command_result.get("intent", "unknown")  # 意图
        action = command_result.get("action", "unknown")  # 具体动作
        confidence = command_result.get("confidence", 0)
        description = command_result.get("description", "未知")
        llm_end_time = time.time()

        # 性能监控 - LLM处理时间
        llm_duration = llm_end_time - llm_start_time
        text_gen_duration = llm_end_time - text_gen_start_time
        print(
            f"⏱️ LLM处理耗时: {llm_duration:.2f}秒，总文本生成耗时: {text_gen_duration:.2f}秒"
        )
        log_success(f"✅ LLM推理完成: intent={intent}, action={action}, confidence={confidence:.2f}")


        # 更准确的TTS准备耗时统计
        tts_prepare_start_time = time.time()

        def tts_ready_callback():
            tts_ready_time = time.time()
            print(
                f"⏱️ LLM到TTS音频准备好耗时: {tts_ready_time - tts_prepare_start_time:.2f}秒"
            )

        # 性能监控 - TTS开始
        tts_start_time = time.time()

        # 记录音频文件路径用于计算播放时长
        audio_file_path = None

        if intent == "command":
            print(f"🎯 识别动作: {description} (置信度: {confidence:.2f})")
            print("�� 开始异步TTS生成和播放（同时预热VAD）...")

        elif intent == "chat" and confidence == 1:
            print(f"家卡：{description}")
            print("🎵 开始异步TTS生成和播放（同时预热VAD）...")
            audio_file_path = self._play_cached_audio(
                description, tts_ready_callback=tts_ready_callback
            )
        else:
            print("❓ 录制到环境噪声，无法识别")

        # 性能监控 - TTS开始播放（不包括播放时间）
        tts_play_start_time = time.time()
        tts_prepare_duration = tts_play_start_time - tts_start_time

        if intent == "command" and (action == "unknown" or confidence != 1):
            print("❓ 抱歉，我不理解这个指令，请重新说一遍")
            log_warning(f"⚠️ 指令识别失败: action={action}, confidence={confidence}")
            error_audio_path = self._play_cached_audio(
                "抱歉，我不理解这个指令，请重新说一遍"
            )

            # 性能监控 - 错误情况的响应准备时间
            error_response_duration = tts_play_start_time - total_start_time

            # 计算音频播放时长
            error_audio_duration = 0.0
            if error_audio_path and os.path.exists(error_audio_path):
                error_audio_duration = self.audio_player.get_audio_duration(
                    error_audio_path
                )

            # 计算真正的响应准备时间（减去音频播放时长）
            error_true_response_time = error_response_duration - error_audio_duration

            print(
                f"📊 错误响应统计: 响应准备:{error_true_response_time:.2f}s | 音频时长:{error_audio_duration:.2f}s"
            )
            log_error(f"❌ 指令处理失败: 返回错误提示音")
            return False

        # 执行动作
        if intent == "command":
            # 定义简单动作集合（直接执行，不走Planner）
            SIMPLE_ACTIONS = {"greet", "shake_head", "nod", "bow"}
            
            if action in SIMPLE_ACTIONS:
                log_info(f"🎬 执行简单动作: {action}")
                # 对于简单动作，使用原有的模拟执行逻辑
                self._play_and_execute_action("好的", action)
                success = True
            else:
                # 复杂动作（如拿饮料、拿物品等）或未知动作 -> 交给 Planner 或 FunctionCallProcessor
                log_info(f"🧠 复杂任务，交给智能体规划: {text}")
                
                # 播放提示音
                audio_file_path = self._play_cached_audio(
                    "好的，我正在思考如何完成这个任务", tts_ready_callback=tts_ready_callback
                )
                
                try:
                    if TASK_PROCESSOR_MODE == "function_call":
                        log_info(f"🔧 使用 Function Call 模式执行任务")
                        # FunctionCallTaskProcessor.process_long_horizon_task
                        # 注意：process_long_horizon_task 返回 Dict[str, Any]
                        fc_result = self.taskprocessor.process_long_horizon_task(text, self.navigator)
                        if fc_result.get("ok"):
                            log_success(f"✅ Function Call 任务执行成功")
                            self._play_cached_audio("任务已完成")
                            success = True
                        else:
                            log_error(f"❌ Function Call 任务执行失败: {fc_result.get('error')}")
                            self._play_cached_audio("抱歉，任务执行过程中遇到了问题")
                            success = False
                    else:
                        # 1. 生成计划 (Behavior Tree / Planner Mode)
                        # 使用用户的原始指令 text 作为 goal
                        plan = self.planner.make_long_horizon_plan(
                            goal=text, 
                            world_model=self.world_model
                        )
                        log_success(f"✅ 计划生成成功: {plan.plan_id}")
                        
                        # 2. 执行计划
                        runtime = SkillRuntime(
                            navigator=self.navigator,
                            world_model=self.world_model
                        )
                        result = self.task_executive.run_plan(plan, runtime)
                        
                        if result.success:
                            log_success(f"✅ 任务执行成功")
                            self._play_cached_audio("任务已完成")
                            success = True
                        else:
                            log_error(f"❌ 任务执行失败: {result.failure_reason}")
                            self._play_cached_audio("抱歉，任务执行过程中遇到了问题")
                            success = False
                        
                except Exception as e:
                    log_error(f"❌ 规划或执行异常: {e}")
                    self._play_cached_audio("抱歉，我无法完成这个任务")
                    success = False

            # 动作成功或失败后的处理
            if success:
                print("✅ 动作执行成功")
                log_success(f"✅ 动作执行成功: {action}")

                if self.robot_state == "awake":
                    print("👂 等待下一个指令...")
            else:
                print("❌ 动作执行失败")
                log_error(f"❌ 动作执行失败: {action}")
        else:
            # 聊天对话不需要执行机器人动作
            print("💬 聊天对话，跳过机器人动作执行")
            log_info(f"💬 处理聊天对话（无需动作执行）")
            success = True

        # 性能监控 - 总结（减去音频播放时长）
        response_prepare_duration = tts_play_start_time - total_start_time

        # 计算音频播放时长
        audio_duration = 0.0
        if audio_file_path and os.path.exists(audio_file_path):
            audio_duration = self.audio_player.get_audio_duration(audio_file_path)

        # 计算真正的响应准备时间（减去音频播放时长）
        true_response_time = response_prepare_duration - audio_duration

        print(
            f"📊 性能统计: LLM:{llm_duration:.2f}s | TTS准备:{tts_prepare_duration:.2f}s | 音频时长:{audio_duration:.2f}s | 响应准备:{true_response_time:.2f}s"
        )
        print(f"🚀 从用户输入到TTS开始播放，总耗时: {response_prepare_duration:.2f}秒")
        print(f"🎯 真正的响应准备时间（减去播放时长）: {true_response_time:.2f}秒")

        return success

    def run(self):
        """运行语音机器人控制器"""
        print("🤖 语音机器人控制器已启动")
        print("🚀 性能优化已启用：缓存机制 + 设备复用 + API优化")
        print("⏱️ 计时功能已启用：测量从回答完成到可以接收下一个问题的时间")
        print("=" * 50)

        while True:
            try:
                if not self.process_voice_command():
                    print("⚠️ 指令处理失败，请重试")

            except KeyboardInterrupt:
                print("\n🛑 语音机器人控制器已停止")
                # 显示计时统计
                self._show_timing_stats()
                # 清理运行时音频文件
                self._cleanup_session_audio()
                break
            except Exception as e:
                print(f"❌ 运行时错误: {e}")

    def _play_delay_phrase_and_set_flag(self, delay_played_event):
        """播放拖延语并设置标志"""
        print("⏰ 用户输入结束3秒，播放拖延语...")
        self.play_delay_phrase()
        delay_played_event.set()

    def play_delay_phrase(self):
        """随机播放一条拖延语"""
        if not self.delay_phrase_cache:
            print("⚠️ 拖延语音频缓存为空")
            return
        phrase = random.choice(list(self.delay_phrase_cache.keys()))
        audio_path = self.delay_phrase_cache[phrase]
        print(f"🕒 播放拖延语: {phrase}")
        self.audio_player.play_audio_file(audio_path)

    def _start_response_cycle_timing(self):
        """开始回答周期计时 - 音频播放结束时调用"""
        self.audio_play_end_time = time.time()
        print(f"⏱️ 回答完成，开始计时: {self.audio_play_end_time:.3f}")

    def _end_response_cycle_timing(self):
        """结束回答周期计时 - 系统准备就绪可以接收下一个问题时调用"""
        if self.audio_play_end_time is None:
            print("⚠️ 计时数据不完整，跳过本次统计")
            return

        self.ready_for_next_input_time = time.time()
        cycle_time = self.ready_for_next_input_time - self.audio_play_end_time

        # 更新统计信息
        self.timing_stats["total_cycles"] += 1
        self.timing_stats["total_time"] += cycle_time
        self.timing_stats["min_time"] = min(self.timing_stats["min_time"], cycle_time)
        self.timing_stats["max_time"] = max(self.timing_stats["max_time"], cycle_time)

        # 更新最近时间列表（保持最近10次）
        self.timing_stats["recent_times"].append(cycle_time)
        if len(self.timing_stats["recent_times"]) > 10:
            self.timing_stats["recent_times"].pop(0)

        # 计算平均时间
        avg_time = self.timing_stats["total_time"] / self.timing_stats["total_cycles"]

        print(f"⏱️ 系统准备就绪，本次耗时: {cycle_time:.3f}秒")
        print(
            f"📊 计时统计: 平均{avg_time:.3f}秒, 最小{self.timing_stats['min_time']:.3f}秒, 最大{self.timing_stats['max_time']:.3f}秒"
        )
        print(f"📈 总循环次数: {self.timing_stats['total_cycles']}")

        # 重置计时器
        self.audio_play_end_time = None
        self.ready_for_next_input_time = None

    def _show_timing_stats(self):
        """显示详细的计时统计信息"""
        if self.timing_stats["total_cycles"] == 0:
            print("📊 暂无计时数据")
            return

        avg_time = self.timing_stats["total_time"] / self.timing_stats["total_cycles"]
        recent_avg = (
            sum(self.timing_stats["recent_times"])
            / len(self.timing_stats["recent_times"])
            if self.timing_stats["recent_times"]
            else 0
        )

        print("\n" + "=" * 50)
        print("📊 回答周期计时统计报告")
        print("=" * 50)
        print(f"总循环次数: {self.timing_stats['total_cycles']}")
        print(f"总耗时: {self.timing_stats['total_time']:.3f}秒")
        print(f"平均耗时: {avg_time:.3f}秒")
        print(f"最小耗时: {self.timing_stats['min_time']:.3f}秒")
        print(f"最大耗时: {self.timing_stats['max_time']:.3f}秒")
        print(f"最近{len(self.timing_stats['recent_times'])}次平均: {recent_avg:.3f}秒")

        if self.timing_stats["recent_times"]:
            print(
                f"最近{len(self.timing_stats['recent_times'])}次耗时: {[f'{t:.3f}s' for t in self.timing_stats['recent_times']]}"
            )

        print("=" * 50)


# ================================
# 主程序入口
# ================================


def main():
    """主函数"""
    run_controller_entrypoint(VoiceRobotController)


# ================================
# 初始化和启动
# ================================

if __name__ == "__main__":
    main()
# export FUNCTION_CALL_PROVIDER=dashscope && export FUNCTION_CALL_MODEL=qwen-vl-max && export TASK_PROCESSOR_MODE=function_call && python3 ./main_hand.py
