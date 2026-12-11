import hashlib
import os
import tempfile
import time
from typing import Iterable, Set


class RuntimeArtifactManager:
    """Centralizes runtime audio artifact paths and cleanup."""

    def __init__(self, base_dir: str) -> None:
        self.base_dir = base_dir
        self.recordings_dir = os.path.join(base_dir, "recordings")
        self.session_audio_files: Set[str] = set()
        self.persistent_audio_files: Set[str] = set()
        self.temp_audio_files: Set[str] = set()

    def ensure_recordings_dir(self) -> str:
        os.makedirs(self.recordings_dir, exist_ok=True)
        return self.recordings_dir

    def get_persistent_audio_path(self, text: str, category: str = "common") -> str:
        text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
        filename = f"persistent_{category}_{text_hash}.wav"
        return os.path.join(self.ensure_recordings_dir(), filename)

    def register_session_audio(self, path: str) -> None:
        self.session_audio_files.add(path)

    def register_persistent_audio(self, path: str) -> None:
        self.persistent_audio_files.add(path)

    def register_temp_audio(self, path: str) -> None:
        self.temp_audio_files.add(path)

    def discard_temp_audio(self, path: str) -> None:
        self.temp_audio_files.discard(path)

    def cleanup_session_audio(self) -> tuple[int, int]:
        all_temp_files = self.session_audio_files | self.temp_audio_files
        cleaned_count = 0
        failed_count = 0
        for audio_file in all_temp_files:
            try:
                if os.path.exists(audio_file):
                    os.remove(audio_file)
                    cleaned_count += 1
            except Exception:
                failed_count += 1
        self.session_audio_files.clear()
        self.temp_audio_files.clear()
        return cleaned_count, failed_count

    def cleanup_old_temp_audio(self, max_age_seconds: int = 3600) -> tuple[int, int]:
        cleaned_recordings = self._cleanup_recordings_dir()
        cleaned_system_tmp = self._cleanup_system_tmp(max_age_seconds=max_age_seconds)
        return cleaned_recordings, cleaned_system_tmp

    def _cleanup_recordings_dir(self) -> int:
        if not os.path.exists(self.recordings_dir):
            return 0
        cleaned_count = 0
        for filename in os.listdir(self.recordings_dir):
            file_path = os.path.join(self.recordings_dir, filename)
            if not self._is_temporary_audio_name(filename):
                continue
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    cleaned_count += 1
            except Exception:
                continue
        return cleaned_count

    def _cleanup_system_tmp(self, max_age_seconds: int) -> int:
        temp_dir = tempfile.gettempdir()
        if not os.path.exists(temp_dir):
            return 0
        cleaned_count = 0
        current_time = time.time()
        for filename in os.listdir(temp_dir):
            if not self._is_temporary_audio_name(filename):
                continue
            file_path = os.path.join(temp_dir, filename)
            try:
                if not os.path.isfile(file_path):
                    continue
                if current_time - os.path.getctime(file_path) <= max_age_seconds:
                    continue
                os.remove(file_path)
                cleaned_count += 1
            except Exception:
                continue
        return cleaned_count

    @staticmethod
    def _is_temporary_audio_name(filename: str) -> bool:
        return filename.endswith((".wav", ".mp3")) and (
            filename.startswith("tts_") or filename.startswith("tmp")
        )
