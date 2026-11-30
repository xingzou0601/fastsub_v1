"""负责底层调用 FFmpeg 抽取音频。"""

import os
import sys

import ffmpeg


def get_ffmpeg_cmd():
    """返回 ffmpeg 可执行文件路径（兼容 PyInstaller 打包环境）。

    打包后优先找 exe 同目录或 _MEIPASS 解压目录里的 ffmpeg.exe，
    找不到再回退到 PATH 里的 ffmpeg（开发环境）。
    """
    candidates = []
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
        meipass = getattr(sys, "_MEIPASS", None)
        for base in (exe_dir, meipass):
            if not base:
                continue
            for sub in ("", "bin", "ffmpeg", "ffmpeg/bin"):
                candidates.append(os.path.join(base, sub, "ffmpeg.exe"))
    for p in candidates:
        if os.path.exists(p):
            return p
    return "ffmpeg"


def extract_audio(video_path: str, audio_path: str) -> str:
    """从视频中抽取音频，保存为 16kHz、单声道的 WAV 文件。

    Args:
        video_path: 输入视频路径。
        audio_path: 输出音频路径（.wav）。

    Returns:
        audio_path，方便调用方拿到音频文件路径。
    """
    (
        ffmpeg
        .input(video_path)
        .output(
            audio_path,
            ar=16000,            # 采样率 16kHz
            ac=1,                # 单声道
            acodec="pcm_s16le",  # 16-bit PCM，WAV 的标准编码
            format="wav",
        )
        .run(cmd=get_ffmpeg_cmd(), overwrite_output=True, quiet=True)
    )
    return audio_path
