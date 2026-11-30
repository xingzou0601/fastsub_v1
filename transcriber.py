"""负责调用 faster-whisper 识别文字。"""

import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import logging
import re
from typing import Optional

from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

# 模型大小：tiny / base / small / medium / large，越大越准、越慢
# 纯 CPU 验证版：用 small，体积小、不吃内存，任何老电脑都能跑
MODEL_SIZE = "small"

# 单条字幕过长时切分的阈值
MAX_CHARS = 40   # 超过 40 个字符
MAX_WORDS = 10   # 或超过 10 个单词

# 各语言用于 initial_prompt 的提示句，帮助模型锁定语种、提高准确率
PROMPTS = {
    "zh": "以下是普通话的句子。",
    "en": "This is an English sentence.",
    "de": "Das ist ein deutscher Satz.",
    "fr": "Ceci est une phrase en français.",
    "ru": "Это предложение на русском языке.",
    "ja": "これは日本語の文章です。",
    "ko": "이것은 한국어 문장입니다.",
    "es": "Esta es una frase en español.",
    "pt": "Esta é uma frase em português.",
    "it": "Questa è una frase in italiano.",
    "nl": "Dit is een zin in het Nederlands.",
    "pl": "To jest zdanie po polsku.",
    "tr": "Bu bir Türkçe cümledir.",
    "ar": "هذه جملة باللغة العربية.",
    "hi": "यह एक हिंदी वाक्य है।",
    "vi": "Đây là một câu tiếng Việt.",
    "th": "นี่คือประโยคภาษาไทย",
    "id": "Ini adalah kalimat bahasa Indonesia.",
}


def format_timestamp(seconds: float) -> str:
    """把秒数转换为 SRT 时间戳格式 HH:MM:SS,mmm。"""
    total_ms = int(round(seconds * 1000))
    hours, total_ms = divmod(total_ms, 3600000)
    minutes, total_ms = divmod(total_ms, 60000)
    secs, ms = divmod(total_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _is_too_long(text: str) -> bool:
    """判断单条字幕是否过长（字符数或单词数超阈值）。"""
    return len(text) > MAX_CHARS or len(text.split()) > MAX_WORDS


def _split_points(text: str):
    """返回所有可切分位置（逗号/句号/空格等之后），位置需严格在文本内部。"""
    return [
        m.end()
        for m in re.finditer(r"[，,、。．.!?！？；;：:\s]", text)
        if 0 < m.end() < len(text)
    ]


def split_long_text(text: str):
    """把过长的字幕文本按标点/空格切分成若干短句（尽量均等）。

    优先在逗号、句号、空格处切，且每次挑最接近文本中点的位置，
    让切出来的几段长度尽量平均。
    """
    text = text.strip()
    if not text or not _is_too_long(text):
        return [text] if text else []

    points = _split_points(text)
    if not points:
        # 没有任何标点/空格可切，只能按字符硬切
        return [text[i:i + MAX_CHARS] for i in range(0, len(text), MAX_CHARS)]

    # 找最接近中点的切分位置，尽量劈成两半
    mid = len(text) / 2
    best = min(points, key=lambda p: abs(p - mid))

    left = text[:best].strip()
    right = text[best:].strip()

    result = []
    if left:
        result.extend(split_long_text(left))
    if right:
        result.extend(split_long_text(right))
    return result


def split_segment(segment_text: str, start: float, end: float):
    """把一段字幕按长度切分，并按文字比例重新分配时间戳。

    返回 [(start, end, text), ...]，切出来的短句按字符数占比均分原时长。
    """
    parts = split_long_text(segment_text)
    if len(parts) <= 1:
        return [(start, end, segment_text)]

    total_duration = end - start
    total_len = sum(len(p) for p in parts) or 1

    result = []
    cursor = start
    for i, part in enumerate(parts):
        if i == len(parts) - 1:
            # 最后一段精确对齐原结束时间，避免浮点误差
            result.append((cursor, end, part))
        else:
            seg_end = cursor + total_duration * (len(part) / total_len)
            result.append((cursor, seg_end, part))
            cursor = seg_end
    return result


def transcribe_audio(audio_path: str, srt_path: str, language: Optional[str] = None) -> str:
    """识别音频，并把结果写成标准 SRT 字幕文件。

    Args:
        audio_path: 输入的音频路径（16kHz 单声道 WAV）。
        srt_path: 输出的 SRT 字幕路径。
        language: 目标语言代码（如 'de'）；None 表示自动检测。

    Returns:
        srt_path。
    """
    logger.info("正在加载语音识别模型...")

    # 纯 CPU 验证版：暂时强制写死 CPU + int8，任何老电脑都能跑
    device = "cpu"
    compute_type = "int8"
    logger.info(f"当前使用的设备: {device}")
    logger.info(f"compute_type: {compute_type}")

    model = WhisperModel(MODEL_SIZE, device=device, compute_type=compute_type)

    initial_prompt = PROMPTS.get(language) if language else None
    if language:
        logger.info("识别语言：%s（initial_prompt=%s）", language, initial_prompt)
    else:
        logger.info("识别语言：自动检测")

    # Whisper 多语言模型内置全部语言，language 只是提示，无需额外下载语言包
    logger.info("开始识别音频...")
    segments, _ = model.transcribe(
        audio_path,
        language=language,
        initial_prompt=initial_prompt,
    )

    with open(srt_path, "w", encoding="utf-8") as f:
        index = 1
        for segment in segments:
            text = segment.text.strip()
            # 过长则切分，并按文字比例分配时间戳，写成多条独立字幕
            for sub_start, sub_end, sub_text in split_segment(text, segment.start, segment.end):
                f.write(
                    f"{index}\n"
                    f"{format_timestamp(sub_start)} --> {format_timestamp(sub_end)}\n"
                    f"{sub_text}\n\n"
                )
                index += 1

    logger.info("语音识别完成！")
    return srt_path
