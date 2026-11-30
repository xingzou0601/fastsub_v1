"""调用大模型（兼容 OpenAI 格式）校对/改写 SRT 字幕。"""

import logging

from openai import OpenAI

logger = logging.getLogger(__name__)


def correct_srt_with_llm(srt_text, api_key, base_url, model, prompt):
    """用大模型处理 SRT 文本，返回处理后的完整 SRT 文本。

    Args:
        srt_text: 原始 SRT 文本。
        api_key: API 密钥。
        base_url: 服务商 Base URL（如 https://api.deepseek.com）。
        model: 模型名称（如 deepseek-chat）。
        prompt: 发给大模型的提示词（用户可自定义）。

    Returns:
        大模型返回的 SRT 文本。
    """
    client = OpenAI(api_key=api_key, base_url=base_url)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": srt_text},
        ],
    )

    corrected = response.choices[0].message.content or ""
    return corrected.strip()


def translate_texts(texts, api_key, base_url, model, main_lang, sub_lang):
    """把多条文本翻译成主/副两种语言。

    Args:
        texts: 待翻译的文本列表。
        api_key / base_url / model: 大模型配置。
        main_lang: 主语言；"原文" 表示主语言保持原文不翻译。
        sub_lang: 副语言。

    Returns:
        [(main, sub), ...] 列表，长度与 texts 一致；
        main_lang 为 "原文" 时 main 为 None。
    """
    if not texts:
        return []

    joined = "\n".join(texts)

    if main_lang == "原文":
        prompt = (
            f"请把下面每一行文本翻译成{sub_lang}。"
            f"严格按输入顺序逐行输出翻译结果，每行对应一条，"
            f"不要加序号、不要加任何解释，输出行数必须与输入行数完全一致。"
        )
    else:
        prompt = (
            f"请把下面每一行文本翻译成{main_lang}和{sub_lang}。"
            f"严格按输入顺序逐行输出，每行格式为：主语言翻译|||副语言翻译。"
            f"不要加序号、不要加任何解释，输出行数必须与输入行数完全一致。"
        )

    result = correct_srt_with_llm(joined, api_key, base_url, model, prompt)
    lines = [line.strip() for line in result.strip().splitlines() if line.strip()]

    if main_lang == "原文":
        pairs = [(None, line) for line in lines]
    else:
        pairs = []
        for line in lines:
            if "|||" in line:
                main, sub = line.split("|||", 1)
                pairs.append((main.strip(), sub.strip()))
            else:
                pairs.append((line.strip(), ""))

    # 补齐 / 截断，保证与输入条数一致
    while len(pairs) < len(texts):
        pairs.append((None, ""))
    return pairs[: len(texts)]
