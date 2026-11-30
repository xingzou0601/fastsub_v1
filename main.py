import sys
import os

# --- 打包防崩溃补丁 ---
if getattr(sys, 'frozen', False):
    # 如果是打包后的 exe，强行把 _internal 目录塞进系统路径
    base_dir = os.path.dirname(sys.executable)
    internal_dir = os.path.join(base_dir, '_internal')
    if os.path.exists(internal_dir):
        sys.path.insert(0, internal_dir)
# ----------------------



"""FastSub：视频自动加字幕工具（Gradio 网页版）。"""

import os

# 必须在 import gradio / faster_whisper 之前设置。huggingface_hub 会在被导入时
# 读取 HF_ENDPOINT 并冻结地址；若 gradio 先导入它，这里设置就来不及了，
# 会继续走 huggingface.co 导致国内 ConnectError。
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import logging
import re
import shutil
import sys
import tempfile

import ffmpeg
import gradio as gr

from extractor import extract_audio, get_ffmpeg_cmd
from transcriber import transcribe_audio
from llm_corrector import correct_srt_with_llm, translate_texts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)

# 用于存放用户上传的自定义字体（打包后也不依赖 cwd，且保证可写）
def _get_fonts_dir():
    if getattr(sys, "frozen", False):
        # PyInstaller 打包环境：放到 exe 同目录
        base = os.path.dirname(sys.executable)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "fonts")


FONTS_DIR = _get_fonts_dir()

# 网页下拉菜单显示的中文名 -> FFmpeg/系统实际字体名
FONT_MAP = {
    "微软雅黑": "Microsoft YaHei",
    "黑体": "SimHei",
    "宋体": "SimSun",
    "楷体": "KaiTi",
    "仿宋": "FangSong",
    "华文行楷": "STXingkai",
    "华文彩云": "STCaiyun",
}

# 输出格式 -> 文件后缀 / 视频编码器 / 音频编码器
OUTPUT_FORMATS = {
    "MP4": {"suffix": ".mp4", "vcodec": "libx264", "acodec": "aac"},
    "MKV": {"suffix": ".mkv", "vcodec": "libx264", "acodec": "aac"},
    "AVI": {"suffix": ".avi", "vcodec": "mpeg4", "acodec": "mp2"},
}

# API 服务商默认配置：选择后自动填充 Base URL 和模型名称
API_PROVIDER_DEFAULTS = {
    "DeepSeek": {"base_url": "https://api.deepseek.com", "model": "deepseek-chat"},
    "OpenAI": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "自定义 (Custom)": {"base_url": "", "model": ""},
}

# Whisper 支持的完整语言列表：代码 -> 中文名
WHISPER_LANGUAGES = {
    "af": "南非荷兰语",
    "am": "阿姆哈拉语",
    "ar": "阿拉伯语",
    "as": "阿萨姆语",
    "az": "阿塞拜疆语",
    "ba": "巴什基尔语",
    "be": "白俄罗斯语",
    "bg": "保加利亚语",
    "bn": "孟加拉语",
    "bo": "藏语",
    "br": "布列塔尼语",
    "bs": "波斯尼亚语",
    "ca": "加泰罗尼亚语",
    "cs": "捷克语",
    "cy": "威尔士语",
    "da": "丹麦语",
    "de": "德语",
    "el": "希腊语",
    "en": "英语",
    "es": "西班牙语",
    "et": "爱沙尼亚语",
    "eu": "巴斯克语",
    "fa": "波斯语",
    "fi": "芬兰语",
    "fo": "法罗语",
    "fr": "法语",
    "gl": "加利西亚语",
    "gu": "古吉拉特语",
    "ha": "豪萨语",
    "haw": "夏威夷语",
    "he": "希伯来语",
    "hi": "印地语",
    "hr": "克罗地亚语",
    "ht": "海地克里奥尔语",
    "hu": "匈牙利语",
    "hy": "亚美尼亚语",
    "id": "印尼语",
    "is": "冰岛语",
    "it": "意大利语",
    "ja": "日语",
    "jw": "爪哇语",
    "ka": "格鲁吉亚语",
    "kk": "哈萨克语",
    "km": "高棉语",
    "kn": "卡纳达语",
    "ko": "韩语",
    "la": "拉丁语",
    "lb": "卢森堡语",
    "ln": "林加拉语",
    "lo": "老挝语",
    "lt": "立陶宛语",
    "lv": "拉脱维亚语",
    "mg": "马拉加斯语",
    "mi": "毛利语",
    "mk": "马其顿语",
    "ml": "马拉雅拉姆语",
    "mn": "蒙古语",
    "mr": "马拉地语",
    "ms": "马来语",
    "mt": "马耳他语",
    "my": "缅甸语",
    "ne": "尼泊尔语",
    "nl": "荷兰语",
    "nn": "新挪威语",
    "no": "挪威语",
    "oc": "奥克语",
    "pa": "旁遮普语",
    "pl": "波兰语",
    "ps": "普什图语",
    "pt": "葡萄牙语",
    "ro": "罗马尼亚语",
    "ru": "俄语",
    "sa": "梵语",
    "sd": "信德语",
    "si": "僧伽罗语",
    "sk": "斯洛伐克语",
    "sl": "斯洛文尼亚语",
    "sn": "绍纳语",
    "so": "索马里语",
    "sq": "阿尔巴尼亚语",
    "sr": "塞尔维亚语",
    "su": "巽他语",
    "sv": "瑞典语",
    "sw": "斯瓦希里语",
    "ta": "泰米尔语",
    "te": "泰卢固语",
    "tg": "塔吉克语",
    "th": "泰语",
    "tk": "土库曼语",
    "tl": "他加禄语",
    "tr": "土耳其语",
    "tt": "鞑靼语",
    "uk": "乌克兰语",
    "ur": "乌尔都语",
    "uz": "乌兹别克语",
    "vi": "越南语",
    "yi": "意第绪语",
    "yo": "约鲁巴语",
    "yue": "粤语",
    "zh": "中文",
}

# 下拉显示名：中文名 (代码)，按代码排序；值是对应的语言代码
LANGUAGE_OPTIONS = {
    f"{name} ({code})": code
    for code, name in sorted(WHISPER_LANGUAGES.items())
}

# 双语字幕翻译可选语言（复用 Whisper 的中文名）
TRANSLATE_LANGUAGE_CHOICES = sorted(WHISPER_LANGUAGES.values())
BILINGUAL_MAIN_CHOICES = ["原文"] + TRANSLATE_LANGUAGE_CHOICES


def rgb_to_ass_color(hex_color: str) -> str:
    """把网页选色器的 #RRGGBB 转成 FFmpeg/ASS 需要的 &HAABBGGRR 格式。"""
    hex_color = hex_color.lstrip("#").upper()
    r, g, b = hex_color[0:2], hex_color[2:4], hex_color[4:6]
    # ASS 颜色顺序是 Alpha、Blue、Green、Red；00 表示完全不透明
    return f"&H00{b}{g}{r}"


def get_font_family_name(font_path: str) -> str:
    """读取字体文件内部的字体系列名（用于 force_style 的 FontName）。"""
    try:
        from fontTools.ttLib import TTFont

        font = TTFont(font_path)
        name = font["name"].getDebugName(1)  # name ID 1 = 字体系列名
        if name:
            return name
    except Exception as exc:
        logger.warning("读取字体名称失败，回退到文件名：%s", exc)
    return os.path.splitext(os.path.basename(font_path))[0]


def escape_filter_value(value: str) -> str:
    """转义 libavfilter 参数里的特殊字符，并把反斜杠统一成正斜杠。"""
    value = value.replace("\\", "/")
    for ch in ("'", ":", "[", "]", ",", ";"):
        value = value.replace(ch, "\\" + ch)
    return value


def copy_to_english_temp(video_path: str) -> str:
    """把视频复制到系统临时目录，重命名为纯英文随机名，返回新路径。"""
    original_ext = os.path.splitext(video_path)[1] or ".mp4"
    fd, temp_video = tempfile.mkstemp(suffix=original_ext, prefix="temp_video_")
    os.close(fd)
    try:
        shutil.copy(video_path, temp_video)
    except Exception:
        # 复制失败时清理刚建的空临时文件
        if os.path.exists(temp_video):
            os.remove(temp_video)
        raise
    logger.info("视频已复制到纯英文临时路径：%s", temp_video)
    return temp_video


def build_output_name(video_path: str, output_format: str) -> str:
    """根据原文件名和输出格式，生成 <原名>_subtitled.<后缀> 的文件名。"""
    stem = os.path.splitext(os.path.basename(video_path))[0] or "video"
    spec = OUTPUT_FORMATS.get(output_format, OUTPUT_FORMATS["MP4"])
    return f"{stem}_subtitled{spec['suffix']}"


def resolve_language(selected, manual_code):
    """解析最终语言代码。

    手动输入优先并校验；多选时恰好选一个才强制该语言，
    否则（0 个或多个）返回 None，让 Whisper 自动检测。
    """
    manual = (manual_code or "").strip().lower()
    if manual:
        if manual not in WHISPER_LANGUAGES:
            raise gr.Error("不支持的语言代码")
        return manual
    if isinstance(selected, str):
        selected = [selected]
    langs = [LANGUAGE_OPTIONS.get(s) for s in (selected or []) if LANGUAGE_OPTIONS.get(s)]
    if len(langs) == 1:
        return langs[0]
    return None


def update_api_settings(provider):
    """API 服务商变化时，自动填充 Base URL 和模型名称。"""
    d = API_PROVIDER_DEFAULTS.get(provider, {"base_url": "", "model": ""})
    return d["base_url"], d["model"]


def parse_srt_blocks(srt_text: str):
    """按空行把 SRT 切成字幕块，返回非空块列表。"""
    text = srt_text.replace("\r\n", "\n").replace("\r", "\n")
    return [b.strip() for b in text.split("\n\n") if b.strip()]


def serialize_srt_blocks(blocks) -> str:
    """把字幕块重新拼成标准 SRT 文本。"""
    return "\n\n".join(blocks) + "\n"


def block_text(block: str) -> str:
    """取字幕块里的正文（去掉序号和时间轴两行）。"""
    lines = block.split("\n")
    return "\n".join(lines[2:]).strip() if len(lines) > 2 else ""


def block_timecode(block: str) -> str:
    """取字幕块的时间轴。"""
    lines = block.split("\n")
    return lines[1].strip() if len(lines) >= 2 else ""


def make_bilingual_srt(srt_text, api_key, base_url, model, main_lang, sub_lang):
    """把单语 SRT 变成双语 SRT，由 Python 精确拼接，避免大模型重排结构。"""
    blocks = parse_srt_blocks(srt_text)
    if not blocks:
        return srt_text

    texts = [block_text(b) for b in blocks]
    pairs = translate_texts(texts, api_key, base_url, model, main_lang, sub_lang)

    new_blocks = []
    for block, original_text, (main_t, sub_t) in zip(blocks, texts, pairs):
        lines = block.split("\n")
        idx = lines[0] if lines else ""
        tc = lines[1] if len(lines) >= 2 else ""
        if main_lang == "原文":
            main_line = original_text
        else:
            main_line = (main_t or "").strip()
        sub_line = (sub_t or "").strip()
        new_blocks.append(f"{idx}\n{tc}\n{main_line}\n{sub_line}")

    return serialize_srt_blocks(new_blocks)


def block_idx_from_label(label: str):
    """从下拉标签里解析出块索引（0 基）。标签形如：第 5 段 | ..."""
    m = re.match(r"第\s*(\d+)\s*段", label or "")
    return int(m.group(1)) - 1 if m else None


def do_search(srt_text, query):
    """在字幕正文里查找 query，返回 (下拉选项, 状态文本)。"""
    query = (query or "").strip()
    if not query:
        return gr.Dropdown(choices=[], value=None), "请输入要查找的内容"

    blocks = parse_srt_blocks(srt_text)
    matches = []
    for i, block in enumerate(blocks):
        text = block_text(block)
        if query.lower() in text.lower():
            tc = block_timecode(block)
            snippet = text.replace("\n", " ").strip()
            if len(snippet) > 25:
                snippet = snippet[:25] + "…"
            matches.append(f"第 {i + 1} 段 | {tc} | {snippet}")

    if not matches:
        return gr.Dropdown(choices=[], value=None), "未找到匹配内容"
    return gr.Dropdown(choices=matches, value=None), f"找到 **{len(matches)}** 处匹配"


def load_selected(selected_label, srt_text):
    """选中某条匹配后，把该段的正文载入可编辑框。"""
    idx = block_idx_from_label(selected_label)
    if idx is None:
        return ""
    blocks = parse_srt_blocks(srt_text)
    if 0 <= idx < len(blocks):
        return block_text(blocks[idx])
    return ""


def apply_edit(selected_label, srt_text, new_text):
    """把编辑后的正文写回选中的那条字幕。"""
    if not selected_label:
        return srt_text, "⚠️ 请先选择一条匹配结果"

    idx = block_idx_from_label(selected_label)
    if idx is None:
        return srt_text, "⚠️ 无法定位该字幕"

    blocks = parse_srt_blocks(srt_text)
    if not (0 <= idx < len(blocks)):
        return srt_text, "⚠️ 字幕位置已失效，请重新查找"

    lines = blocks[idx].split("\n")
    # 保留序号和时间轴，只替换正文
    new_block = "\n".join(lines[:2] + [new_text.strip()])
    blocks[idx] = new_block
    return serialize_srt_blocks(blocks), "✅ 已应用修改，记得点“重新生成视频”"


def burn_subtitles(video_path, srt_path, output_path, font_name, font_size, font_color, font_file, output_format, show_outline, bilingual):
    """把 srt_path 的字幕烧录到 video_path，结果写到 output_path。"""
    if font_file:
        # 用户上传了自定义字体：拷贝到 fonts 目录，读取其内部字体名
        os.makedirs(FONTS_DIR, exist_ok=True)
        dest_font = os.path.join(FONTS_DIR, os.path.basename(font_file))
        shutil.copy2(font_file, dest_font)
        font_family = get_font_family_name(dest_font)
        fontsdir = escape_filter_value(FONTS_DIR)
    else:
        # 未上传则使用下拉菜单里的系统字体
        font_family = FONT_MAP.get(font_name, "SimHei")
        fontsdir = None

    ass_color = rgb_to_ass_color(font_color)
    outline_part = "Outline=2,OutlineColour=&H00000000," if show_outline else ""
    spacing_part = "Spacing=3," if bilingual else ""
    max_lines = 2 if bilingual else 1
    force_style = (
        f"FontName={font_family},"
        f"FontSize={int(font_size)},"
        f"PrimaryColour={ass_color},"
        f"{outline_part}"
        f"{spacing_part}"
        f"WrapStyle=2,"
        f"MaxLines={max_lines}"
    )

    escaped_srt = escape_filter_value(srt_path)
    if fontsdir:
        vf = (
            f"subtitles=filename='{escaped_srt}'"
            f":fontsdir='{fontsdir}'"
            f":force_style='{force_style}'"
        )
    else:
        vf = (
            f"subtitles=filename='{escaped_srt}'"
            f":force_style='{force_style}'"
        )

    spec = OUTPUT_FORMATS.get(output_format, OUTPUT_FORMATS["MP4"])
    (
        ffmpeg
        .input(video_path)
        .output(
            output_path,
            vf=vf,
            vcodec=spec["vcodec"],
            acodec=spec["acodec"],
            pix_fmt="yuv420p",
        )
        .run(cmd=get_ffmpeg_cmd(), overwrite_output=True, quiet=True)
    )
    return output_path


def process_video(video_path, font_name, font_size, font_color, show_outline, font_file, output_format, languages, language_manual, api_key, enable_correction, base_url, model_name, prompt, bilingual_enabled, main_lang, sub_lang):
    """完整流程：抽音频 -> 识别 -> 纠错/双语 -> 烧录，返回 (视频路径, SRT 文本)。"""
    if not video_path:
        raise gr.Error("请先上传视频")

    # 双语 / 方言润色依赖大模型，一开始就校验 API Key，避免白跑
    needs_llm = enable_correction or bilingual_enabled
    resolved_key = ""
    if needs_llm:
        resolved_key = (api_key or "").strip() or os.environ.get("OPENAI_API_KEY", "")
        if not resolved_key:
            raise gr.Error("错误：生成双语或风格化字幕需要大模型支持，请先在设置中填写 API Key！")

    # 提前解析并校验语言，避免无效代码走到后面才崩
    language = resolve_language(languages, language_manual)

    spec = OUTPUT_FORMATS.get(output_format, OUTPUT_FORMATS["MP4"])

    temp_video = None
    temp_audio = None
    temp_srt = None
    output_path = None

    try:
        # 0. 复制到纯英文临时路径，避免 FFmpeg 中文路径乱码
        temp_video = copy_to_english_temp(video_path)

        fd, temp_audio = tempfile.mkstemp(suffix=".wav", prefix="fastsub_")
        os.close(fd)
        fd, temp_srt = tempfile.mkstemp(suffix=".srt", prefix="fastsub_")
        os.close(fd)
        fd, output_path = tempfile.mkstemp(suffix=spec["suffix"], prefix="fastsub_out_")
        os.close(fd)

        # 1. 抽取音频
        logger.info("开始抽取音频...")
        try:
            extract_audio(temp_video, temp_audio)
        except Exception as exc:
            logger.exception("音频抽取失败")
            raise gr.Error("视频格式无法解析，请尝试更换视频") from exc

        # 2. 语音识别，生成 SRT 字幕
        logger.info("开始语音识别...")
        transcribe_audio(temp_audio, temp_srt, language=language)

        # 读取生成的 SRT 内容，供界面展示
        with open(temp_srt, "r", encoding="utf-8") as f:
            srt_text = f.read()

        # 2.5 可选：大模型处理（纠错 / 双语翻译）
        if needs_llm:
            base_url_clean = (base_url or "").strip()
            model_clean = (model_name or "").strip()
            if not base_url_clean:
                raise gr.Error("请填写 Base URL")
            if not model_clean:
                raise gr.Error("请填写模型名称")

            if enable_correction:
                prompt_clean = (prompt or "").strip() or "请修正这段字幕的错别字和语法"
                logger.info("开始大模型纠错...")
                try:
                    srt_text = correct_srt_with_llm(srt_text, resolved_key, base_url_clean, model_clean, prompt_clean)
                    logger.info("大模型纠错完成")
                except Exception as exc:
                    logger.exception("大模型纠错失败")
                    raise gr.Error(f"大模型纠错失败：{exc}") from exc

            if bilingual_enabled:
                logger.info("开始双语字幕翻译...")
                try:
                    srt_text = make_bilingual_srt(srt_text, resolved_key, base_url_clean, model_clean, main_lang, sub_lang)
                    logger.info("双语字幕翻译完成")
                except Exception as exc:
                    logger.exception("双语翻译失败")
                    raise gr.Error(f"双语翻译失败：{exc}") from exc

            with open(temp_srt, "w", encoding="utf-8") as f:
                f.write(srt_text)

        # 3. 烧录字幕
        logger.info("开始烧录字幕...")
        burn_subtitles(temp_video, temp_srt, output_path, font_name, font_size, font_color, font_file, output_format, show_outline, bilingual_enabled)

        # 4. 烧录完成后，重命名回用户想要的名字
        final_path = os.path.join(os.path.dirname(output_path), build_output_name(video_path, output_format))
        os.replace(output_path, final_path)

        logger.info("处理完成，输出视频：%s", final_path)
        return final_path, srt_text
    finally:
        # 无论成功还是失败，都清理临时英文视频、音频和字幕文件
        for path in (temp_video, temp_audio, temp_srt, output_path):
            if path and os.path.exists(path):
                os.remove(path)
                logger.info("已清理临时文件：%s", path)


def regenerate_video(video_path, font_name, font_size, font_color, show_outline, font_file, srt_text, output_format, bilingual_enabled):
    """读取编辑后的 SRT 文本，重新烧录生成视频。"""
    if not video_path:
        raise gr.Error("请先上传视频")
    if not srt_text or not srt_text.strip():
        raise gr.Error("字幕内容为空，请先生成或输入字幕")

    spec = OUTPUT_FORMATS.get(output_format, OUTPUT_FORMATS["MP4"])

    temp_video = None
    temp_srt = None
    output_path = None

    try:
        # 同样复制到纯英文临时路径，避免中文路径问题
        temp_video = copy_to_english_temp(video_path)

        fd, temp_srt = tempfile.mkstemp(suffix=".srt", prefix="fastsub_")
        os.close(fd)
        fd, output_path = tempfile.mkstemp(suffix=spec["suffix"], prefix="fastsub_out_")
        os.close(fd)

        # 把界面里编辑后的文本写回临时 srt 文件
        with open(temp_srt, "w", encoding="utf-8") as f:
            f.write(srt_text)

        logger.info("用编辑后的字幕重新烧录...")
        burn_subtitles(temp_video, temp_srt, output_path, font_name, font_size, font_color, font_file, output_format, show_outline, bilingual_enabled)

        final_path = os.path.join(os.path.dirname(output_path), build_output_name(video_path, output_format))
        os.replace(output_path, final_path)

        logger.info("重新生成完成，输出视频：%s", final_path)
        return final_path
    finally:
        for path in (temp_video, temp_srt, output_path):
            if path and os.path.exists(path):
                os.remove(path)
                logger.info("已清理临时文件：%s", path)


with gr.Blocks(title="FastSub · 视频自动加字幕") as demo:
    gr.Markdown("# FastSub · 视频自动加字幕")
    gr.Markdown("> **注：** 生成双语字幕、方言润色必须填写 API Key，否则只能生成单语字幕。")
    gr.Markdown("上传视频，自动识别语音并烧录字幕；可在右侧文本框修改字幕，然后一键重新生成。")

    # API 连接配置（放在最顶部，便于一进来直接填写）
    with gr.Row():
        api_provider = gr.Dropdown(
            choices=list(API_PROVIDER_DEFAULTS.keys()),
            value="DeepSeek",
            label="API 服务商",
        )
        base_url = gr.Textbox(
            lines=1,
            label="Base URL",
            value="https://api.deepseek.com",
        )
        model_name = gr.Textbox(
            lines=1,
            label="模型名称",
            value="deepseek-chat",
        )
        api_key_input = gr.Textbox(
            lines=1,
            type="password",
            label="API Key",
            placeholder="sk-...",
        )

    with gr.Row():
        with gr.Column():
            video_input = gr.File(
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv"],
                type="filepath",
                label="上传视频（MP4 / MKV / MOV / AVI / FLV）",
            )
            font_dropdown = gr.Dropdown(
                choices=list(FONT_MAP.keys()),
                value="微软雅黑",
                label="字体（系统字体）",
            )
            font_size = gr.Slider(
                minimum=10,
                maximum=100,
                value=24,
                step=1,
                label="字体大小",
            )
            font_color = gr.ColorPicker(
                value="#FFFFFF",
                label="字幕颜色",
            )
            outline_checkbox = gr.Checkbox(
                value=False,
                label="黑色描边（边框）",
            )
            font_file = gr.File(
                file_types=[".ttf", ".otf"],
                type="filepath",
                label="上传自定义字体（可选，.ttf / .otf）",
            )
            output_format_dropdown = gr.Dropdown(
                choices=list(OUTPUT_FORMATS.keys()),
                value="MP4",
                label="输出视频格式",
            )
            language_dropdown = gr.Dropdown(
                choices=list(LANGUAGE_OPTIONS.keys()),
                value=[],
                multiselect=True,
                filterable=True,
                label="目标语言（可多选，支持搜索）",
                info="下拉框内可直接输入关键字搜索；不选或选多个 = 自动检测，选一个 = 强制该语言",
            )
            language_manual = gr.Textbox(
                lines=1,
                label="其他语言代码（可选，单个，覆盖上面的选择）",
                placeholder="例如：pt、fi、cs…",
            )
            with gr.Accordion("大模型纠错", open=False):
                enable_correction_checkbox = gr.Checkbox(
                    value=False,
                    label="启用纠错",
                )
                prompt = gr.Textbox(
                    lines=3,
                    label="自定义纠错提示词（Prompt）",
                    value="请修正这段字幕的错别字和语法",
                )
            with gr.Accordion("双语字幕设置", open=False):
                bilingual_checkbox = gr.Checkbox(
                    value=False,
                    label="开启双语字幕",
                )
                main_lang_dropdown = gr.Dropdown(
                    choices=BILINGUAL_MAIN_CHOICES,
                    value="原文",
                    label="主字幕语言（置于上方）",
                    filterable=True,
                )
                sub_lang_dropdown = gr.Dropdown(
                    choices=TRANSLATE_LANGUAGE_CHOICES,
                    value="英语",
                    label="副字幕语言（置于下方）",
                    filterable=True,
                )
            generate_btn = gr.Button("生成视频", variant="primary")

        with gr.Column():
            output_video = gr.Video(label="带字幕的视频")
            srt_textbox = gr.Textbox(
                lines=10,
                label="生成的 SRT 字幕（可编辑，改完点“重新生成视频”）",
            )
            regenerate_btn = gr.Button("重新生成视频")

            with gr.Accordion("🔍 查找字幕（定位并修改错别字）", open=False):
                search_box = gr.Textbox(
                    lines=1,
                    label="查找内容",
                    placeholder="输入文字后点“查找”",
                )
                search_btn = gr.Button("查找")
                search_status = gr.Markdown("")
                match_dropdown = gr.Dropdown(
                    choices=[],
                    label="匹配结果（选择一条以定位）",
                )
                match_preview = gr.Textbox(
                    lines=3,
                    label="选中字幕的文本（可直接修改）",
                )
                apply_btn = gr.Button("应用修改到这条字幕")

    generate_btn.click(
        fn=process_video,
        inputs=[video_input, font_dropdown, font_size, font_color, outline_checkbox, font_file, output_format_dropdown, language_dropdown, language_manual, api_key_input, enable_correction_checkbox, base_url, model_name, prompt, bilingual_checkbox, main_lang_dropdown, sub_lang_dropdown],
        outputs=[output_video, srt_textbox],
    )

    regenerate_btn.click(
        fn=regenerate_video,
        inputs=[video_input, font_dropdown, font_size, font_color, outline_checkbox, font_file, srt_textbox, output_format_dropdown, bilingual_checkbox],
        outputs=output_video,
    )

    search_btn.click(
        fn=do_search,
        inputs=[srt_textbox, search_box],
        outputs=[match_dropdown, search_status],
    )

    match_dropdown.change(
        fn=load_selected,
        inputs=[match_dropdown, srt_textbox],
        outputs=match_preview,
    )

    apply_btn.click(
        fn=apply_edit,
        inputs=[match_dropdown, srt_textbox, match_preview],
        outputs=[srt_textbox, search_status],
    )

    api_provider.change(
        fn=update_api_settings,
        inputs=api_provider,
        outputs=[base_url, model_name],
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True)
