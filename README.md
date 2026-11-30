# 🎬 FastSub - 视频自动加字幕工具

基于 **FFmpeg** 和 **faster-whisper** 打造的高效视频字幕生成器。支持多语言识别、AI 大模型纠错与双语字幕、以及高度自定义的字幕样式。

## ✨ 核心亮点

- 🚀 **极速推理**：底层使用 `faster-whisper` (CTranslate2)，支持 GPU (CUDA) / CPU 自动切换。
- 🌍 **多语言与方言**：支持中、英、日、俄等数十种语言，并支持手动锁定语言以提高准确率。
- 🧠 **AI 智能纠错**：无缝接入 DeepSeek / OpenAI 等大模型 API，自动修正错别字、润色语法、生成双语字幕。
- 🎨 **样式自定义**：支持自定义字幕字体、大小、颜色。
- 💻 **双端可用**：既支持打包为纯本地运行的 `.exe`，也支持部署为 Web 网页版。

## 🛠️ 快速开始

### 1. 环境依赖
请确保已安装 Python 3.9+ 以及 FFmpeg。
```bash
pip install -r requirements.txt

python main.py
```

本项目采用 [MIT License](LICENSE) 协议。
