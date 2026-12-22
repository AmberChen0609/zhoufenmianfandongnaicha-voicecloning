import os
import sys
import warnings

# ---------------------------------------------------------------------------
# 1. 环境初始化与路径锁定
# ---------------------------------------------------------------------------
warnings.filterwarnings("ignore", category=UserWarning)

script_dir = os.path.dirname(os.path.abspath(__file__))

local_cache = os.path.abspath(os.path.join(script_dir, "model_cache"))

if not os.path.exists(local_cache):
    os.makedirs(local_cache)

os.environ["HF_HOME"] = local_cache
os.environ["XDG_CACHE_HOME"] = local_cache

# ---------------------------------------------------------------------------
# 2. 智能下载逻辑
# ---------------------------------------------------------------------------
# 这是 ResembleAI/chatterbox 下载后的标准目录名
# ---------------------------------------------------------------------------
# 2. 强制离线模式（本地缓存已存在）
# ---------------------------------------------------------------------------
print(f"[*] 使用本地模型缓存目录: {local_cache}")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
print(
    "[*] 已启用 Hugging Face 离线模式，不会尝试联网。")  # ---------------------------------------------------------------------------
# 强制指定 Cangjie5_TC.json 路径（解决离线环境找不到文件的问题）
# ---------------------------------------------------------------------------
cangjie_path = os.path.join(
    local_cache,
    "hub",
    "models--ResembleAI--chatterbox",
    "snapshots",
    "05e904af2b5c7f8e482687a9d7336c5c824467d9",  # 你的 snapshot hash
    "Cangjie5_TC.json"
)

# 如果上面的 hash 不确定，可以动态查找
if not os.path.exists(cangjie_path):
    import glob

    pattern = os.path.join(local_cache, "hub", "models--ResembleAI--chatterbox", "snapshots", "*", "Cangjie5_TC.json")
    matches = glob.glob(pattern)
    if matches:
        cangjie_path = matches[0]
        print(f"[*] 自动定位到 Cangjie5_TC.json: {cangjie_path}")

if os.path.exists(cangjie_path):
    os.environ["CANGJIE_MAPPING_PATH"] = cangjie_path
    print(f"[*] 已设置 CANGJIE_MAPPING_PATH={cangjie_path}")
else:
    print(f"[!] 警告：未找到 Cangjie5_TC.json，可能会影响中文处理")
# ---------------------------------------------------------------------------
# 3. 原始依赖库导入
# ---------------------------------------------------------------------------
import io
import torch
import tempfile
import gradio as gr
import wave
import numpy as np
import re

# 在 from chatterbox.mtl_tts import ... 之前加入
cangjie_file = os.path.join(
    local_cache, "hub", "models--ResembleAI--chatterbox",
    "snapshots", "05e904af2b5c7f8e482687a9d7336c5c824467d9",
    "Cangjie5_TC.json"
)
if os.path.exists(cangjie_file):
    os.environ["CANGJIE_MAPPING_PATH"] = cangjie_file
# 拼音与粤拼支持
try:
    from pypinyin import pinyin, Style

    PYPINYIN_AVAILABLE = True
except ImportError:
    PYPINYIN_AVAILABLE = False

try:
    import ToJyutping

    TOJYUTPING_AVAILABLE = True
except ImportError:
    TOJYUTPING_AVAILABLE = False

# Perth 水印补丁 (保持 Week 7 修复逻辑)
try:
    import perth


    class _DummyWatermarker:
        def apply_watermark(self, audio, *args, **kwargs):
            return audio


    perth.PerthImplicitWatermarker = _DummyWatermarker
except Exception:
    pass

# ========== 强制加载 Cangjie5_TC.json，绕过网络/缓存查找 ==========
import json
import os
from unittest.mock import MagicMock

# 1. 定位本地 Cangjie5_TC.json 文件
cangjie_path = None
base_cache = os.path.abspath(os.path.join(os.path.dirname(__file__), "model_cache"))
possible_paths = [
    os.path.join(base_cache, "hub", "models--ResembleAI--chatterbox", "snapshots",
                 "05e904af2b5c7f8e482687a9d7336c5c824467d9", "Cangjie5_TC.json"),
    os.path.join(base_cache, "Cangjie5_TC.json"),
]
for p in possible_paths:
    if os.path.exists(p):
        cangjie_path = p
        break

if cangjie_path is None:
    # 自动递归搜索
    import glob

    pattern = os.path.join(base_cache, "**", "Cangjie5_TC.json")
    matches = glob.glob(pattern, recursive=True)
    if matches:
        cangjie_path = matches[0]

if cangjie_path:
    print(f"[*] 找到 Cangjie 映射文件: {cangjie_path}")
    # 预读内容
    with open(cangjie_path, 'r', encoding='utf-8') as f:
        cangjie_data = json.load(f)

    # 2. 在 chatterbox 加载前，mock 掉它的下载/缓存函数
    # 先保存原始导入钩子
    import sys
    from huggingface_hub import hf_hub_download, try_to_load_from_cache


    def fake_hf_hub_download(*args, **kwargs):
        # 如果请求的是 Cangjie5_TC.json，直接返回本地路径
        if kwargs.get('filename') == 'Cangjie5_TC.json' or args and 'Cangjie5_TC.json' in str(args):
            return cangjie_path
        # 其他文件正常处理（但离线模式下会失败，不过我们只需要这一个文件）
        raise Exception("Offline: cannot download other files")


    def fake_try_to_load_from_cache(*args, **kwargs):
        if 'Cangjie5_TC.json' in str(args) or 'Cangjie5_TC.json' in str(kwargs):
            return cangjie_path
        return None


    # 替换模块中的函数（作用于整个进程）
    import huggingface_hub

    huggingface_hub.hf_hub_download = fake_hf_hub_download
    huggingface_hub.try_to_load_from_cache = fake_try_to_load_from_cache

    # 也替换可能直接导入的函数
    import gradio_client.utils as gc_utils

    if hasattr(gc_utils, 'hf_hub_download'):
        gc_utils.hf_hub_download = fake_hf_hub_download

    print("[*] 已注入 Cangjie 文件加载补丁")
else:
    print("[!] 严重错误：找不到 Cangjie5_TC.json，语音合成将失败")
# ========== 补丁结束 ==========
# ---------------------------------------------------------------------------
# 4. Chatterbox TTS 加载
# ---------------------------------------------------------------------------
print("Loading ChatterboxTTS…")
try:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 修正：只传递 device，库会自动根据 HF_HOME 环境变量去 model_cache 找模型
    tts_model = ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
    TTS_AVAILABLE = True
    print("Chatterbox TTS loaded ✅")
except (ImportError, Exception) as e:
    TTS_AVAILABLE = False
    tts_model = None
    print(f"⚠ Chatterbox not available: {e}")
    import traceback

    traceback.print_exc()

# ---------------------------------------------------------------------------
# 5. 辅助函数
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Cantonese": "zh",
    "Mandarin": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "French": "fr",
    "Spanish": "es",
}


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text or ""))


def _tokenizer_class_name() -> str:
    tok = getattr(tts_model, "tokenizer", None)
    return type(tok).__name__ if tok is not None else "UnknownTokenizer"


def text_to_phonemes(text: str, language_label: str) -> str:
    """根据 UI 语言标签，处理粤拼逻辑"""
    if language_label == "Cantonese" and TOJYUTPING_AVAILABLE:
        try:
            return ToJyutping.get_jyutping_text(text)
        except Exception as e:
            print(f"粤拼转换失败: {e}")
            return text
    return text


# ---------------------------------------------------------------------------
# 6. TTS 核心逻辑
# ---------------------------------------------------------------------------
def _clone(ref_audio_path: str, text: str, language_label: str,
           exaggeration: float, cfg_weight: float):
    if tts_model is None:
        return None, "Chatterbox TTS not loaded. Check logs."
    if not text.strip():
        return None, "Please enter text to synthesise."
    if ref_audio_path is None:
        return None, "Please upload a reference voice audio file."

    language_id = SUPPORTED_LANGUAGES.get(language_label, "en")
    processed_text = text_to_phonemes(text.strip(), language_label)
    romanized = (processed_text != text.strip())

    wav = tts_model.generate(
        processed_text,
        language_id=language_id,
        audio_prompt_path=ref_audio_path,
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
    )

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        wav_np = wav.detach().cpu().numpy().flatten()
        wav_np = np.nan_to_num(wav_np, nan=0.0, posinf=0.0, neginf=0.0)
        wav_np = np.clip(wav_np, -1.0, 1.0)
        pcm_data = (wav_np * 32767).astype(np.int16)
        with wave.open(tmp.name, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(pcm_data.tobytes())
    except Exception as e:
        return None, f"❌ Audio encoding failed: {str(e)}"

    rom_tag = " | romanized (Jyutping)" if romanized else ""
    return tmp.name, f"✅ Generated ({language_id.upper()}) | {len(text)} chars{rom_tag}"


# ---------------------------------------------------------------------------
# 7. Gradio UI 构建 (青绿色液体玻璃主题，F4 分栏结构)
# ---------------------------------------------------------------------------
def clone_voice(ref_audio, text, language_label, exaggeration, cfg):
    return _clone(ref_audio, text, language_label, exaggeration, cfg)


def language_tour(ref_audio, text, exaggeration, cfg):
    if not TTS_AVAILABLE:
        return [None] * len(SUPPORTED_LANGUAGES)
    outputs = []
    for label in SUPPORTED_LANGUAGES.keys():
        path, _ = _clone(ref_audio, text, label, exaggeration, cfg)
        outputs.append(path)
    return outputs


device_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
tts_status = "✅ Loaded (Local)" if TTS_AVAILABLE else "❌ Not available"

# 定义青绿色玻璃拟态 CSS
liquid_glass_css = """
body, .gradio-container {
    background: linear-gradient(135deg, #e0f7fa 0%, #80deea 100%) !important;
    min-height: 100vh;
}
/* 玻璃拟态全局卡片样式 */
.gr-panel, .gr-box, .gr-form, .gr-block {
    background: rgba(255, 255, 255, 0.45) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.6) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 32px 0 rgba(0, 184, 212, 0.15) !important;
}
/* 强制青绿色主按钮 */
button.primary {
    background: linear-gradient(135deg, #00b8d4 0%, #00e5ff 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: bold !important;
    box-shadow: 0 4px 15px rgba(0, 184, 212, 0.4) !important;
    transition: all 0.3s ease !important;
}
button.primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 184, 212, 0.6) !important;
}
"""

with gr.Blocks(title="Group ZhouFenMianFan — Voice Cloning", css=liquid_glass_css) as demo:
    gr.Markdown("# Group ZhouFenMianFan — Cross-Lingual Voice Cloning\nChatterbox TTS | HPC: aaillm.eduhk.hk")

    with gr.Tab("Clone Voice"):
        with gr.Row():
            # 左侧分栏：参考音频与输出
            with gr.Column(scale=1):
                t1_ref = gr.Audio(type="filepath", label="Reference voice (WAV, 3–10 sec ideal)")
                t1_audio = gr.Audio(type="filepath", label="Cloned audio output")
                t1_status = gr.Textbox(label="Status", lines=1, interactive=False)

            # 右侧分栏：控制参数与执行
            with gr.Column(scale=2):
                t1_text = gr.Textbox(label="Text to synthesise", lines=5, placeholder="Enter text in any language…")
                with gr.Row():
                    # 语言选择框原封不动
                    t1_lang = gr.Dropdown(choices=list(SUPPORTED_LANGUAGES.keys()), value="English",
                                          label="Target language")
                    t1_exag = gr.Slider(0.0, 1.5, value=0.5, step=0.05, label="Exaggeration")
                    t1_cfg = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="CFG weight")
                t1_btn = gr.Button("Generate Voice", variant="primary")

        t1_btn.click(clone_voice, inputs=[t1_ref, t1_text, t1_lang, t1_exag, t1_cfg], outputs=[t1_audio, t1_status])

    with gr.Tab("Language Tour"):
        gr.Markdown("Generate the same text in all supported languages at once.")
        with gr.Row():
            # 同样采用左右分栏布局
            with gr.Column(scale=1):
                t2_ref = gr.Audio(type="filepath", label="Reference voice")
            with gr.Column(scale=2):
                t2_text = gr.Textbox(label="Text", lines=2, value="Hello, welcome to our AI demonstration today.")
                with gr.Row():
                    t2_exag = gr.Slider(0.0, 1.5, value=0.5, step=0.05, label="Exaggeration")
                    t2_cfg = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="CFG weight")
                t2_btn = gr.Button("Generate All Languages", variant="primary")

        lang_outputs = []
        for label in SUPPORTED_LANGUAGES:
            with gr.Row():
                gr.Markdown(f"**{label}**")
                lang_outputs.append(gr.Audio(type="filepath", label=label))
        t2_btn.click(language_tour, inputs=[t2_ref, t2_text, t2_exag, t2_cfg], outputs=lang_outputs)

    # 参考 f4 将 Settings 改为底部折叠面板
    with gr.Accordion("Settings", open=False):
        gr.Markdown(
            f"**Chatterbox TTS**: {tts_status}\n\n"
            f"**Supported languages**: {', '.join(SUPPORTED_LANGUAGES.keys())}\n\n"
            f"**Device**: `{device_info}`\n\n"
            f"**Local Path**: `{local_cache}`\n\n"
            f"**Offline Mode**: {'Locked' if os.environ.get('HF_HUB_OFFLINE') == '1' else 'Active'}\n\n"
            "**Ethical note**: Voice cloning requires consent from the voice owner."
        )

# ---------------------------------------------------------------------------
# 8. 启动
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    PORT = int(os.environ.get("GRADIO_SERVER_PORT", 7867))
    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        share=False,
        root_path="/zhoumian"
    )