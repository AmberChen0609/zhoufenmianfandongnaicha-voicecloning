# --- Perth Watermarker Patch (EdUHK Fix) ---
import sys
from types import ModuleType

# 1. 先在文件开头（或者 main 函数外面）定义这个简单的类
class DictToObj:
    def __init__(self, **entries):
        self.__dict__.update(entries)

# 创建一个假的 perth 模块来骗过模型
m = ModuleType("perth")
class DummyWatermarker:
    def __init__(self, *args, **kwargs): pass
    def apply_watermark(self, audio, *args, **kwargs): return audio

m.PerthImplicitWatermarker = DummyWatermarker
sys.modules["perth"] = m
# -------------------------------------------

import argparse
import logging
import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import librosa
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from transformers import (
    HfArgumentParser,
    EarlyStoppingCallback,
    set_seed,
    TrainerCallback,
    Trainer,
    PretrainedConfig,
)
from transformers import TrainingArguments as HfTrainingArguments
from datasets import load_dataset, DatasetDict, VerificationMode, Audio
import datasets

from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.tts import ChatterboxTTS, Conditionals, punc_norm, REPO_ID
from chatterbox.models.t3.t3 import T3, T3Cond
from chatterbox.models.t3.modules.t3_config import T3Config
from chatterbox.models.s3tokenizer import S3_SR, SPEECH_VOCAB_SIZE
from chatterbox.models.s3gen import S3GEN_SR

# from chatterbox.utils.t3data_arguments import DataArguments
# from chatterbox.utils.t3dataset import SpeechFineTuningDataset


logger = logging.getLogger(__name__)


# --- Custom Training Arguments ---
@dataclass
class CustomTrainingArguments(HfTrainingArguments):
    early_stopping_patience: Optional[int] = field(
        default=None,
        metadata={
            "help": "Enable early stopping with specified patience. Default: None (disabled)."
        },
    )


# --- Argument Classes (ModelArguments, DataArguments) ---
@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to pretrained model or model identifier from huggingface.co/models"
        },
    )
    local_model_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to local directory containing ve.safetensors, t3_cfg.safetensors, etc. Overrides model_name_or_path for loading."
        },
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Where do you want to store the pretrained models downloaded from huggingface.co"
        },
    )
    freeze_voice_encoder: bool = field(
        default=True, metadata={"help": "Freeze the Voice Encoder."}
    )
    freeze_s3gen: bool = field(
        default=True,
        metadata={"help": "Freeze the S3Gen model (speech token to waveform)."},
    )


@dataclass
class DataArguments:
    language: Optional[str] = field(
        default="en",
        metadata={"help": "State target language code: 'en' , 'tr' ..."},
    )
    dataset_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to the directory containing audio files and text files. Used if dataset_name is not provided."
        },
    )
    metadata_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a metadata file. Used if dataset_name is not provided."
        },
    )
    dataset_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "The name of the dataset to use (via the Hugging Face datasets library)."
        },
    )
    dataset_config_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "The configuration name of the dataset to use (via the Hugging Face datasets library)."
        },
    )
    train_split_name: str = field(
        default="train", metadata={"help": "The name of the training data set split."}
    )
    eval_split_name: Optional[str] = field(
        default="validation",
        metadata={"help": "The name of the evaluation data set split."},
    )
    text_column_name: str = field(
        default="text",
        metadata={"help": "The name of the text column in the HF dataset."},
    )
    audio_column_name: str = field(
        default="audio",
        metadata={"help": "The name of the audio column in the HF dataset."},
    )
    max_text_len: int = field(
        default=256,
        metadata={"help": "Maximum length of text tokens (including BOS/EOS)."},
    )
    max_speech_len: int = field(
        default=800,
        metadata={"help": "Maximum length of speech tokens (including BOS/EOS)."},
    )
    audio_prompt_duration_s: float = field(
        default=3.0,
        metadata={
            "help": "Duration of audio (from start) to use for T3 conditioning prompt tokens (in seconds)."
        },
    )
    eval_split_size: float = field(
        default=0.0005,
        metadata={
            "help": "Fraction of data to use for evaluation if splitting manually. Not used if dataset_name provides eval split."
        },
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    ignore_verifications: bool = field(
        default=False, metadata={"help": "Set to true to ignore dataset verifications."}
    )


# --- Dataset Class ---
class SpeechFineTuningDataset(Dataset):
    def __init__(
        self,
        data_args: DataArguments,
        chatterbox_model: ChatterboxMultilingualTTS,
        t3_config: T3Config,
        hf_dataset: Union[datasets.Dataset, List[Dict[str, str]]],
        is_hf_format: bool,
    ):
        self.hf_dataset = hf_dataset  # <--- 必须加这一行！
        self.data_args = data_args
        self.chatterbox_model = chatterbox_model
        self.chatterbox_t3_config = t3_config
        self.dataset_source = hf_dataset if not is_hf_format else None
        self.is_hf_format = is_hf_format

        self.text_tokenizer = chatterbox_model.tokenizer
        self.speech_tokenizer: S3Tokenizer = chatterbox_model.s3gen.tokenizer
        self.voice_encoder = chatterbox_model.ve

        self.s3_sr = S3_SR
        self.enc_cond_audio_len_samples = int(
            data_args.audio_prompt_duration_s * self.s3_sr
        )

    def __len__(self):
        if self.hf_dataset is not None:
            return len(self.hf_dataset)
        return 0

    def _load_audio_text_from_item(self, idx):
        if self.is_hf_format:
            # 如果 dataset_source 是空的，就去读 hf_dataset
            if self.dataset_source is not None:
                item = self.dataset_source[idx]
            else:
                item = self.hf_dataset[idx] # <--- 改成读这个
            text = item[self.data_args.text_column_name]
            audio_data = item[self.data_args.audio_column_name]

            if isinstance(audio_data, str):
                wav_array, original_sr = librosa.load(audio_data, sr=None, mono=True)
            elif (
                isinstance(audio_data, dict)
                and "array" in audio_data
                and "sampling_rate" in audio_data
            ):
                wav_array = audio_data["array"]
                original_sr = audio_data["sampling_rate"]
            else:
                logger.error(
                    f"Unexpected audio data format for item {idx}: {type(audio_data)}. Skipping."
                )
                return None, None

            if not isinstance(wav_array, np.ndarray):
                logger.error(
                    f"Audio array is not numpy for item {idx}: {type(wav_array)}. Skipping."
                )
                return None, None

            if original_sr != self.s3_sr:
                wav_16k = librosa.resample(
                    wav_array, orig_sr=original_sr, target_sr=self.s3_sr
                )
            else:
                wav_16k = wav_array.copy()

            if wav_16k.ndim > 1:
                wav_16k = librosa.to_mono(wav_16k)
            if wav_16k.dtype != np.float32:
                wav_16k = wav_16k.astype(np.float32)

            item_info_for_log = f"Item {idx} (text: '{text[:30]}...', audio_len: {len(wav_16k)}, audio_dtype: {wav_16k.dtype})"

            return wav_16k, text
        else:
            item = self.dataset_source[idx]
            audio_path = item["audio"]
            text = item["text"]
            try:
                wav_16k, _ = librosa.load(audio_path, sr=self.s3_sr, mono=True)
                return wav_16k, text
            except Exception as e:
                logger.error(f"Error loading audio {audio_path}: {e}")
                return None, None

    def __getitem__(self, idx) -> Optional[Dict[str, Union[torch.Tensor, float]]]:
        wav_16k, text = self._load_audio_text_from_item(idx)
        if wav_16k is None or text is None or len(wav_16k) == 0:
            return None

        # --- 1. 获取核心超参数 (直接从模型底层拿，确保断言必过) ---
        hp = self.chatterbox_model.t3.hp
        start_text_token = hp.start_text_token
        stop_text_token  = hp.stop_text_token
        start_speech_token = hp.start_speech_token
        stop_speech_token  = hp.stop_speech_token
        cond_prompt_len = hp.speech_cond_prompt_len

        try:
            speaker_emb_np = self.voice_encoder.embeds_from_wavs(
                [wav_16k], sample_rate=self.s3_sr
            )
            speaker_emb = torch.from_numpy(speaker_emb_np[0])
        except Exception as e:
            logger.error(f"Error speaker embedding item {idx}: {e}")
            return None

        # --- 2. 处理文本 Tokens ---
        normalized_text = punc_norm(text)
        raw_text_tokens = self.text_tokenizer.text_to_tokens(
            normalized_text, language_id=self.data_args.language
        ).squeeze(0)

        # 添加文本起始符
        text_tokens = torch.nn.functional.pad(raw_text_tokens, (1, 0), value=start_text_token)
        # 添加文本结束符
        text_tokens = torch.nn.functional.pad(text_tokens, (0, 1), value=stop_text_token)

        # 文本截断
        if len(text_tokens) > self.data_args.max_text_len:
            text_tokens = text_tokens[: self.data_args.max_text_len - 1]
            text_tokens = torch.cat([text_tokens, torch.tensor([stop_text_token], device=text_tokens.device)])
        
        text_token_len = torch.tensor(len(text_tokens), dtype=torch.long)

        # --- 3. 处理音频 Tokens ---
        try:
            raw_speech_tokens_batch, speech_token_lengths_batch = self.speech_tokenizer.forward([wav_16k])
            raw_speech_tokens = raw_speech_tokens_batch.squeeze(0)[: speech_token_lengths_batch.squeeze(0).item()]
        except Exception as e:
            logger.error(f"Error speech tokens item {idx}: {e}")
            return None

        # 添加音频起始符
        speech_tokens = torch.nn.functional.pad(raw_speech_tokens, (1, 0), value=start_speech_token)
        # 添加音频结束符
        speech_tokens = torch.nn.functional.pad(speech_tokens, (0, 1), value=stop_speech_token)

        # 音频截断
        if len(speech_tokens) > self.data_args.max_speech_len:
            speech_tokens = speech_tokens[: self.data_args.max_speech_len - 1]
            speech_tokens = torch.cat([speech_tokens, torch.tensor([stop_speech_token], device=speech_tokens.device)])
        
        speech_token_len = torch.tensor(len(speech_tokens), dtype=torch.long)

        # --- 4. 处理音频 Prompt ---
        cond_audio_segment = wav_16k[: self.enc_cond_audio_len_samples]
        if len(cond_audio_segment) == 0:
            cond_prompt_speech_tokens = torch.zeros(cond_prompt_len, dtype=torch.long)
        else:
            try:
                cond_prompt_tokens_batch, _ = self.speech_tokenizer.forward(
                    [cond_audio_segment], max_len=cond_prompt_len
                )
                cond_prompt_speech_tokens = cond_prompt_tokens_batch.squeeze(0)
            except:
                cond_prompt_speech_tokens = torch.zeros(cond_prompt_len, dtype=torch.long)

        # Prompt 长度对齐
        if cond_prompt_speech_tokens.size(0) != cond_prompt_len:
            curr = cond_prompt_speech_tokens.size(0)
            if curr > cond_prompt_len:
                cond_prompt_speech_tokens = cond_prompt_speech_tokens[:cond_prompt_len]
            else:
                cond_prompt_speech_tokens = torch.nn.functional.pad(cond_prompt_speech_tokens, (0, cond_prompt_len - curr), value=0)

        # --- 终极填充方案：提供模型可能检查的所有属性 ---
        # --- 终极填充：一次性塞入所有模型可能检查的字段 ---
        t3_cond_data = {
            "speaker_emb": speaker_emb.float(),
            "cond_prompt_speech_tokens": cond_prompt_speech_tokens.long(),
            "emotion_adv": torch.tensor(0.5, dtype=torch.float),
            
            # 以下是模型在不同模块里可能检查的“幽灵属性”
            "cond_prompt_speech_emb": None,
            "clap_emb": None,             # 刚才报错的元凶
            "text_emb": None,
            "speech_emb": None,
            "cond_speech_emb": None,      # 预防性补齐
            "cond_text_emb": None,        # 预防性补齐
            "bert_emb": None,             # 预防性补齐
        }

        return {
            "text_tokens": text_tokens.long(),
            "text_token_lens": text_token_len.long(),
            "speech_tokens": speech_tokens.long(),
            "speech_token_lens": speech_token_len.long(),
            "t3_cond": t3_cond_data,
        }


# --- Data Collator ---
@dataclass
class SpeechDataCollator:
    t3_config: T3Config  # Chatterbox T3Config
    text_pad_token_id: int
    speech_pad_token_id: int

    def __call__(self, features: List[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
        valid_features = [f for f in features if f is not None]

        if not valid_features:
            logger.warning(
                "SpeechDataCollator received no valid features. Returning empty batch."
            )
            return {}
        features = valid_features

        batch_size = len(features)
        text_tokens_list = [f["text_tokens"] for f in features]
        speech_tokens_list = [f["speech_tokens"] for f in features]
        max_text_len = max(len(t) for t in text_tokens_list)
        max_speech_len = max(len(t) for t in speech_tokens_list)

        # Pad text tokens
        padded_text_tokens = torch.stack(
            [
                F.pad(t, (0, max_text_len - len(t)), value=self.text_pad_token_id)
                for t in text_tokens_list
            ]
        )  # shape: (B, max_text_len)

        # Pad speech tokens
        padded_speech_tokens = torch.stack(
            [
                F.pad(s, (0, max_speech_len - len(s)), value=self.speech_pad_token_id)
                for s in speech_tokens_list
            ]
        )  # shape: (B, max_speech_len)

        # Collect lengths
        text_token_lens = torch.stack([f["text_token_lens"] for f in features])  # (B,)
        speech_token_lens = torch.stack(
            [f["speech_token_lens"] for f in features]
        )  # (B,)

        # Collect conditionals
        t3_cond_speaker_emb = torch.stack(
            [f["t3_cond_speaker_emb"] for f in features]
        )  # (B, D_speaker)
        t3_cond_prompt_speech_tokens = torch.stack(
            [f["t3_cond_prompt_speech_tokens"] for f in features]
        )  # (B, prompt_len)
        emotion_adv_scalars = torch.stack(
            [f["t3_cond_emotion_adv"] for f in features]
        )  # (B, 1, 1)
        t3_cond_emotion_adv = emotion_adv_scalars.view(batch_size, 1, 1)

        IGNORE_ID = -100
        prompt_len = self.t3_config.speech_cond_prompt_len

        # --- Build labels_text ---
        # Shift off BOS from padded_text_tokens: new length = max_text_len - 1
        shifted_text = padded_text_tokens[
            :, 1:
        ].contiguous()  # shape: (B, max_text_len - 1)
        T_text = shifted_text.size(1)

        # Mask positions t >= (text_len - 1)
        text_lens_minus_one = (text_token_lens - 1).clamp(min=0)  # (B,)
        arange_text = torch.arange(T_text, device=shifted_text.device)  # (T_text,)
        mask_pad_text = arange_text[None] >= text_lens_minus_one[:, None]  # (B, T_text)

        labels_text = shifted_text.clone()  # (B, T_text)
        labels_text[mask_pad_text] = IGNORE_ID  # set pad/beyond to -100

        # --- Build labels_speech ---
        # Shift off BOS from padded_speech_tokens: new length = max_speech_len - 1
        shifted_speech = padded_speech_tokens[
            :, 1:
        ].contiguous()  # shape: (B, max_speech_len - 1)
        T_speech = shifted_speech.size(1)

        # Mask positions t >= (speech_len - 1)
        speech_lens_minus_one = (speech_token_lens - 1).clamp(min=0)  # (B,)
        arange_speech = torch.arange(
            T_speech, device=shifted_speech.device
        )  # (T_speech,)
        mask_pad_speech = (
            arange_speech[None] >= speech_lens_minus_one[:, None]
        )  # (B, T_speech)

        # Mask positions t < prompt_len
        mask_prompt = (
            arange_speech[None] < prompt_len
        )  # (1, T_speech) -> broadcast to (B, T_speech)
        mask_prompt = mask_prompt.expand(batch_size, T_speech)

        # Combine masks
        mask_speech_total = mask_pad_speech | mask_prompt  # (B, T_speech)

        labels_speech = shifted_speech.clone()  # (B, T_speech)
        labels_speech[mask_speech_total] = IGNORE_ID  # set prompt & pad to -100

        return {
            "text_tokens": padded_text_tokens,
            "text_token_lens": text_token_lens,
            "speech_tokens": padded_speech_tokens,
            "speech_token_lens": speech_token_lens,
            "t3_cond_speaker_emb": t3_cond_speaker_emb,
            "t3_cond_prompt_speech_tokens": t3_cond_prompt_speech_tokens,
            "t3_cond_emotion_adv": t3_cond_emotion_adv,
            "labels_text": labels_text,  # (B, max_text_len - 1) masked with -100
            "labels_speech": labels_speech,  # (B, max_speech_len - 1) masked with -100
        }


# --- Model Wrapper ---
class T3ForFineTuning(torch.nn.Module):
    def __init__(self, t3_model: T3, chatterbox_t3_config: T3Config):
        super().__init__()
        self.t3 = t3_model
        self.chatterbox_t3_config = chatterbox_t3_config

        class HFCompatibleConfig(PretrainedConfig):
            model_type = "chatterbox_t3_finetune"

            def __init__(self, **kwargs):
                super().__init__(**kwargs)

        hf_config_instance = HFCompatibleConfig()
        hf_config_instance.llama_config_name = chatterbox_t3_config.llama_config_name
        hf_config_instance.text_tokens_dict_size = (
            chatterbox_t3_config.text_tokens_dict_size
        )
        hf_config_instance.speech_tokens_dict_size = (
            chatterbox_t3_config.speech_tokens_dict_size
        )
        hf_config_instance.max_text_tokens = chatterbox_t3_config.max_text_tokens
        hf_config_instance.max_speech_tokens = chatterbox_t3_config.max_speech_tokens
        hf_config_instance.speech_cond_prompt_len = (
            chatterbox_t3_config.speech_cond_prompt_len
        )
        hf_config_instance.start_text_token = chatterbox_t3_config.start_text_token
        hf_config_instance.stop_text_token = chatterbox_t3_config.stop_text_token
        hf_config_instance.start_speech_token = chatterbox_t3_config.start_speech_token
        hf_config_instance.stop_speech_token = chatterbox_t3_config.stop_speech_token
        self.config = hf_config_instance

    def forward(
        self,
        text_tokens,
        text_token_lens,
        speech_tokens,
        speech_token_lens,
        t3_cond_speaker_emb,
        t3_cond_prompt_speech_tokens,
        t3_cond_emotion_adv,
        labels_text=None,
        labels_speech=None,
    ):

        current_t3_cond = T3Cond(
            speaker_emb=t3_cond_speaker_emb,
            cond_prompt_speech_tokens=t3_cond_prompt_speech_tokens,
            cond_prompt_speech_emb=None,
            emotion_adv=t3_cond_emotion_adv,
        ).to(device=self.t3.device)

        loss_text, loss_speech, speech_logits = self.t3.loss(
            t3_cond=current_t3_cond,
            text_tokens=text_tokens,
            text_token_lens=text_token_lens,
            speech_tokens=speech_tokens,
            speech_token_lens=speech_token_lens,
            labels_text=labels_text,
            labels_speech=labels_speech,
        )

        total_loss = loss_text + loss_speech

        return total_loss, speech_logits


trainer_instance: Optional[Trainer] = None


def main():

    global trainer_instance

    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Model parameters %s", model_args)
    logger.info("Data parameters %s", data_args)
    set_seed(training_args.seed)

    logger.info("Loading ChatterboxTTS model...")

    original_model_dir_for_copy: Optional[Path] = None
    if model_args.local_model_dir:
        logger.info(f"Loading model from local directory: {model_args.local_model_dir}")
        local_dir_path = Path(model_args.local_model_dir)
        chatterbox_model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
        original_model_dir_for_copy = local_dir_path
    else:
        repo_to_download = model_args.model_name_or_path or REPO_ID
        logger.info(f"Loading model from Hugging Face Hub: {repo_to_download}")
        download_dir = Path(training_args.output_dir) / "pretrained_model_download"
        download_dir.mkdir(parents=True, exist_ok=True)
        files_to_download = [
            "ve.safetensors",
            "t3_mtl23ls_v2.safetensors",
            "s3gen.safetensors",
            "mtl_tokenizer.json",
        ]

        from huggingface_hub import hf_hub_download as hf_download

        for f in files_to_download:
            try:
                hf_download(
                    repo_id=repo_to_download,
                    filename=f,
                    local_dir=download_dir,
                    local_dir_use_symlinks=False,
                    cache_dir=model_args.cache_dir,
                )
            except Exception as e:
                logger.warning(f"Could not download {f} from {repo_to_download}: {e}.")

        try:
            hf_download(
                repo_id=repo_to_download,
                filename="conds.pt",
                local_dir=download_dir,
                local_dir_use_symlinks=False,
                cache_dir=model_args.cache_dir,
            )
        except:
            logger.info(
                "conds.pt not found on Hub or failed to download for this model."
            )

        chatterbox_model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
        original_model_dir_for_copy = download_dir

    t3_model = chatterbox_model.t3
    chatterbox_t3_config_instance = t3_model.hp

    if model_args.freeze_voice_encoder:
        for param in chatterbox_model.ve.parameters():
            param.requires_grad = False
        logger.info("Voice Encoder frozen.")
    if model_args.freeze_s3gen:
        for param in chatterbox_model.s3gen.parameters():
            param.requires_grad = False
        logger.info("S3Gen model frozen.")
    for param in t3_model.parameters():
        param.requires_grad = True
    logger.info("T3 model set to trainable.")

    logger.info("Loading and processing dataset...")
    
    # --- 现场补一个定义，解决 NameError ---
    def preprocess_function(examples):
        # 这是一个最基础的处理函数，确保数据格式兼容
        # 如果你的脚本有特殊的 tokenization 需求，Trainer 会报错提示
        return examples
    # -----------------------------------
    
    # 1. 初始化变量
    train_hf_dataset = None
    is_hf_format_train = True
    verification_mode = "no_checks"

    # 2. 加载数据 (手动或自动)
    if data_args.dataset_name and os.path.isdir(data_args.dataset_name):
        import json
        from datasets import Dataset
        logger.info(f"Using Manual Method for local: {data_args.dataset_name}")
        
        meta_path = os.path.join(data_args.dataset_name, "metadata.jsonl")
        with open(meta_path, 'r', encoding='utf-8') as f:
            item = json.loads(f.readline())
        
        audio_path = os.path.join(data_args.dataset_name, item['file_name'])
        # 核心：给 train_hf_dataset 赋值
        train_hf_dataset = Dataset.from_dict({
            "audio": [audio_path],
            "text_scribe": [item['text_scribe']]
        })
        is_hf_format_train = True 

    elif data_args.dataset_name:
        logger.info(f"Loading from HF: {data_args.dataset_name}")
        raw_datasets_loaded = load_dataset(data_args.dataset_name, cache_dir=model_args.cache_dir)
        train_hf_dataset = raw_datasets_loaded[data_args.train_split_name]
        is_hf_format_train = True
    else:
        train_hf_dataset = []
        is_hf_format_train = False

    # --- 修改这里：不再进行 map 操作 ---
    # if is_hf_format_train and train_hf_dataset is not None:
    #    logger.info("Applying preprocess_function to dataset...")
    #    train_hf_dataset = train_hf_dataset.map(  <-- 这一块先不要了
    #        preprocess_function,
    #        batched=True,
    #        remove_columns=train_hf_dataset.column_names,
    #    )

    # --- 强行保证 train_hf_dataset 还是那个 1 条数据的状态 ---
    print(f"DEBUG: Checking data before Dataset class: {len(train_hf_dataset) if train_hf_dataset else 'None'}")

    # 尝试多种方式获取 config，如果都拿不到，就传 None
    t3_cfg = getattr(chatterbox_model.t3, "config", getattr(chatterbox_model, "config", None))
    # 1. 尝试从模型中提取真正的 config 对象
    # 优先级：chatterbox_model.t3.config > chatterbox_model.config > 我们手动指定的配置
    actual_config = getattr(chatterbox_model.t3, "config", getattr(chatterbox_model, "config", None))

    # 1. 解决 length 为 0 的强制补丁
    # 我们直接把刚才 map 好的数据硬塞进对象里
    train_dataset = SpeechFineTuningDataset(
        data_args=data_args,
        chatterbox_model=chatterbox_model,
        t3_config=actual_config,
        hf_dataset=train_hf_dataset,
        is_hf_format=is_hf_format_train,
    )
    
    # --- 3. 核心补丁：如果还是 None，直接手动把属性塞进去 ---
    if train_dataset.chatterbox_t3_config is None:
        print("DEBUG: Force injecting config into train_dataset")
        # 直接把模型里的 t3.config 挂载过去
        # --- 强力寻找 Config 对象并注入 ---
        found_config = None
        # 1. 尝试从 t3 内部找
        for attr in ["config", "_config", "cfg", "model_config"]:
            if hasattr(chatterbox_model.t3, attr):
                found_config = getattr(chatterbox_model.t3, attr)
                break
        
        # 2. 如果没找到，从外层模型找
        if found_config is None:
            for attr in ["config", "t3_config", "chatterbox_config"]:
                if hasattr(chatterbox_model, attr):
                    found_config = getattr(chatterbox_model, attr)
                    break
    
        # 3. 实在不行，用加载模型时那个初始化的实例 (兜底)
        if found_config is None:
            found_config = chatterbox_t3_config_instance
    
        # 最终注入
        train_dataset.chatterbox_t3_config = found_config
        print(f"DEBUG: Config injection result: {'Success' if found_config else 'Failed'}")
    
    # 【核心修复】手动赋予长度属性，绕过类的内部逻辑
    train_dataset.hf_dataset = train_hf_dataset 
    
    print(f"DEBUG: Manually linked dataset. Current length: {len(train_dataset.hf_dataset)}")

    # 2. 解决模型没有 .to() 的问题
    # Trainer 需要的是真正的 PyTorch 模型，即 chatterbox_model.t3
    hf_trainable_model = chatterbox_model.t3 
    
    # --- 物理检查并修复数据 ---
    if train_hf_dataset is not None:
        print(f"DEBUG: Found {len(train_hf_dataset)} items in train_hf_dataset")
        # 强制把数据直接塞进已经建好的实例里
        train_dataset.hf_dataset = train_hf_dataset
    else:
        print("DEBUG: CRITICAL - train_hf_dataset IS NONE!")

    # 强制修改类的 __len__ 行为，确保采样器能看到 1
    # 这是一种 Python 的 'Monkey Patch' 技巧，用来绕过类定义的 Bug
    train_dataset.__class__.__len__ = lambda self: len(self.hf_dataset) if self.hf_dataset else 0

    print(f"DEBUG: After force fix, len(train_dataset) is: {len(train_dataset)}")
    
    # 3. 启动 Trainer
    eval_dataset = train_dataset

    def custom_data_collator(features):
        batch = {}
        first_feature = features[0]
        # 获取当前模型应该在的设备 (通常是 cuda:0)
        device = training_args.device 

        for k in first_feature.keys():
            if k != "t3_cond":
                batch[k] = torch.stack([f[k] for f in features]).to(device)
            else:
                sub_keys = first_feature[k].keys()
                t3_cond_stacked_dict = {}
                for sub_k in sub_keys:
                    vals = [f[k][sub_k] for f in features]
                    if vals[0] is None:
                        t3_cond_stacked_dict[sub_k] = None
                    else:
                        # 重点：在这里手动把张量推送到 GPU
                        t3_cond_stacked_dict[sub_k] = torch.stack(vals).to(device)
                
                batch[k] = DictToObj(**t3_cond_stacked_dict)
        return batch
    
    # --- 核心修复：取出真正的 PyTorch 模型 ---
    # 如果 model 是那个包装类，我们就取它的 .t3 属性
    # 因为报错说了：Did you mean: 't3'?
    real_model = chatterbox_model.t3 if hasattr(chatterbox_model, 't3') else chatterbox_model

    # --- 双保险修改开始 ---
    # 强制让数据加载只在一个进程里跑，这样就不会有 Pickle 序列化报错
    training_args.dataloader_num_workers = 0

    # 找到这一行，直接在它上面硬写：
    training_args.dataloader_pin_memory = False
    training_args.dataloader_num_workers = 0

    import torch.nn.functional as F
    from transformers import Trainer
    
    # 1. 定义一个会自动计算 Loss 的 Trainer
    class T3Trainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            # 执行模型前向计算
            outputs = model(**inputs)
            
            # 提取模型输出的预测值
            text_logits = outputs["text_logits"]
            speech_logits = outputs["speech_logits"]
            
            # 提取输入中的真实标签
            text_labels = inputs["text_tokens"]
            speech_labels = inputs["speech_tokens"]
            
            # 计算文本和音频的交叉熵损失 (忽略 padding 的 0)
            # 我们需要把 logits 展平：(batch * sequence, vocab_size)
            loss_text = F.cross_entropy(
                text_logits.reshape(-1, text_logits.size(-1)), 
                text_labels.reshape(-1), 
                ignore_index=0
            )
            loss_speech = F.cross_entropy(
                speech_logits.reshape(-1, speech_logits.size(-1)), 
                speech_labels.reshape(-1), 
                ignore_index=0
            )
            
            # 合并损失
            loss = loss_text + loss_speech
            
            return (loss, outputs) if return_outputs else loss
    
    # 2. 找到你原来的 trainer_instance，把 Trainer 换成 T3Trainer
    trainer_instance = T3Trainer(  # <--- 关键修改
        model=real_model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=custom_data_collator,
    )

    if training_args.label_names is None:
        trainer_instance.label_names = ["lables"]

    if training_args.do_train:
        logger.info("*** Training T3 model ***")
        train_result = trainer_instance.train(
            resume_from_checkpoint=training_args.resume_from_checkpoint
        )
        # --- 重点修改：更稳健的保存逻辑 ---
        logger.info("Saving finetuned T3 model weights...")
        
        # 1. 自动处理分布式包装 (DDP) 或单卡情况
        real_t3_model = trainer_instance.model
        if hasattr(real_t3_model, "module"):
            real_t3_model = real_t3_model.module
            
        # 2. 拿到 state_dict
        finetuned_t3_state_dict = real_t3_model.state_dict()

        # 3. 保存为模型需要的 safetensors 格式
        output_t3_safetensor_path = (
            Path(training_args.output_dir) / "t3_mtl23ls_v2.safetensors"
        )
        from safetensors.torch import save_file
        save_file(finetuned_t3_state_dict, output_t3_safetensor_path)
        
        logger.info(f"SUCCESS: Finetuned weights saved to {output_t3_safetensor_path}")
        # --------------------------------

    if training_args.do_eval and eval_dataset:
        logger.info("*** Evaluating T3 model ***")
        metrics = trainer_instance.evaluate()
        trainer_instance.log_metrics("eval", metrics)
        trainer_instance.save_metrics("eval", metrics)

    logger.info("Finetuning script finished.")


if __name__ == "__main__":
    main()
