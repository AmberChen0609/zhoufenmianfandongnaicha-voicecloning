import os
import json
import torch
import torchaudio
import torchaudio.transforms as T
import soundfile as sf  # <--- 新加这一行

# ================= 需要你修改的部分 =================
INPUT_AUDIO_FILE = "15sHKEn.wav"  # 换成你传到服务器上的音频名字
DURATION_SEC = 18                     # 只截取前 10 秒
TRANSCRIPT = "and then you have to read the problem statement, and then try to develop some solution to address, the problem stabilized by the university staff, now we're talking about young kids like eight years old, nine years old, ten years old" # 把你听出来的这10秒台词填在这里
# ====================================================

OUTPUT_DIR = "hk_dataset"
OUTPUT_AUDIO = "hk_test_001.wav"
TARGET_SR = 24000

def main():
    print("开始处理音频...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 读取原始音频 (使用 soundfile 绕过 torchcodec 缺失的问题)
    data, sr = sf.read(INPUT_AUDIO_FILE)
    waveform = torch.from_numpy(data).float()
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.t()
    
    # 2. 截取前 10 秒
    num_frames = int(sr * DURATION_SEC)
    waveform = waveform[:, :num_frames]
    
    # 3. 转为单声道 (如果原来是立体声双声道)
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
        
    # 4. 降采样到 24000Hz
    if sr != TARGET_SR:
        resampler = T.Resample(orig_freq=sr, new_freq=TARGET_SR)
        waveform = resampler(waveform)
        
    # 5. 保存处理后的 10秒 24kHz 音频
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_AUDIO)
    # 将 PyTorch Tensor 转换回 NumPy 数组，并使用 soundfile 保存
    audio_numpy = waveform.squeeze().numpy()
    sf.write(out_path, audio_numpy, TARGET_SR)
    print(f"音频已保存至: {out_path} (采样率: {TARGET_SR}Hz)")
    
    # 6. 生成 metadata.jsonl 数据集信息 (finetune代码需要这个来匹配文本)
    # 注意：根据 README，列名必须叫 text_scribe
    metadata = {
        "file_name": OUTPUT_AUDIO,
        "text_scribe": TRANSCRIPT
    }
    
    with open(os.path.join(OUTPUT_DIR, "metadata.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(metadata) + "\n")
        
    print(f"数据准备完成！已在 {OUTPUT_DIR} 目录下生成测试集。")

if __name__ == "__main__":
    main()