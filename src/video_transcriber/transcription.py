from faster_whisper import WhisperModel
import json
import torch
import json
import librosa
from tqdm import tqdm
from faster_whisper import WhisperModel
from moviepy import VideoFileClip

def transcribe_for_MobileNetV3_and_ViT(audio_path,output_json_path):
    model = WhisperModel("models/faster-whisper-medium", device="cuda", compute_type="float16")
    segments, _ = model.transcribe(audio_path, beam_size=5)
    transcription = [{"start": seg.start, "end": seg.end, "text": seg.text} for seg in segments]
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(transcription, f, ensure_ascii=False, indent=4)
    print(f"转录结果已保存至: {output_json_path}")
    return transcription

def transcribe_audio(audio_path, output_json_path):
    duration = librosa.get_duration(path=audio_path)
    model = WhisperModel("models/faster-whisper-medium", device="cuda", compute_type="float16")
    segments, _ = model.transcribe(audio_path, beam_size=5)

    transcription = []
    with tqdm(total=duration, unit="秒", desc="转录进度", 
             bar_format="{l_bar}{bar}| {n:.1f}/{total_fmt} [{remaining}剩余]") as pbar:
        last_progress = 0
        for seg in segments:
            current_progress = seg.end
            pbar.update(current_progress - last_progress)
            last_progress = current_progress
            transcription.append({"start": seg.start, "end": seg.end, "text": seg.text})
        
        if last_progress < duration:
            pbar.update(duration - last_progress)
    
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(transcription, f, ensure_ascii=False, indent=4)
    print(f"转录结果已保存至: {output_json_path}")