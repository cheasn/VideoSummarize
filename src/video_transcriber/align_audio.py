import bisect
from typing import List, Dict
import json
import torch
from tqdm import tqdm

def align_audio_to_keyframes(
    timestamps: List[float], 
    transcription: List[dict], 
    window_sec: float = 0.5,
    batch_size: int = 1000
) -> List[str]:
    """音频文本对齐，支持批量处理和进度条"""
    starts = [seg["start"] for seg in transcription]
    aligned_texts = []

    # 使用 tqdm 显示进度，按批次处理时间戳
    for i in tqdm(range(0, len(timestamps), batch_size)):
        batch_timestamps = timestamps[i:i + batch_size]
        
        for ts in batch_timestamps:
            lower = max(ts - window_sec, 0.0)
            upper = ts + window_sec

            left = bisect.bisect_right(starts, upper) - 1
            right = bisect.bisect_left(starts, lower)

            matched_text = []
            for j in range(left, right - 1, -1):
                seg = transcription[j]
                if seg["start"] <= upper and seg["end"] >= lower:
                    matched_text.append(seg["text"])
            aligned_texts.append(" ".join(reversed(matched_text)) if matched_text else "无声")

    return aligned_texts
