import os
import cv2
import torch
import GPUtil
import numpy as np
from tqdm import tqdm
from typing import List, Tuple
from transformers import AutoImageProcessor, AutoModelForImageClassification

class DeepKeyframeExtractor:
    def __init__(self, model_path="models/vit-base-patch16-224", device="cuda", batch_size=8):
        """
        初始化关键帧提取器（支持批量处理）
        :param model_path: 本地或Hugging Face模型路径
        :param device: 计算设备（cuda/cpu）
        :param batch_size: 批量处理大小（GPU显存充足时可增大）
        """
        self.device = device
        self.batch_size = batch_size
        self.processor = AutoImageProcessor.from_pretrained(model_path, use_fast=True)
        self.model = AutoModelForImageClassification.from_pretrained(model_path).to(device).eval()

    def _get_cache_path(self, video_path: str) -> str:
        """生成缓存文件路径"""
        base_name = os.path.splitext(video_path)[0]
        return f"{base_name}_kf_features.pt"

    def _batch_get_importance(self, frames: List[np.ndarray]) -> List[float]:
        """
        批量计算帧重要性（性能提升关键）
        :param frames: BGR帧列表
        :return: 重要性分数列表
        """
        # 转换为RGB并预处理
        rgb_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
        inputs = self.processor(
            images=rgb_frames,
            return_tensors="pt",
            do_resize=True,
            size=224,
            do_center_crop=True,
            crop_size=224
        ).to(self.device)

        # 批量推理
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            features = outputs.hidden_states[-1][:, 0, :]  # 取CLS Token
            variances = torch.var(features, dim=1).cpu().numpy()

        return variances.tolist()

    def extract_keyframes(
        self, 
        video_path: str, 
        min_interval: float = 2.0,
        percentile: float = 80.0,
        force_reprocess: bool = False
    ) -> dict:
        """
        优化后的关键帧提取方法
        """
        cache_path = self._get_cache_path(video_path)
        if not force_reprocess and os.path.exists(cache_path):
            print(f"加载缓存文件: {cache_path}")
            return torch.load(cache_path)

        # 视频元数据获取
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0

        # 进度条初始化
        pbar = tqdm(
            total=total_frames,
            desc="初始化视频处理",
            unit="帧",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        )

        # 批量处理缓冲区
        frame_buffer = []
        all_timestamps = []
        all_importances = []
        all_frames = []

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    # 处理最后一批数据
                    if frame_buffer:
                        batch_importance = self._batch_get_importance(frame_buffer)
                        all_importances.extend(batch_importance)
                    break

                current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                frame_buffer.append(frame)
                all_timestamps.append(current_time)
                all_frames.append(frame)

                # 达到批量大小时进行推理
                if len(frame_buffer) >= self.batch_size:
                    batch_importance = self._batch_get_importance(frame_buffer)
                    all_importances.extend(batch_importance)
                    frame_buffer.clear()

                    # 更新进度条（每批次更新一次）
                    gpu = GPUtil.getGPUs()[0] if torch.cuda.is_available() else None
                    mem_info = f"GPU: {gpu.memoryUsed:.1f}MB" if gpu else ""
                    pbar.set_description(
                        f"关键帧分析 [批次x{self.batch_size} {mem_info}]"
                    )
                    pbar.update(self.batch_size)

        finally:
            cap.release()
            pbar.close()

        # 后处理进度条
        with tqdm(
            total=3, 
            desc="后处理", 
            bar_format="{l_bar}{bar}| 阶段:{postfix[0]}", 
            postfix=["动态阈值"]
        ) as stage_pbar:
            # 动态阈值筛选
            threshold = np.percentile(all_importances, percentile)
            key_indices = [i for i, imp in enumerate(all_importances) if imp >= threshold]
            stage_pbar.postfix[0] = f"时间过滤 ({len(key_indices)}候选)"
            stage_pbar.update(1)

            # 时间间隔过滤
            final_timestamps = []
            final_importances = []
            final_frames = []
            last_time = -min_interval
            for idx in key_indices:
                ts = all_timestamps[idx]
                if ts - last_time >= min_interval:
                    final_timestamps.append(ts)
                    final_importances.append(all_importances[idx])
                    final_frames.append(all_frames[idx])
                    last_time = ts
            stage_pbar.postfix[0] = f"保存结果 ({len(final_timestamps)}关键帧)"
            stage_pbar.update(1)

            # 保存数据
            data_to_save = {
                "timestamps": final_timestamps,
                "importances": final_importances,
                "frames": [frame.tolist() for frame in final_frames],
                "model": self.model.config.name_or_path
            }
            torch.save(data_to_save, cache_path)
            stage_pbar.update(1)

        print(f"\n关键帧数据已保存至: {cache_path}")
        return data_to_save

    def release(self):
        """释放显存资源"""
        del self.model
        torch.cuda.empty_cache()

class DeepKeyframeExtractorold:
    def __init__(self, model_path="models/vit-base-patch16-224", device="cuda"):
        """
        初始化关键帧提取器
        :param model_path: 本地或Hugging Face模型路径
        :param device: 计算设备（cuda/cpu）
        """
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_path,use_fast=True)
        self.model = AutoModelForImageClassification.from_pretrained(model_path).to(device).eval()

    def _get_cache_path(self, video_path: str) -> str:
        """生成缓存文件路径，例如 input.mp4 -> input_kf_features.pt"""
        base_name = os.path.splitext(video_path)[0]
        return f"{base_name}_kf_features.pt"

    def _get_frame_importance(self, frame: np.ndarray) -> float:
        """
        基于特征方差计算帧重要性（替代分类概率）
        :param frame: BGR格式的OpenCV帧
        :return: 重要性分数（方差越大分数越高）
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(
            images=rgb_frame,
            return_tensors="pt",
            do_resize=True,
            size=224,          # 缩放短边至256
            do_center_crop=True,
            crop_size=224      # 中心裁剪至224x224
        ).to(self.device)

        # 提取最后一层CLS Token的特征方差
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            features = outputs.hidden_states[-1][:, 0, :]  # 取CLS Token
            importance = torch.var(features).item()        # 计算方差

        return importance

    def extract_keyframes(
        self,
        video_path: str,
        min_interval: float = 2.0,
        percentile: float = 80.0,
        force_reprocess: bool = False
    ) -> dict:
        """
        提取关键帧并保存为.pt文件
        :param video_path: 视频路径
        :param min_interval: 最小时间间隔（秒）
        :param percentile: 动态阈值百分位（例如80表示取前20%高方差帧）
        :return: {"timestamps": List[float], "importances": List[float]}
        """
        cache_path = self._get_cache_path(video_path)

        # 检查缓存是否存在
        if not force_reprocess and os.path.exists(cache_path):
            print(f"加载缓存文件: {cache_path}")
            return torch.load(cache_path)

        # 处理视频
        cap = cv2.VideoCapture(video_path)
        all_timestamps = []
        all_importances = []
        all_frames = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000  # 当前时间（秒）
            importance = self._get_frame_importance(frame)

            all_timestamps.append(current_time)
            all_importances.append(importance)
            all_frames.append(frame)
            frame_count += 1

            print(f"处理进度: {frame_count}帧 | 时间: {current_time:.1f}s | 重要性: {importance:.4f}", end="\r")
            torch.cuda.empty_cache()

        cap.release()

        # 动态阈值筛选（例如取前20%高方差帧）
        threshold = np.percentile(all_importances, percentile)
        key_indices = [i for i, imp in enumerate(all_importances) if imp >= threshold]

        # 按时间间隔过滤
        final_timestamps = []
        final_importances = []
        final_frames = []
        last_time = -min_interval
        for idx in key_indices:
            ts = all_timestamps[idx]
            if ts - last_time >= min_interval:
                final_timestamps.append(ts)
                final_importances.append(all_importances[idx])
                final_frames.append(all_frames[idx])
                last_time = ts

        # 保存到.pt文件
        data_to_save = {
            "timestamps": final_timestamps,
            "importances": final_importances,
            "frames":[frame.tolist() for frame in final_frames],
            "model": self.model.config.name_or_path
        }
        torch.save(data_to_save, cache_path)
        print(f"\n关键帧数据已保存至: {cache_path}")
        return data_to_save

    def release(self):
        """释放显存资源"""
        del self.model
        torch.cuda.empty_cache()