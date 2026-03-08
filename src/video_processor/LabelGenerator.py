import torch
import numpy as np
from torchvision import models, transforms
from PIL import Image
import cv2
from typing import List
from tqdm import tqdm

class VisualLabelGenerator:
    def __init__(self, model_name="mobilenet_v3", device="cuda"):
        self.device = device
        self.model = self._load_model(model_name)
        self.labels = self._load_imagenet_labels()
        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load_model(self, model_name):
        if model_name == "mobilenet_v3":
            model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        return model.eval().to(self.device)

    def _load_imagenet_labels(self):
        with open("imagenet_classes.txt", "r") as f:
            return [line.strip() for line in f.readlines()]

    def get_labels_batch(self, frames: List[np.ndarray], top_k: int = 3) -> List[List[str]]:
        processed_frames = []
        for frame in frames:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb_frame, (256, 256))
            cropped = resized[16:240, 16:240]
            processed_frames.append(Image.fromarray(cropped))

        input_tensors = [self.preprocess(img) for img in processed_frames]
        input_batch = torch.stack(input_tensors).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_batch)
            probs = torch.nn.functional.softmax(outputs, dim=1)

        top_probs, top_indices = torch.topk(probs, top_k, dim=1)
        labels_batch = [[self.labels[idx] for idx in indices] for indices in top_indices]
        return labels_batch

def add_visual_labels(kf_data_path: str, output_path: str):
    data = torch.load(kf_data_path)
    frames = [np.array(frame, dtype=np.uint8) for frame in data["frames"]]

    label_generator = VisualLabelGenerator(device="cuda")
    batch_size = 32
    labels = []
    for i in tqdm(range(0, len(frames), batch_size)):
        batch_frames = frames[i:i + batch_size]
        batch_labels = label_generator.get_labels_batch(batch_frames)
        labels.extend(batch_labels)

    data["labels"] = labels
    torch.save(data, output_path)
    print(f"视觉标签已保存至: {output_path}")