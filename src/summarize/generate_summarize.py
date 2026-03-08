from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List
import json
import re
import torch
import re

def clean_transcription(text):
    """清洗语音转录文本"""
    # 移除置信度声明等元数据
    cleaned = re.sub(r'检测语言:.*?\n\n', '', text, flags=re.DOTALL)
    # 合并分割的小句
    return re.sub(r'\n+', ' ', cleaned).strip()

def read_txt_file(file_path):
    """读取并清洗文本"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_text = f.read()
            return clean_transcription(raw_text)
    except FileNotFoundError:
        print(f"❌ 文件 {file_path} 不存在")
        exit(1)

def initialize_summarizer(model_dir):
    """初始化摘要生成器组件[2,6](@ref)

    Args:
        model_dir (str): 预训练模型路径

    Returns:
        tuple: (tokenizer, model, eos_token_id)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).eval()

    return tokenizer, model, tokenizer.eos_token_id

def generate_zh_summary(
    model,  # 模型参数在前
    tokenizer,
    text,  # 文本参数
    eos_token_id,
    max_length=1024,
    top_p=0.9,
    temperature=0.3,
    repetition_penalty=1.2
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    messages = [{
        "role": "system",
        "content": "你是一个专业文本摘要生成器，请用中文生成简洁的要点式摘要"
    }, {
        "role": "user",
        "content": f"请总结以下文本：\n{text}"
    }]

    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = tokenizer([formatted_text], return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_length,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=eos_token_id,
            use_cache=True,
            do_sample=True,
        )

    response = tokenizer.decode(
        generated_ids[0][len(model_inputs.input_ids[0]):],
        skip_special_tokens=True
    )

    torch.cuda.empty_cache()
    return response.split("</think>")[-1].split("</s>")[0].strip()

def generate_and_save_descriptions(
    labels: List[List[str]], 
    texts: List[str], 
    output_path: str = "descriptions.json",
    chunk_size: int = 50
) -> None:
    """
    生成描述文本并保存为JSON文件（支持分块）
    :param labels: 视觉标签列表（每个元素为列表，如[["cat", "dog"], ["car", "road"]]）
    :param texts: 对齐后的音频文本列表（每个元素为字符串）
    :param output_path: 输出文件路径
    :param chunk_size: 分块大小（每块包含的描述数量）
    """
    # 生成完整描述列表
    descriptions = [
        {"frame_id": i, "text": f"画面内容: {', '.join(lbl)} | 音频描述: '{txt}'"}
        for i, (lbl, txt) in enumerate(zip(labels, texts))
    ]

    # 分块保存（避免单个文件过大）
    for chunk_idx in range(0, len(descriptions), chunk_size):
        chunk = descriptions[chunk_idx : chunk_idx + chunk_size]
        chunk_path = output_path.replace(".json", f"_chunk{chunk_idx//chunk_size}.json")
        with open(chunk_path, "w", encoding="utf-8") as f:
            json.dump(chunk, f, ensure_ascii=False, indent=2)
        print(f"描述块已保存至: {chunk_path}")

def generate_summary_from_chunks(
    chunk_paths: List[str],
    model_name: str = "models/deepseek-r1-distill-qwen-1.5b",
    max_chunk_length: int = 1024
) -> str:
    """
    改进版视频摘要生成函数
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        device_map="auto",
        load_in_8bit=True,
        pad_token_id=tokenizer.eos_token_id
    )
    structured_prompt = """请根据以下内容生成摘要标题、主要人物、背景信息、场景描述、主要描述、主要动作或事件：
    要求：
    1. 采用学术论文式段落结构，禁用分点符号
    2. 保持专业术语准确性（如"lab coat"译为实验服）
    3. 基于以下素材：
    {content}
    """
    full_summary = []
    for path in chunk_paths:
        with open(path, "r", encoding="utf-8") as f:
            chunk = json.load(f)
            chunk_text = " ".join([d["text"] for d in chunk])
        # 生成结构化提示
        prompt = structured_prompt.format(content=chunk_text[:2000])  # 限制上下文长度
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=max_chunk_length,
            truncation=True
        ).to("cuda")
        # 增加生成长度并添加重复惩罚
        outputs = model.generate(
            **inputs,
            max_new_tokens=1200,
            no_repeat_ngram_size=5,
            repetition_penalty=1.2,
            temperature=0.5,# 降低温度以减少随机性,original:0.9
            do_sample=True,
        )
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 后处理：删除提示文本和多余空行
        summary = re.sub(r"\n+", "\n", summary).strip()
        full_summary.append(summary)
        print(f"已处理分块: {path} (长度:{len(summary)}字符)")
    # 合并后处理：去除重复内容
    final_summary = "\n\n".join(full_summary)
    final_summary = final_summary.split("</think>")[-1].split("</s>")[0].strip()
    return final_summary
