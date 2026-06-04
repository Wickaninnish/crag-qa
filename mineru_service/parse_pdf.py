"""
PDF 解析模块 - 使用 MinerU2.5 进行 PDF OCR + 布局识别

功能:
1. 将 PDF 每页转为图片
2. 调用 MinerU2.5 进行 OCR + 布局识别（支持本地直接推理或 API 调用）
3. 解析返回的 Markdown，按标题层级切分
4. 输出结构化数据
"""
import json
import os
import re
import base64
import platform
from pathlib import Path
from typing import List, Dict, Optional

from pdf2image import convert_from_path

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MINERU_API_BASE, MINERU_MODEL, USE_MODELSCOPE

# 全局模型缓存（避免重复加载）
_mineru_model = None
_mineru_tokenizer = None
_mineru_processor = None


def pdf_to_images(pdf_path: str, dpi: int = 200) -> List:
    """将 PDF 转为图片列表"""
    print(f"正在将 PDF 转为图片: {pdf_path}")
    images = convert_from_path(pdf_path, dpi=dpi)
    print(f"共 {len(images)} 页")
    return images


def image_to_base64(image) -> str:
    """将 PIL Image 转为 base64 字符串"""
    import io
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _load_mineru_model():
    """延迟加载 MinerU2.5 模型到 GPU（仅加载一次）
    
    MinerU2.5 基于 Qwen2VL 架构，需要使用对应的模型类。
    支持从 ModelScope（国内快）或 HuggingFace 下载。
    """
    global _mineru_model, _mineru_tokenizer, _mineru_processor
    if _mineru_model is not None:
        return _mineru_model, _mineru_tokenizer, _mineru_processor

    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor

    model_name = MINERU_MODEL

    # 使用 ModelScope 下载（国内镜像，速度快）
    if USE_MODELSCOPE:
        try:
            from modelscope import snapshot_download
            print(f"正在从 ModelScope 下载模型: {model_name}")
            model_dir = snapshot_download(model_name)
            model_name = model_dir  # 使用本地路径
            print(f"模型已下载到: {model_dir}")
        except ImportError:
            print("[WARN] modelscope 未安装，回退到 HuggingFace 下载")
            print("       安装命令: pip install modelscope")
        except Exception as e:
            print(f"[WARN] ModelScope 下载失败: {e}，回退到 HuggingFace")
    else:
        print(f"正在从 HuggingFace 加载模型: {model_name}")

    print("首次加载需要下载模型（约2.5GB），请耐心等待...")

    _mineru_processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    _mineru_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    _mineru_model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    _mineru_model.eval()
    print("MinerU2.5 模型加载完成！")
    return _mineru_model, _mineru_tokenizer, _mineru_processor


def _check_api_available() -> bool:
    """检查 MinerU API 服务是否可用"""
    try:
        import urllib.request
        url = MINERU_API_BASE.rstrip('/') + '/models'
        req = urllib.request.Request(url, method='GET')
        urllib.request.urlopen(req, timeout=2)
        return True
    except Exception:
        return False


def call_mineru_api(image_base64: str) -> str:
    """调用 MinerU2.5 进行 OCR 和布局识别
    
    优先尝试 API 调用；如果 API 不可用（Windows 未启动服务），
    则直接本地加载模型推理。
    """
    # 尝试 API 方式
    if _check_api_available():
        return _call_via_api(image_base64)
    else:
        print("[INFO] MinerU API 服务不可用，使用本地 transformers 推理")
        return _call_via_local(image_base64)


def _call_via_api(image_base64: str) -> str:
    """通过 OpenAI 兼容 API 调用"""
    from openai import OpenAI
    client = OpenAI(
        api_key="EMPTY",
        base_url=MINERU_API_BASE,
    )

    response = client.chat.completions.create(
        model=MINERU_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        },
                    },
                    {
                        "type": "text",
                        "text": "请将该页面的内容转换为 Markdown 格式，保留标题层级结构。"
                    },
                ],
            }
        ],
        max_tokens=4096,
        temperature=0.0,
    )

    return response.choices[0].message.content


def _call_via_local(image_base64: str) -> str:
    """本地直接推理（Windows 兼容，无需启动服务）
    
    使用 Qwen2VL 的标准推理方式处理图片。
    """
    import torch
    from PIL import Image
    import io
    from qwen_vl_utils import process_vision_info

    model, tokenizer, processor = _load_mineru_model()

    # 解码 base64 图片
    image_data = base64.b64decode(image_base64)
    image = Image.open(io.BytesIO(image_data)).convert("RGB")

    # 构造 Qwen2VL 格式的消息
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "请将该页面的内容转换为 Markdown 格式，保留标题层级结构。"},
            ],
        }
    ]

    # 使用 processor 处理输入
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=4096,
        )

    # 解码生成内容（去掉输入部分）
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0]


def parse_markdown_by_headings(markdown_text: str, source_file: str = "", page_no: int = 0) -> List[Dict]:
    """
    按标题层级切分 Markdown 文本

    策略:
    - 按 #, ##, ### 等标题进行切分
    - 每个 chunk 保留其完整标题路径作为上下文
    - 如果一个段落没有标题，归入最近的上级标题
    """
    lines = markdown_text.split("\n")
    chunks = []
    current_headings = {}  # {level: title}
    current_content = []
    current_level = 0

    for line in lines:
        heading_match = re.match(r'^(#{1,6})\s+(.+)$', line)

        if heading_match:
            # 保存当前累积的内容
            if current_content:
                heading_path = _build_heading_path(current_headings, current_level)
                content_text = "\n".join(current_content).strip()
                if content_text:
                    chunks.append({
                        "heading_level": current_level,
                        "title": heading_path,
                        "content": content_text,
                        "source_file": source_file,
                        "page_no": page_no,
                    })
                current_content = []

            # 更新标题层级
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            current_level = level
            current_headings[level] = title

            # 清除更低层级的标题
            for l in list(current_headings.keys()):
                if l > level:
                    del current_headings[l]
        else:
            current_content.append(line)

    # 处理最后一段内容
    if current_content:
        heading_path = _build_heading_path(current_headings, current_level)
        content_text = "\n".join(current_content).strip()
        if content_text:
            chunks.append({
                "heading_level": current_level,
                "title": heading_path,
                "content": content_text,
                "source_file": source_file,
                "page_no": page_no,
            })

    return chunks


def _build_heading_path(headings: Dict[int, str], current_level: int) -> str:
    """构建完整的标题路径，如 '1. 总则 > 1.1 适用范围 > 1.1.1 具体内容'"""
    path_parts = []
    for level in sorted(headings.keys()):
        if level <= current_level:
            path_parts.append(headings[level])
    return " > ".join(path_parts) if path_parts else "未分类"


def parse_pdf(pdf_path: str, output_dir: Optional[str] = None) -> List[Dict]:
    """
    完整的 PDF 解析流程

    Args:
        pdf_path: PDF 文件路径
        output_dir: 解析结果输出目录

    Returns:
        结构化的 chunk 列表
    """
    pdf_name = Path(pdf_path).stem
    all_chunks = []

    # 1. PDF 转图片
    images = pdf_to_images(pdf_path)

    # 2. 逐页调用 MinerU2.5 API
    for page_idx, image in enumerate(images):
        page_no = page_idx + 1
        print(f"  解析第 {page_no}/{len(images)} 页...")

        image_b64 = image_to_base64(image)
        markdown_text = call_mineru_api(image_b64)

        # 3. 按标题切分
        page_chunks = parse_markdown_by_headings(
            markdown_text,
            source_file=pdf_name,
            page_no=page_no,
        )
        all_chunks.extend(page_chunks)

    print(f"解析完成，共得到 {len(all_chunks)} 个文本块")

    # 4. 保存解析结果
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{pdf_name}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        print(f"解析结果已保存至: {output_path}")

    return all_chunks


def parse_all_pdfs(pdf_dir: str, output_dir: str) -> List[Dict]:
    """批量解析目录下所有 PDF"""
    all_chunks = []
    pdf_files = list(Path(pdf_dir).glob("*.pdf"))

    if not pdf_files:
        print(f"警告: 目录 {pdf_dir} 下没有找到 PDF 文件")
        return []

    for pdf_file in pdf_files:
        print(f"\n{'='*60}")
        print(f"正在解析: {pdf_file.name}")
        print(f"{'='*60}")
        chunks = parse_pdf(str(pdf_file), output_dir)
        all_chunks.extend(chunks)

    print(f"\n全部解析完成，共 {len(pdf_files)} 个文件，{len(all_chunks)} 个文本块")
    return all_chunks


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import RAW_PDFS_DIR, PARSED_DIR

    parse_all_pdfs(RAW_PDFS_DIR, PARSED_DIR)
