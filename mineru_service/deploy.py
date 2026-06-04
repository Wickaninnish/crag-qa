"""
MinerU2.5 部署脚本

提供两种部署方式:
1. vLLM 方式 (仅 Linux): 高性能 OpenAI 兼容 API
2. Transformers 方式 (Windows/Linux 通用): 本地 Flask API 兼容 OpenAI 格式

显卡: RTX 3080 10GB

启动方式:
    python deploy.py                  # 自动检测，Windows 用 transformers
    python deploy.py --backend vllm   # 强制使用 vllm (仅Linux)
    python deploy.py --backend transformers  # 使用 transformers
"""
import argparse
import subprocess
import sys
import platform


def start_vllm_service():
    """启动 vLLM 服务 (仅 Linux)"""
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", "opendatalab/MinerU2.5-2509-1.2B",
        "--dtype", "auto",
        "--max-model-len", "8192",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--gpu-memory-utilization", "0.85",
    ]

    print("=" * 60)
    print("正在启动 MinerU2.5-2509-1.2B vLLM 服务...")
    print(f"模型: opendatalab/MinerU2.5-2509-1.2B")
    print(f"端口: 8000")
    print(f"显存利用率: 85% (RTX 3080 10GB)")
    print("=" * 60)
    print("\n首次启动会自动下载模型（约2.5GB），请耐心等待...\n")

    try:
        process = subprocess.Popen(cmd)
        process.wait()
    except KeyboardInterrupt:
        print("\n服务已停止")
        process.terminate()
    except FileNotFoundError:
        print("错误: 未找到 vllm，请先安装: pip install vllm")
        sys.exit(1)


def start_transformers_service():
    """启动 Transformers 本地服务 (Windows 兼容)"""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from http.server import HTTPServer, BaseHTTPRequestHandler
        import json
    except ImportError as e:
        print(f"错误: 缺少依赖 - {e}")
        print("请安装: pip install torch transformers accelerate")
        sys.exit(1)

    model_name = "opendatalab/MinerU2.5-2509-1.2B"
    print("=" * 60)
    print(f"正在启动 MinerU2.5 Transformers 服务 (Windows 兼容)...")
    print(f"模型: {model_name}")
    print(f"端口: 8000")
    print(f"设备: CUDA (RTX 3080 10GB)")
    print("=" * 60)
    print("\n首次启动会自动下载模型（约2.5GB），请耐心等待...\n")

    # 加载模型
    print("正在加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print("正在加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print("模型加载完成！\n")

    class OpenAICompatHandler(BaseHTTPRequestHandler):
        """OpenAI 兼容 API Handler"""

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                content_length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(content_length))

                messages = body.get("messages", [])
                max_tokens = body.get("max_tokens", 4096)

                # 构造 prompt
                prompt_parts = []
                for msg in messages:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        # 处理多模态消息（图片+文本）
                        text_parts = [c["text"] for c in content if c.get("type") == "text"]
                        content = "\n".join(text_parts)
                    prompt_parts.append(f"{role}: {content}")
                prompt = "\n".join(prompt_parts)

                # 生成
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=False,
                    )
                generated = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )

                # OpenAI 格式响应
                response = {
                    "id": "chatcmpl-mineru",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": generated},
                        "finish_reason": "stop",
                    }],
                }

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            print(f"[MinerU API] {args[0]}")

    server = HTTPServer(("0.0.0.0", 8000), OpenAICompatHandler)
    print("MinerU2.5 API 服务已启动: http://localhost:8000/v1/chat/completions")
    print("按 Ctrl+C 停止服务\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
        server.shutdown()


def main():
    parser = argparse.ArgumentParser(description="MinerU2.5 模型部署")
    parser.add_argument(
        "--backend",
        choices=["vllm", "transformers", "auto"],
        default="auto",
        help="部署后端 (默认: auto, Windows 自动选择 transformers)",
    )
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        if platform.system() == "Windows":
            backend = "transformers"
            print("[INFO] Windows 系统，自动选择 transformers 后端")
        else:
            backend = "vllm"
            print("[INFO] Linux/macOS 系统，自动选择 vllm 后端")

    if backend == "vllm":
        start_vllm_service()
    else:
        start_transformers_service()


if __name__ == "__main__":
    main()
