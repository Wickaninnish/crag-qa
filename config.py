"""
CRAG 知识库问答系统 - 配置文件
"""
import os

# ============ DeepSeek API 配置 ============
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"  # DeepSeek-v4-pro

# ============ MinerU2.5 vLLM 服务配置 ============
MINERU_API_BASE = "http://localhost:8000/v1"
MINERU_MODEL = "opendatalab/MinerU2.5-2509-1.2B"
MINERU_MAX_MODEL_LEN = 8192

# ============ 模型下载源配置 ============
# 设为 True 使用 ModelScope 镜像（国内快），False 用 HuggingFace
USE_MODELSCOPE = os.getenv("USE_MODELSCOPE", "True").lower() in ("true", "1", "yes")

# ============ Embedding 模型配置 ============
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DEVICE = "cuda"  # RTX 3080 10GB

# ============ ChromaDB 配置 ============
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base", "chroma_db")
CHROMA_COLLECTION_NAME = "railway_standards"

# ============ 检索配置 ============
RETRIEVAL_TOP_K = 5

# ============ CRAG 阈值配置 ============
UPPER_THRESHOLD = 0.5   # 高于此值判定为 CORRECT
LOWER_THRESHOLD = -0.5  # 低于此值判定为 INCORRECT

# ============ Web 搜索配置 ============
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# ============ 知识库路径配置 ============
RAW_PDFS_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base", "raw_pdfs")
PARSED_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base", "parsed")
