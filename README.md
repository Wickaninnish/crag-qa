# CRAG 知识库问答系统

基于 **Corrective Retrieval Augmented Generation (CRAG)** 论文实现的通用知识库问答系统。系统集成了 PDF 智能解析、向量检索、检索质量评估与纠正、Web 搜索增强等能力，并提供与普通 RAG 的对比评估框架。支持任意领域的 PDF 文档作为知识源。

## 系统架构

```
用户查询 → 向量检索(bge-m3 + ChromaDB) → 文档相关性评估(DeepSeek LLM)
                                                    │
                              ┌──────────────────────┼──────────────────────┐
                              ▼                      ▼                      ▼
                         [CORRECT]             [AMBIGUOUS]            [INCORRECT]
                       知识精炼(内部)       内部精炼 + Web搜索       Web搜索(外部)
                              │                      │                      │
                              └──────────────────────┼──────────────────────┘
                                                    ▼
                                          LLM 生成最终回答
```

## 核心特性

- **CRAG 纠正式检索**：对检索文档进行相关性评估，动态触发知识精炼或 Web 搜索，避免低质量检索污染生成结果
- **知识精炼 (Decompose-then-Recompose)**：将文档拆分为细粒度条带，逐条评估过滤，重组高质量知识
- **MinerU2.5 PDF 解析**：基于 Qwen2VL 视觉语言模型，支持 OCR + 布局识别 + 多级标题结构化切分
- **CRAG vs Naive RAG 对比评估**：内置评估框架，LLM 自动评分，量化 CRAG 的效果增益
- **Windows 本地推理兼容**：无需 Linux/vLLM，Windows 下 transformers 直接推理

## 技术栈

| 组件 | 技术选型 |
|------|----------|
| LLM 推理 | DeepSeek API (deepseek-chat) |
| PDF 解析 | MinerU2.5-1.2B (Qwen2VL, 本地 GPU 推理) |
| Embedding | BAAI/bge-m3 (多语言, 1024维) |
| 向量数据库 | ChromaDB (本地持久化) |
| Web 搜索 | Tavily API / DuckDuckGo |
| GPU 需求 | RTX 3080 10GB (MinerU2.5 + bge-m3) |

## 项目结构

```
crag-qa/
├── config.py                       # 全局配置（API、模型、阈值）
├── main.py                         # CLI 入口（4种运行模式）
├── requirements.txt                # Python 依赖
├── .env.example                    # 环境变量模板
├── mineru_service/
│   ├── deploy.py                   # MinerU2.5 部署脚本（vLLM/Transformers）
│   └── parse_pdf.py                # PDF 解析（OCR + 结构化切分）
├── knowledge_base/
│   ├── build_index.py              # 向量索引构建（bge-m3 + ChromaDB）
│   ├── raw_pdfs/                   # 原始 PDF 文档
│   └── parsed/                     # 解析后的结构化 JSON
├── crag/
│   ├── crag_chain.py               # CRAG 完整链（核心算法）
│   ├── retrieval_evaluator.py      # 检索评估器（LLM 打分）
│   ├── knowledge_refine.py         # 知识精炼（decompose-then-recompose）
│   ├── query_rewriter.py           # 查询改写
│   └── web_search.py               # Web 搜索增强
├── rag/
│   └── naive_rag.py                # 普通 RAG 基线
└── evaluate/
    ├── compare.py                  # 对比评估脚本
    └── test_questions.json         # 测试问题集
```

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone https://github.com/Wickaninnish/crag-qa.git
cd crag-qa

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
copy .env.example .env
# 编辑 .env，填入你的 API Key
```

### 2. 设置环境变量

```bash
set DEEPSEEK_API_KEY=your-deepseek-api-key
set TAVILY_API_KEY=your-tavily-api-key        # 可选
set USE_MODELSCOPE=True                        # 国内用户推荐
```

### 3. 准备知识库

```bash
# 将 PDF 文件放入 knowledge_base/raw_pdfs/

# 解析 PDF（MinerU2.5 OCR + 结构化）
python main.py --mode parse

# 构建向量索引
python main.py --mode build
```

### 4. 运行问答

```bash
# CRAG 模式（推荐）
python main.py --mode chat

# 普通 RAG 模式（对比基线）
python main.py --mode chat --method naive
```

### 5. 对比评估

```bash
python main.py --mode evaluate
```

## CRAG 算法流程

1. **检索阶段**：使用 bge-m3 embedding + ChromaDB 检索 top-k 相关文档
2. **评估阶段**：DeepSeek LLM 对每个文档打分（-1.0 ~ 1.0）
3. **决策阶段**：根据最高分与阈值判定动作
   - `CORRECT`（score > 0.5）：文档可靠，执行知识精炼去噪
   - `INCORRECT`（score < -0.5）：文档不可靠，触发 Web 搜索
   - `AMBIGUOUS`（中间值）：同时使用内部精炼 + Web 搜索
4. **精炼/搜索阶段**：根据动作执行对应策略
5. **生成阶段**：基于精炼后的知识，LLM 生成最终回答

## 配置说明

核心参数在 `config.py` 中可调：

```python
UPPER_THRESHOLD = 0.5    # 高于此值判定 CORRECT
LOWER_THRESHOLD = -0.5   # 低于此值判定 INCORRECT
RETRIEVAL_TOP_K = 5      # 检索文档数量
CHUNK_SIZE = 512         # 文本块大小
CHUNK_OVERLAP = 50       # 块间重叠
```

## License

MIT
