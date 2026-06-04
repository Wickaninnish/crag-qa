"""
知识库构建模块 - 使用 bge-m3 构建 ChromaDB 向量索引

功能:
1. 加载 bge-m3 embedding 模型
2. 读取解析后的结构化文本
3. 对每个 chunk 进行 embedding
4. 存入 ChromaDB，metadata 包含: 标题路径、标准号、页码
"""
import json
import os
from pathlib import Path
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    PARSED_DIR,
)


class EmbeddingModel:
    """bge-m3 Embedding 模型封装"""

    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = EMBEDDING_DEVICE):
        from sentence_transformers import SentenceTransformer
        print(f"正在加载 Embedding 模型: {model_name}...")
        self.model = SentenceTransformer(model_name, device=device)
        print(f"模型加载完成，设备: {device}")

    def encode(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """批量编码文本为向量"""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return embeddings.tolist()


class KnowledgeBase:
    """知识库管理类"""

    def __init__(self, persist_dir: str = CHROMA_PERSIST_DIR,
                 collection_name: str = CHROMA_COLLECTION_NAME):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedding_model = None
        self.collection_name = collection_name

    def _get_or_create_collection(self):
        """获取或创建集合"""
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _ensure_embedding_model(self):
        """确保 embedding 模型已加载"""
        if self.embedding_model is None:
            self.embedding_model = EmbeddingModel()

    def load_parsed_documents(self, parsed_dir: str = PARSED_DIR) -> List[Dict]:
        """加载解析后的文档"""
        all_chunks = []
        json_files = list(Path(parsed_dir).glob("*.json"))

        if not json_files:
            print(f"警告: 目录 {parsed_dir} 下没有找到解析后的 JSON 文件")
            return []

        for json_file in json_files:
            with open(json_file, "r", encoding="utf-8") as f:
                chunks = json.load(f)
                all_chunks.extend(chunks)
            print(f"已加载: {json_file.name} ({len(chunks)} 个文本块)")

        print(f"共加载 {len(all_chunks)} 个文本块")
        return all_chunks

    def build_index(self, chunks: Optional[List[Dict]] = None):
        """构建向量索引"""
        if chunks is None:
            chunks = self.load_parsed_documents()

        if not chunks:
            print("没有可索引的文档，请先解析 PDF")
            return

        self._ensure_embedding_model()
        collection = self._get_or_create_collection()

        # 准备数据
        documents = []
        metadatas = []
        ids = []

        for idx, chunk in enumerate(chunks):
            # 文档内容 = 标题路径 + 正文
            doc_text = f"{chunk['title']}\n\n{chunk['content']}"
            documents.append(doc_text)

            metadatas.append({
                "title": chunk.get("title", ""),
                "heading_level": chunk.get("heading_level", 0),
                "source_file": chunk.get("source_file", ""),
                "page_no": chunk.get("page_no", 0),
            })

            ids.append(f"chunk_{idx:06d}")

        # 批量 embedding 并写入
        print(f"\n正在生成 embeddings ({len(documents)} 个文本块)...")
        batch_size = 64
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i + batch_size]
            batch_metas = metadatas[i:i + batch_size]
            batch_ids = ids[i:i + batch_size]

            embeddings = self.embedding_model.encode(batch_docs)

            collection.add(
                documents=batch_docs,
                embeddings=embeddings,
                metadatas=batch_metas,
                ids=batch_ids,
            )
            print(f"  已索引: {min(i + batch_size, len(documents))}/{len(documents)}")

        print(f"\n索引构建完成！共 {len(documents)} 个文本块")
        print(f"索引存储路径: {self.persist_dir}")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """检索相关文档"""
        self._ensure_embedding_model()
        collection = self._get_or_create_collection()

        query_embedding = self.embedding_model.encode([query])[0]

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        # 格式化结果
        docs = []
        for i in range(len(results["ids"][0])):
            docs.append({
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })

        return docs


def build_knowledge_base():
    """构建知识库的入口函数"""
    print("=" * 60)
    print("开始构建知识库向量索引")
    print("=" * 60)

    kb = KnowledgeBase()
    kb.build_index()

    # 简单测试
    print("\n--- 测试检索 ---")
    test_query = "铁路标准"
    results = kb.search(test_query, top_k=3)
    print(f"查询: '{test_query}'")
    for i, doc in enumerate(results):
        print(f"\n[{i+1}] 距离: {doc['distance']:.4f}")
        print(f"    标题: {doc['metadata']['title']}")
        print(f"    内容预览: {doc['content'][:100]}...")


if __name__ == "__main__":
    build_knowledge_base()
