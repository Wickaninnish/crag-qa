"""
普通 RAG (Naive RAG) 实现

作为对比基线:
1. 检索 top-k 文档
2. 直接拼接所有文档作为上下文
3. 生成回答（无评估、无精炼、无 Web 搜索）
"""
from typing import Dict

from openai import OpenAI

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    RETRIEVAL_TOP_K,
)
from knowledge_base.build_index import KnowledgeBase


NAIVE_RAG_PROMPT = """你是一个专业的铁路标准文档问答助手。请根据提供的参考文档回答用户的问题。

要求:
1. 基于参考文档回答，不要编造信息
2. 如果文档信息不足，请明确说明
3. 回答要准确、简洁、专业

参考文档:
{context}

用户问题: {query}

请回答:"""


class NaiveRAG:
    """普通 RAG 实现"""

    def __init__(self):
        self.knowledge_base = KnowledgeBase()
        self.client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )

    def answer(self, query: str, verbose: bool = True) -> Dict:
        """
        普通 RAG 问答流程

        Args:
            query: 用户查询
            verbose: 是否输出详细过程

        Returns:
            包含回答和检索文档的字典
        """
        result = {
            "query": query,
            "answer": "",
            "retrieved_docs": [],
            "method": "naive_rag",
        }

        # 1. 检索 top-k 文档
        if verbose:
            print(f"\n{'='*60}")
            print(f"[Naive RAG] 查询: {query}")
            print(f"{'='*60}")
            print(f"\n[Step 1] 检索 top-{RETRIEVAL_TOP_K} 文档...")

        docs = self.knowledge_base.search(query, top_k=RETRIEVAL_TOP_K)
        result["retrieved_docs"] = docs

        if verbose:
            print(f"  检索到 {len(docs)} 个文档")
            for i, doc in enumerate(docs):
                print(f"  [{i+1}] {doc['metadata'].get('title', 'N/A')[:50]} (距离: {doc['distance']:.4f})")

        # 2. 直接拼接所有文档作为上下文
        if verbose:
            print(f"\n[Step 2] 拼接上下文...")

        context = "\n\n---\n\n".join([doc["content"] for doc in docs])

        # 3. 生成回答
        if verbose:
            print(f"\n[Step 3] 生成回答...")

        prompt = NAIVE_RAG_PROMPT.format(context=context, query=query)

        try:
            response = self.client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业的铁路标准文档问答助手。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=1000,
            )
            answer = response.choices[0].message.content.strip()

        except Exception as e:
            answer = f"生成回答时出错: {str(e)}"

        result["answer"] = answer

        if verbose:
            print(f"\n{'='*60}")
            print(f"[Naive RAG 回答]\n{answer}")
            print(f"{'='*60}")

        return result
