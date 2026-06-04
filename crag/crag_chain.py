"""
CRAG 完整链 (Corrective Retrieval Augmented Generation)

实现 CRAG 论文的完整算法流程:
1. 检索 top-k 文档
2. 评估每个文档的相关性
3. 根据评分触发不同动作 (CORRECT / INCORRECT / AMBIGUOUS)
4. 执行知识精炼或 Web 搜索
5. 生成最终回答
"""
from typing import Dict, Optional

from openai import OpenAI

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    UPPER_THRESHOLD, LOWER_THRESHOLD, RETRIEVAL_TOP_K,
)
from knowledge_base.build_index import KnowledgeBase
from crag.retrieval_evaluator import RetrievalEvaluator
from crag.knowledge_refine import KnowledgeRefiner
from crag.web_search import WebSearcher
from crag.query_rewriter import QueryRewriter


GENERATION_PROMPT = """你是一个专业的铁路标准文档问答助手。请根据提供的参考知识回答用户的问题。

要求:
1. 严格基于参考知识回答，不要编造信息
2. 如果参考知识不足以回答问题，请明确说明
3. 回答要准确、简洁、专业
4. 如果涉及具体条款或数值，请准确引用

参考知识:
{knowledge}

用户问题: {query}

请回答:"""


class CRAGChain:
    """CRAG 完整问答链"""

    def __init__(self):
        self.knowledge_base = KnowledgeBase()
        self.evaluator = RetrievalEvaluator()
        self.refiner = KnowledgeRefiner(self.evaluator)
        self.web_searcher = WebSearcher(self.evaluator)
        self.query_rewriter = QueryRewriter()

        self.generator_client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )

    def retrieve(self, query: str, top_k: int = RETRIEVAL_TOP_K):
        """检索文档"""
        return self.knowledge_base.search(query, top_k=top_k)

    def determine_action(self, scores: list) -> str:
        """
        根据评分确定动作

        Args:
            scores: 所有文档的相关性评分列表

        Returns:
            "CORRECT", "INCORRECT", 或 "AMBIGUOUS"
        """
        if not scores:
            return "INCORRECT"

        max_score = max(scores)

        if max_score >= UPPER_THRESHOLD:
            return "CORRECT"
        elif max_score < LOWER_THRESHOLD:
            return "INCORRECT"
        else:
            return "AMBIGUOUS"

    def generate(self, query: str, knowledge: str) -> str:
        """使用 LLM 生成最终回答"""
        prompt = GENERATION_PROMPT.format(knowledge=knowledge, query=query)

        try:
            response = self.generator_client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业的铁路标准文档问答助手。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=1000,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            return f"生成回答时出错: {str(e)}"

    def answer(self, query: str, verbose: bool = True) -> Dict:
        """
        CRAG 完整问答流程

        Args:
            query: 用户查询
            verbose: 是否输出详细过程

        Returns:
            包含回答、动作、检索文档等信息的字典
        """
        result = {
            "query": query,
            "action": None,
            "answer": "",
            "retrieved_docs": [],
            "scores": [],
            "knowledge_source": "",
        }

        # Step 1: 检索 top-k 文档
        if verbose:
            print(f"\n{'='*60}")
            print(f"[CRAG] 查询: {query}")
            print(f"{'='*60}")
            print(f"\n[Step 1] 检索 top-{RETRIEVAL_TOP_K} 文档...")

        docs = self.retrieve(query)
        result["retrieved_docs"] = docs

        if not docs:
            if verbose:
                print("  未检索到任何文档，直接进行 Web 搜索")
            result["action"] = "INCORRECT"
            search_query = self.query_rewriter.rewrite(query)
            knowledge = self.web_searcher.search_and_refine(search_query)
            result["knowledge_source"] = "web_search"
            result["answer"] = self.generate(query, knowledge)
            return result

        if verbose:
            print(f"  检索到 {len(docs)} 个文档")

        # Step 2: 评估每个文档的相关性
        if verbose:
            print(f"\n[Step 2] 评估文档相关性...")

        evaluated_docs = self.evaluator.evaluate_documents(query, docs)
        scores = [doc["relevance_score"] for doc in evaluated_docs]
        result["scores"] = scores

        # Step 3: 判断动作
        action = self.determine_action(scores)
        result["action"] = action

        if verbose:
            print(f"\n[Step 3] 动作判断: {action}")
            print(f"  最高分: {max(scores):.2f}, 阈值: [{LOWER_THRESHOLD}, {UPPER_THRESHOLD}]")

        # Step 4: 执行对应动作
        if verbose:
            print(f"\n[Step 4] 执行 {action} 动作...")

        if action == "CORRECT":
            # 至少有一个文档高度相关，进行知识精炼
            knowledge = self.refiner.refine(query, evaluated_docs)
            result["knowledge_source"] = "internal_refined"

        elif action == "INCORRECT":
            # 所有文档都不相关，进行 Web 搜索
            search_query = self.query_rewriter.rewrite(query)
            knowledge = self.web_searcher.search_and_refine(search_query)
            result["knowledge_source"] = "web_search"

        else:  # AMBIGUOUS
            # 不确定，同时使用内部精炼和外部搜索
            if verbose:
                print("  [AMBIGUOUS] 同时使用内部知识精炼 + 外部 Web 搜索")

            internal_knowledge = self.refiner.refine(query, evaluated_docs)
            search_query = self.query_rewriter.rewrite(query)
            external_knowledge = self.web_searcher.search_and_refine(search_query)

            knowledge = f"【内部知识库】\n{internal_knowledge}\n\n【外部搜索结果】\n{external_knowledge}"
            result["knowledge_source"] = "internal + web_search"

        # Step 5: 生成最终回答
        if verbose:
            print(f"\n[Step 5] 生成最终回答...")

        answer = self.generate(query, knowledge)
        result["answer"] = answer

        if verbose:
            print(f"\n{'='*60}")
            print(f"[CRAG 回答]\n{answer}")
            print(f"{'='*60}")

        return result
