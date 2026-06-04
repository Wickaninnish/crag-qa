"""
检索评估器 (Retrieval Evaluator)

使用 DeepSeek LLM 评估每个检索文档与 query 的相关性。
返回 score in [-1, 1]：
  - 接近 1: 文档高度相关，包含回答所需的确切信息
  - 接近 0: 文档部分相关或不确定
  - 接近 -1: 文档完全不相关
"""
import json
import re
from typing import List, Dict, Tuple

from openai import OpenAI

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL


EVALUATION_PROMPT = """你是一个文档相关性评估器。给定一个问题和一段检索到的文档，
请评估该文档是否包含回答该问题所需的信息。

评分标准:
- 1.0: 文档直接包含回答问题所需的完整信息
- 0.5: 文档包含部分相关信息
- 0.0: 文档与问题主题相关但不包含答案
- -0.5: 文档与问题只有微弱关联
- -1.0: 文档与问题完全无关

请直接输出分数（一个数字，范围 -1.0 到 1.0），不需要其他内容。

问题: {query}

文档内容:
{document}

分数:"""


class RetrievalEvaluator:
    """检索评估器 - 评估文档与查询的相关性"""

    def __init__(self):
        self.client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )
        self.model = DEEPSEEK_MODEL

    def _parse_score(self, text: str) -> float:
        """
        从 LLM 返回的文本中提取分数，支持多种格式:
        - 纯数字: "0.5"
        - JSON: {"score": 0.5, ...}
        - 带前缀: "score: 0.5"
        - 混合文本: "评分为 0.5"
        """
        text = text.strip()
        
        # 去掉 markdown 代码块
        if "```" in text:
            text = re.sub(r'```\w*\n?', '', text).strip()
        
        # 尝试 1: 纯数字
        try:
            score = float(text)
            return max(-1.0, min(1.0, score))
        except ValueError:
            pass
        
        # 尝试 2: JSON 格式
        try:
            result = json.loads(text)
            if isinstance(result, dict):
                score = float(result.get("score", result.get("Score", 0.0)))
                return max(-1.0, min(1.0, score))
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
        
        # 尝试 3: 正则提取数字（匹配 -1.0 到 1.0 范围的浮点数）
        match = re.search(r'(-?\d+\.?\d*)', text)
        if match:
            try:
                score = float(match.group(1))
                return max(-1.0, min(1.0, score))
            except ValueError:
                pass
        
        # 默认返回 0
        return 0.0

    def score(self, query: str, document: str) -> Tuple[float, str]:
        """
        评估单个文档与查询的相关性

        Args:
            query: 用户查询
            document: 检索到的文档内容

        Returns:
            (score, reason): 相关性分数和理由
        """
        prompt = EVALUATION_PROMPT.format(query=query, document=document[:2000])

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个文档相关性评估器。请只输出一个 -1.0 到 1.0 之间的数字。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=50,
            )

            result_text = response.choices[0].message.content
            if result_text is None:
                return 0.0, "LLM 返回为空"
            
            result_text = result_text.strip()
            score = self._parse_score(result_text)
            return score, f"raw: {result_text[:50]}"

        except Exception as e:
            print(f"  [评估器警告] {e}")
            return 0.0, f"评估失败: {str(e)[:50]}"

    def evaluate_documents(self, query: str, documents: List[Dict]) -> List[Dict]:
        """
        批量评估文档相关性

        Args:
            query: 用户查询
            documents: 检索到的文档列表

        Returns:
            带有评分的文档列表
        """
        evaluated_docs = []

        for i, doc in enumerate(documents):
            content = doc.get("content", "")
            score, reason = self.score(query, content)

            evaluated_docs.append({
                **doc,
                "relevance_score": score,
                "relevance_reason": reason,
            })
            print(f"  文档 {i+1}: score={score:.2f} | {reason}")

        return evaluated_docs
