"""
查询改写器 (Query Rewriter)

使用 DeepSeek LLM 将用户原始查询改写为更适合搜索引擎的查询。
"""
from openai import OpenAI

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL


REWRITE_PROMPT = """你是一个查询改写专家。将用户的原始问题改写为更适合搜索引擎搜索的查询。

要求:
1. 提取核心关键词
2. 去除口语化表达
3. 补充必要的领域关键词
4. 输出简洁的搜索查询（不超过30个字）

原始问题: {query}

改写后的搜索查询:"""


class QueryRewriter:
    """查询改写器"""

    def __init__(self):
        self.client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )
        self.model = DEEPSEEK_MODEL

    def rewrite(self, query: str) -> str:
        """
        将用户查询改写为搜索友好的查询

        Args:
            query: 原始用户查询

        Returns:
            改写后的查询
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个查询改写专家，只输出改写后的查询，不要多余解释。"},
                    {"role": "user", "content": REWRITE_PROMPT.format(query=query)},
                ],
                temperature=0.0,
                max_tokens=100,
            )

            rewritten = response.choices[0].message.content.strip()
            # 去除可能的引号
            rewritten = rewritten.strip('"\'')
            print(f"  [查询改写] '{query}' -> '{rewritten}'")
            return rewritten

        except Exception as e:
            print(f"  [查询改写] 失败: {e}，使用原始查询")
            return query
