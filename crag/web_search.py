"""
Web 搜索模块

当本地知识库无法回答问题时，使用 Web 搜索获取外部知识。
支持 Tavily API（首选）和 DuckDuckGo（免费备选）。
"""
from typing import List, Dict, Optional

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TAVILY_API_KEY

from crag.query_rewriter import QueryRewriter
from crag.retrieval_evaluator import RetrievalEvaluator


class WebSearcher:
    """Web 搜索模块"""

    def __init__(self, evaluator: RetrievalEvaluator = None):
        self.evaluator = evaluator or RetrievalEvaluator()
        self.rewriter = QueryRewriter()
        self._tavily_client = None

    def _get_tavily_client(self):
        """延迟初始化 Tavily 客户端"""
        if self._tavily_client is None:
            try:
                from tavily import TavilyClient
                self._tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
            except ImportError:
                print("  [Web搜索] tavily-python 未安装，将使用 DuckDuckGo 备选方案")
                return None
            except Exception as e:
                print(f"  [Web搜索] Tavily 初始化失败: {e}")
                return None
        return self._tavily_client

    def search_tavily(self, query: str, max_results: int = 5) -> List[Dict]:
        """使用 Tavily API 搜索"""
        client = self._get_tavily_client()
        if client is None:
            return self.search_duckduckgo(query, max_results)

        try:
            response = client.search(
                query=query,
                max_results=max_results,
                search_depth="advanced",
                include_answer=True,
            )

            results = []
            for item in response.get("results", []):
                results.append({
                    "content": item.get("content", ""),
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "source": "tavily",
                })

            return results

        except Exception as e:
            print(f"  [Web搜索] Tavily 搜索失败: {e}，尝试 DuckDuckGo")
            return self.search_duckduckgo(query, max_results)

    def search_duckduckgo(self, query: str, max_results: int = 5) -> List[Dict]:
        """使用 DuckDuckGo 搜索（免费备选）"""
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                raw_results = list(ddgs.text(query, max_results=max_results))

            results = []
            for item in raw_results:
                results.append({
                    "content": item.get("body", ""),
                    "title": item.get("title", ""),
                    "url": item.get("href", ""),
                    "source": "duckduckgo",
                })

            return results

        except ImportError:
            print("  [Web搜索] duckduckgo_search 未安装")
            return []
        except Exception as e:
            print(f"  [Web搜索] DuckDuckGo 搜索失败: {e}")
            return []

    def search_and_refine(self, query: str, strip_threshold: float = 0.0) -> str:
        """
        搜索并精炼外部知识

        Args:
            query: 搜索查询（已改写）
            strip_threshold: 条带过滤阈值

        Returns:
            精炼后的外部知识文本
        """
        print(f"  [Web搜索] 正在搜索: '{query}'")

        # 1. 执行搜索
        results = self.search_tavily(query)

        if not results:
            print("  [Web搜索] 未获取到搜索结果")
            return ""

        print(f"  [Web搜索] 获取到 {len(results)} 条结果")

        # 2. 对搜索结果进行相关性过滤
        relevant_contents = []
        for result in results:
            content = result.get("content", "")
            if not content:
                continue

            score, reason = self.evaluator.score(query, content)
            if score > strip_threshold:
                relevant_contents.append({
                    "content": content,
                    "score": score,
                    "title": result.get("title", ""),
                })

        # 3. 按相关性排序并组合
        relevant_contents.sort(key=lambda x: x["score"], reverse=True)

        if relevant_contents:
            refined = "\n\n".join([
                f"[来源: {c['title']}]\n{c['content']}"
                for c in relevant_contents[:5]
            ])
            print(f"  [Web搜索] 保留 {len(relevant_contents)} 条相关结果")
        else:
            # 如果没有高相关结果，取前3条
            refined = "\n\n".join([
                f"[来源: {r['title']}]\n{r['content']}"
                for r in results[:3]
            ])
            print("  [Web搜索] 未找到高相关结果，使用 top-3")

        return refined
