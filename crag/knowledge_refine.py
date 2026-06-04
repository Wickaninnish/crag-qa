"""
知识精炼模块 (Knowledge Refinement)

实现 CRAG 论文中的 decompose-then-recompose 策略:
1. 将检索到的文档拆分成更小的 strips（句子/段落级别）
2. 对每个 strip 再次用评估器打分
3. 过滤掉不相关的 strips，只保留相关的
4. 重组为精炼后的知识文本
"""
import re
from typing import List, Dict

from crag.retrieval_evaluator import RetrievalEvaluator


class KnowledgeRefiner:
    """知识精炼器"""

    def __init__(self, evaluator: RetrievalEvaluator = None):
        self.evaluator = evaluator or RetrievalEvaluator()

    def decompose_to_strips(self, document: str) -> List[str]:
        """
        将文档拆分为更小的知识条带 (strips)

        策略:
        - 按段落分割（双换行）
        - 过短的段落合并
        - 过长的段落按句子进一步切分
        """
        # 按段落分割
        paragraphs = re.split(r'\n\s*\n', document)
        strips = []

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 过长的段落按句子切分
            if len(para) > 300:
                sentences = re.split(r'([。！？；\n])', para)
                current_strip = ""
                for i in range(0, len(sentences), 2):
                    sent = sentences[i]
                    punct = sentences[i + 1] if i + 1 < len(sentences) else ""
                    current_strip += sent + punct

                    if len(current_strip) >= 100:
                        strips.append(current_strip.strip())
                        current_strip = ""

                if current_strip.strip():
                    strips.append(current_strip.strip())
            else:
                strips.append(para)

        # 过滤过短的条带
        strips = [s for s in strips if len(s) >= 10]
        return strips

    def refine(self, query: str, documents: List[Dict], strip_threshold: float = 0.0) -> str:
        """
        对检索到的文档进行知识精炼

        Args:
            query: 用户查询
            documents: 检索到的文档列表
            strip_threshold: 条带相关性阈值，低于此值的条带将被过滤

        Returns:
            精炼后的知识文本
        """
        print("  [知识精炼] 开始 decompose-then-recompose...")

        all_relevant_strips = []

        for doc in documents:
            content = doc.get("content", "")
            # 1. 拆分为条带
            strips = self.decompose_to_strips(content)

            if not strips:
                continue

            # 2. 对每个条带评分
            for strip in strips:
                score, reason = self.evaluator.score(query, strip)
                if score > strip_threshold:
                    all_relevant_strips.append({
                        "content": strip,
                        "score": score,
                    })

        # 3. 按相关性排序
        all_relevant_strips.sort(key=lambda x: x["score"], reverse=True)

        # 4. 重组为精炼后的知识
        if all_relevant_strips:
            refined_knowledge = "\n\n".join([s["content"] for s in all_relevant_strips[:10]])
            print(f"  [知识精炼] 从 {len(documents)} 个文档中提取了 {len(all_relevant_strips)} 个相关条带")
        else:
            # 如果精炼后没有内容，退回到原始文档
            refined_knowledge = "\n\n".join([doc.get("content", "")[:500] for doc in documents])
            print("  [知识精炼] 未找到高相关条带，使用原始文档")

        return refined_knowledge
