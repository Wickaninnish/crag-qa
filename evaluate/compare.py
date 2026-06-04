"""
对比评估脚本

对每个测试问题分别调用 CRAG 和 Naive RAG，输出对比结果:
- 检索到的文档
- CRAG 的判断动作（CORRECT/INCORRECT/AMBIGUOUS）
- 两种方法的最终回答
- LLM 自动评分
"""
import json
import os
import time
from typing import List, Dict
from datetime import datetime

from openai import OpenAI

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from crag.crag_chain import CRAGChain
from rag.naive_rag import NaiveRAG


EVAL_PROMPT = """你是一个答案质量评估专家。请评估以下回答的质量。

问题: {question}
回答: {answer}

评分标准（1-5分）:
- 5分: 回答完全准确、完整、专业
- 4分: 回答基本正确，有小的遗漏
- 3分: 回答部分正确，有明显缺失
- 2分: 回答有较大错误或严重不完整
- 1分: 回答完全错误或无关

请只输出 JSON: {{"score": <int>, "reason": "<简短评价>"}}"""


class Evaluator:
    """评估器"""

    def __init__(self):
        self.crag = CRAGChain()
        self.naive_rag = NaiveRAG()
        self.llm_client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )

    def llm_score(self, question: str, answer: str) -> Dict:
        """使用 LLM 对回答进行评分"""
        try:
            response = self.llm_client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个严格的答案评估器。只输出JSON。"},
                    {"role": "user", "content": EVAL_PROMPT.format(question=question, answer=answer)},
                ],
                temperature=0.0,
                max_tokens=200,
            )

            result_text = response.choices[0].message.content.strip()
            if result_text.startswith("```"):
                result_text = result_text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

            result = json.loads(result_text)
            return {"score": int(result.get("score", 0)), "reason": result.get("reason", "")}

        except Exception as e:
            return {"score": 0, "reason": f"评分失败: {str(e)}"}

    def evaluate_single(self, question_item: Dict) -> Dict:
        """对单个问题进行 CRAG vs Naive RAG 对比评估"""
        question = question_item["question"]
        print(f"\n{'#'*70}")
        print(f"问题 {question_item['id']}: {question}")
        print(f"预期类别: {question_item['category']}")
        print(f"{'#'*70}")

        # CRAG 回答
        print("\n--- CRAG ---")
        crag_result = self.crag.answer(question, verbose=True)

        # Naive RAG 回答
        print("\n--- Naive RAG ---")
        naive_result = self.naive_rag.answer(question, verbose=True)

        # LLM 评分
        print("\n--- LLM 评分 ---")
        crag_eval = self.llm_score(question, crag_result["answer"])
        naive_eval = self.llm_score(question, naive_result["answer"])

        print(f"  CRAG 得分: {crag_eval['score']}/5 - {crag_eval['reason']}")
        print(f"  Naive RAG 得分: {naive_eval['score']}/5 - {naive_eval['reason']}")

        return {
            "question_id": question_item["id"],
            "question": question,
            "expected_category": question_item["category"],
            "crag": {
                "action": crag_result["action"],
                "answer": crag_result["answer"],
                "knowledge_source": crag_result.get("knowledge_source", ""),
                "scores": crag_result.get("scores", []),
                "eval_score": crag_eval["score"],
                "eval_reason": crag_eval["reason"],
            },
            "naive_rag": {
                "answer": naive_result["answer"],
                "eval_score": naive_eval["score"],
                "eval_reason": naive_eval["reason"],
            },
        }

    def evaluate_all(self, questions_file: str = None) -> Dict:
        """批量评估所有测试问题"""
        if questions_file is None:
            questions_file = os.path.join(
                os.path.dirname(__file__), "test_questions.json"
            )

        with open(questions_file, "r", encoding="utf-8") as f:
            questions = json.load(f)

        results = []
        crag_total_score = 0
        naive_total_score = 0

        for q_item in questions:
            result = self.evaluate_single(q_item)
            results.append(result)
            crag_total_score += result["crag"]["eval_score"]
            naive_total_score += result["naive_rag"]["eval_score"]
            time.sleep(1)  # 避免 API 限流

        # 汇总统计
        n = len(results)
        summary = {
            "total_questions": n,
            "crag_avg_score": round(crag_total_score / n, 2) if n > 0 else 0,
            "naive_rag_avg_score": round(naive_total_score / n, 2) if n > 0 else 0,
            "crag_action_distribution": {},
            "results": results,
        }

        # 统计 CRAG 动作分布
        for r in results:
            action = r["crag"]["action"]
            summary["crag_action_distribution"][action] = \
                summary["crag_action_distribution"].get(action, 0) + 1

        # 输出汇总
        print("\n" + "=" * 70)
        print("评估汇总")
        print("=" * 70)
        print(f"总问题数: {n}")
        print(f"CRAG 平均分: {summary['crag_avg_score']}/5")
        print(f"Naive RAG 平均分: {summary['naive_rag_avg_score']}/5")
        print(f"CRAG 动作分布: {summary['crag_action_distribution']}")
        print(f"CRAG 优势: +{summary['crag_avg_score'] - summary['naive_rag_avg_score']:.2f}")

        # 保存结果
        output_file = os.path.join(
            os.path.dirname(__file__),
            f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n详细结果已保存至: {output_file}")

        return summary


if __name__ == "__main__":
    evaluator = Evaluator()
    evaluator.evaluate_all()
