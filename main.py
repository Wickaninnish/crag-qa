"""
CRAG 知识库问答系统 - CLI 入口

用法:
    python main.py --mode chat                # 交互式问答（CRAG）
    python main.py --mode chat --method naive  # 交互式问答（普通 RAG）
    python main.py --mode evaluate            # 批量评估对比
    python main.py --mode build               # 构建知识库索引
    python main.py --mode parse               # 解析 PDF 文件
"""
import argparse
import sys
import os

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()


def chat_mode(method: str = "crag"):
    """交互式命令行问答"""
    console.print(Panel.fit(
        f"[bold green]CRAG 知识库问答系统[/bold green]\n"
        f"方法: [cyan]{method.upper()}[/cyan]\n"
        f"输入问题进行问答，输入 'quit' 或 'exit' 退出",
        title="欢迎",
    ))

    if method == "crag":
        from crag.crag_chain import CRAGChain
        qa_system = CRAGChain()
    else:
        from rag.naive_rag import NaiveRAG
        qa_system = NaiveRAG()

    while True:
        try:
            console.print()
            query = console.input("[bold yellow]请输入问题> [/bold yellow]").strip()

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                console.print("[dim]再见！[/dim]")
                break

            console.print(f"\n[dim]正在处理...[/dim]")
            result = qa_system.answer(query, verbose=True)

            # 显示结果
            answer = result.get("answer", "无法生成回答")
            console.print()
            console.print(Panel(
                Markdown(answer),
                title=f"[bold]{method.upper()} 回答[/bold]",
                border_style="green",
            ))

            # 如果是 CRAG，显示额外信息
            if method == "crag":
                action = result.get("action", "UNKNOWN")
                source = result.get("knowledge_source", "")
                console.print(f"  [dim]动作: {action} | 知识来源: {source}[/dim]")

        except KeyboardInterrupt:
            console.print("\n[dim]再见！[/dim]")
            break
        except Exception as e:
            console.print(f"[red]错误: {str(e)}[/red]")


def evaluate_mode():
    """批量评估模式"""
    console.print(Panel.fit(
        "[bold green]CRAG vs Naive RAG 对比评估[/bold green]\n"
        "将对测试问题集进行批量评估并输出对比结果",
        title="评估模式",
    ))

    from evaluate.compare import Evaluator
    evaluator = Evaluator()
    evaluator.evaluate_all()


def build_mode():
    """构建知识库索引"""
    console.print(Panel.fit(
        "[bold green]构建知识库向量索引[/bold green]\n"
        "将解析后的文档构建为向量索引",
        title="构建索引",
    ))

    from knowledge_base.build_index import build_knowledge_base
    build_knowledge_base()


def parse_mode():
    """解析 PDF 文件"""
    console.print(Panel.fit(
        "[bold green]解析 PDF 文件[/bold green]\n"
        "使用 MinerU2.5 解析 knowledge_base/raw_pdfs/ 目录下的 PDF 文件",
        title="PDF 解析",
    ))

    from config import RAW_PDFS_DIR, PARSED_DIR
    from mineru_service.parse_pdf import parse_all_pdfs

    # 检查是否有 PDF 文件
    pdf_files = [f for f in os.listdir(RAW_PDFS_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        console.print(f"[yellow]警告: {RAW_PDFS_DIR} 目录下没有 PDF 文件[/yellow]")
        console.print("请将铁路标准 PDF 文件放入该目录后重试")
        return

    console.print(f"找到 {len(pdf_files)} 个 PDF 文件:")
    for f in pdf_files:
        console.print(f"  - {f}")

    parse_all_pdfs(RAW_PDFS_DIR, PARSED_DIR)


def main():
    parser = argparse.ArgumentParser(
        description="CRAG 知识库问答系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --mode chat                # CRAG 交互式问答
  python main.py --mode chat --method naive  # 普通 RAG 交互式问答
  python main.py --mode evaluate            # 批量评估对比
  python main.py --mode build               # 构建知识库索引
  python main.py --mode parse               # 解析 PDF 文件
        """,
    )

    parser.add_argument(
        "--mode", "-m",
        choices=["chat", "evaluate", "build", "parse"],
        default="chat",
        help="运行模式: chat(问答), evaluate(评估), build(构建索引), parse(解析PDF)",
    )

    parser.add_argument(
        "--method",
        choices=["crag", "naive"],
        default="crag",
        help="问答方法: crag(CRAG算法), naive(普通RAG)",
    )

    args = parser.parse_args()

    if args.mode == "chat":
        chat_mode(args.method)
    elif args.mode == "evaluate":
        evaluate_mode()
    elif args.mode == "build":
        build_mode()
    elif args.mode == "parse":
        parse_mode()


if __name__ == "__main__":
    main()
