"""Command line entry for the PRD cleaning pipeline.

Examples::

    # 只跑第 1 阶段：拆页 + 粗清洗（不需要视觉模型）
    python -m prd_cleaner.runner --pdf "C:\\path\\prd.pdf" --parse-only

    # 全流程：拆页 → 逐页提取 → 跨页质检
    python -m prd_cleaner.runner --pdf "C:\\path\\prd.pdf"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, messages_to_dict

from case_agent.services.storage import DocumentStore
from prd_cleaner.errors import PrdCleanError
from prd_cleaner.services.pipeline import prepare_job
from prd_cleaner.services.storage import PrdStore


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


async def _prepare(store: PrdStore, metadata: dict, content: bytes, progress) -> tuple:
    return await prepare_job(
        store=store,
        filename=metadata["filename"],
        content=content,
        document=metadata,
        progress=progress,
    )


def run_parse_only(pdf: Path) -> int:
    content = pdf.read_bytes()
    metadata = DocumentStore().save_document(pdf.name, content)
    store = PrdStore()

    async def progress(stage: str, details: dict) -> None:
        print(f"[{stage}] {details.get('detail', '')}", flush=True)

    try:
        manifest, reused = asyncio.run(_prepare(store, metadata, content, progress))
    except PrdCleanError as exc:
        print(f"\n拆页失败（{exc.code}）：{exc.message}", file=sys.stderr)
        return 1
    print(f"\n复用缓存: {reused}")
    print(f"job_id: {manifest.job_id}")
    print(f"页数: {manifest.page_count}｜保留: {manifest.kept_count}｜丢弃: {manifest.dropped_count}")
    print(f"水印: {[hit.text for hit in manifest.watermarks]}")
    for page in manifest.pages:
        if page.dropped:
            print(f"  p{page.page_no:04d} 丢弃 ({page.drop_reason}) chars={page.chars} pictures={page.pictures}")
        else:
            size = Path(page.image_path).stat().st_size if Path(page.image_path).exists() else 0
            print(f"  p{page.page_no:04d} 保留 chars={page.chars} pictures={page.pictures} image={size} 字节")
    print(f"\n清单: {store.manifest_path(manifest.job_id)}")
    print(f"目录: {manifest.catalog_path or '无'}")
    return 0


def run_full(pdf: Path, instruction: str) -> int:
    metadata = DocumentStore().save_document(pdf.name, pdf.read_bytes())
    from prd_cleaner.agent import prd_agent  # imported late: needs model config

    state = {
        "messages": [HumanMessage(content=instruction)],
        "active_document": {
            "document_id": metadata["document_id"],
            "filename": metadata["filename"],
            "size": metadata["size"],
        },
    }
    try:
        result = prd_agent.invoke(state, config={"recursion_limit": 600})
    except PrdCleanError as exc:
        print(f"\n清洗失败（{exc.code}）：{exc.message}", file=sys.stderr)
        return 1
    messages = result.get("messages") or []
    if messages:
        last = messages[-1]
        content = last.content
        print("\n=== 最终回复 ===")
        print(content if isinstance(content, str) else _json(content))
    if "--trace" in sys.argv:
        Path("prd_run_trace.json").write_text(_json(messages_to_dict(messages)), encoding="utf-8")
        print("\n轨迹已写入 prd_run_trace.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PRD 需求文档清洗降噪")
    parser.add_argument("--pdf", required=True, help="PRD 文件路径（PDF/DOCX/PPTX）")
    parser.add_argument("--parse-only", action="store_true", help="只执行拆页与粗清洗")
    parser.add_argument(
        "--instruction",
        default="清洗这份 PRD：先拆页，再逐页提取，最后做跨页质检。",
        help="交给主智能体的指令",
    )
    args = parser.parse_args(argv)
    load_dotenv()

    pdf = Path(args.pdf).expanduser()
    if not pdf.is_file():
        print(f"文件不存在：{pdf}", file=sys.stderr)
        return 2
    return run_parse_only(pdf) if args.parse_only else run_full(pdf, args.instruction)


if __name__ == "__main__":
    raise SystemExit(main())