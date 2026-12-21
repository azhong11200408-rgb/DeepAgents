"""Command line entry for the high-throughput PRD cleaning pipeline.

Examples::

    # 只跑第 1 阶段：本地极速拆页 + 粗清洗（不需要视觉模型）
    python -m prd_cleaner.runner --pdf "C:\\path\\prd.pdf" --parse-only

    # 极速全流程：本地拆页 → 受控并发逐页提取 → 跨页并行质检
    python -m prd_cleaner.runner --pdf "C:\\path\\prd.pdf"

    # 强制忽略缓存并指定 8 路并发
    python -m prd_cleaner.runner --pdf "C:\\path\\prd.docx" --force --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from case_agent.services.storage import DocumentStore
from prd_cleaner.errors import PrdCleanError
from prd_cleaner.services.auditor import audit_job
from prd_cleaner.services.extractor import extract_pages
from prd_cleaner.services.pipeline import prepare_job
from prd_cleaner.services.storage import PrdStore


async def _prepare(
    store: PrdStore,
    metadata: dict,
    content: bytes,
    progress,
    *,
    force: bool = False,
) -> tuple:
    return await prepare_job(
        store=store,
        filename=metadata["filename"],
        content=content,
        document=metadata,
        progress=progress,
        force=force,
    )


def run_parse_only(pdf: Path, *, force: bool = False) -> int:
    t0 = time.perf_counter()
    content = pdf.read_bytes()
    metadata = DocumentStore().save_document(pdf.name, content)
    store = PrdStore()

    async def progress(stage: str, details: dict) -> None:
        print(f"[{stage}] {details.get('detail', '')}", flush=True)

    try:
        manifest, reused = asyncio.run(_prepare(store, metadata, content, progress, force=force))
    except PrdCleanError as exc:
        print(f"\n拆页失败（{exc.code}）：{exc.message}", file=sys.stderr)
        return 1
    dt = time.perf_counter() - t0
    print(f"\n耗时: {dt:.2f}s | 引擎: {manifest.converter} | 复用缓存: {reused}")
    print(f"job_id: {manifest.job_id}")
    print(f"页数: {manifest.page_count}｜保留: {manifest.kept_count}｜丢弃: {manifest.dropped_count}")
    print(f"水印: {[hit.text for hit in manifest.watermarks]}")
    for page in manifest.pages:
        if page.dropped:
            print(f"  p{page.page_no:04d} 丢弃 ({page.drop_reason}) chars={page.chars} pictures={page.pictures}")
        else:
            size = Path(page.image_path).stat().st_size if page.image_path and Path(page.image_path).exists() else 0
            lane = "视觉" if page.has_visual else "纯文"
            print(
                f"  p{page.page_no:04d} 保留 [{lane}] chars={page.chars} pictures={page.pictures} image={size // 1024}KB"
            )
    print(f"\n清单: {store.manifest_path(manifest.job_id)}")
    print(f"目录: {manifest.catalog_path or '无'}")
    return 0


async def _run_full_async(
    pdf: Path,
    *,
    focus: str = "",
    force: bool = False,
    concurrency: int | None = None,
) -> int:
    t0 = time.perf_counter()
    content = pdf.read_bytes()
    metadata = DocumentStore().save_document(pdf.name, content)
    store = PrdStore()

    async def parse_progress(stage: str, details: dict) -> None:
        print(f"[stage1:{stage}] {details.get('detail', '')}", flush=True)

    manifest, reused = await _prepare(store, metadata, content, parse_progress, force=force)
    t1 = time.perf_counter()
    print(
        f"[stage1:done] {t1 - t0:.2f}s | 引擎={manifest.converter} | 复用={reused} | "
        f"{manifest.kept_count}/{manifest.page_count} 页保留",
        flush=True,
    )

    async def extract_progress(ev: dict) -> None:
        kind = ev.get("event")
        if kind == "start":
            print(
                f"[stage2:start] 并发={ev.get('concurrency')} | 视觉={ev.get('vision_planned')} | "
                f"纯文={ev.get('text_planned')} | 缓存={ev.get('cached_count')}",
                flush=True,
            )
        elif kind == "page_done":
            print(
                f"[stage2:{ev.get('completed')}/{ev.get('total')}] p{ev.get('page_no'):03d} "
                f"[{ev.get('route')}] {ev.get('page_kind')} | {ev.get('title')} "
                f"({ev.get('elapsed_ms', 0) / 1000:.1f}s)",
                flush=True,
            )
        elif kind == "page_error":
            print(
                f"[stage2:ERR] p{ev.get('page_no'):03d} [{ev.get('route')}] {ev.get('error')}",
                file=sys.stderr,
                flush=True,
            )

    extraction = await extract_pages(
        store=store,
        manifest=manifest,
        concurrency=concurrency,
        force=force,
        progress=extract_progress,
    )
    t2 = time.perf_counter()
    print(
        f"[stage2:done] {t2 - t1:.2f}s | 成功={extraction.succeeded}/{extraction.total_pages} | "
        f"视觉={extraction.vision_count} 纯文={extraction.text_count} 缓存={extraction.cached_count} 失败={len(extraction.failed_pages)}",
        flush=True,
    )

    async def audit_progress(ev: dict) -> None:
        kind = ev.get("event")
        if kind == "audit_start":
            print(
                f"[stage3:start] mode={ev.get('mode')} cards={ev.get('card_count')} chars={ev.get('compact_chars')}",
                flush=True,
            )
        elif kind == "audit_batch_done":
            print(
                f"[stage3:batch] {ev.get('completed_batches')}/{ev.get('total_batches')}",
                flush=True,
            )

    audit = await audit_job(
        store=store,
        manifest=manifest,
        failed_pages=extraction.failed_pages,
        focus=focus,
        progress=audit_progress,
    )
    t3 = time.perf_counter()
    print(f"[stage3:done] {t3 - t2:.2f}s | mode={audit.mode}", flush=True)
    print("\n=== 清洗完成 ===")
    print(f"总耗时: {t3 - t0:.2f}s (拆页 {t1 - t0:.2f}s + 提取 {t2 - t1:.2f}s + 质检 {t3 - t2:.2f}s)")
    print(f"job_id: {manifest.job_id}")
    print(f"clean_prd.json: {audit.clean_prd_path}")
    print(f"prd_issues.md : {audit.issues_path}")
    print(
        f"需求条目: {len(audit.clean_prd.items)} | 章节: {len(audit.clean_prd.sections)} | "
        f"术语: {len(audit.clean_prd.glossary)} | 高危标签: {audit.tag_counts}"
    )
    return 0


def run_full(pdf: Path, focus: str = "", *, force: bool = False, concurrency: int | None = None) -> int:
    try:
        return asyncio.run(_run_full_async(pdf, focus=focus, force=force, concurrency=concurrency))
    except PrdCleanError as exc:
        print(f"\n清洗失败（{exc.code}）：{exc.message}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PRD 需求文档高速清洗降噪")
    parser.add_argument("--pdf", required=True, help="PRD 文件路径（PDF/DOCX/PPTX/MD/TXT）")
    parser.add_argument("--parse-only", action="store_true", help="只执行拆页与粗清洗")
    parser.add_argument("--force", action="store_true", help="忽略缓存强制重新拆页与提取")
    parser.add_argument("--concurrency", type=int, default=None, help="逐页提取并发数（1–16）")
    parser.add_argument("--focus", default="", help="可选：重点关注的模块或审计方向")
    args = parser.parse_args(argv)
    load_dotenv()

    pdf = Path(args.pdf).expanduser()
    if not pdf.is_file():
        print(f"文件不存在：{pdf}", file=sys.stderr)
        return 2
    if args.parse_only:
        return run_parse_only(pdf, force=args.force)
    return run_full(pdf, args.focus, force=args.force, concurrency=args.concurrency)


if __name__ == "__main__":
    raise SystemExit(main())
