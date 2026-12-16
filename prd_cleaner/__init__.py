"""PRD 需求文档清洗降噪模块。

固定架构：``parse_prd`` 工具（拆页 + 粗清洗）→ ``page_extractor``（逐页看图提取）
→ ``prd_auditor``（跨页质检），主 Agent 只调度、不接触页图与全文。
"""

from prd_cleaner.errors import PrdCleanError

__all__ = ["PrdCleanError"]