# DeepAgents 文档问答与测试用例生成 Agent

基于 DeepAgents 的文档问答与需求文档测试用例生成项目。默认图 `agent` 同时支持文档问答和用例生成，原研究 Agent 保留为 `research`。

## 功能

- multipart/form-data 二进制上传，不使用 Base64。
- 支持 MD、TXT、PDF、DOCX、XLSX、PPTX，单文件最大 20 MiB。
- 基于文档正文、OCR 文本和带页码的多模态图片描述进行问答。
- MD/TXT 本地解析；其他格式通过 docling-serve 转为 Markdown 和 JSON，并合并图片描述。
- 两阶段生成：先提取带原文依据的测试点，再按测试点分批生成用例。
- Pydantic 结构校验、原文引用校验、测试点覆盖校验和一次定向纠正。
- 前端进度、测试点/用例/待澄清问题预览，以及 Excel、JSON、Markdown 下载。
- 文档问答展示文本解析、图片理解、答案生成等阶段，以及缓存命中和失败状态。
- 按文件内容哈希与解析配置共享缓存；重复上传相同文件、或同时解析相同文件时只执行一次解析。
- 文档、解析缓存和测试套件保存在 `.data`，不写入对话上下文。

## 配置

复制 `.env.example` 为 `.env` 并填写密钥。`DEEPSEEK_API_KEY` 必填；PDF 和 Office 文档需要另外启动 docling-serve，并配置 `DOCLING_BASE_URL`。默认 OCR 预设为 `rapidocr_zh`，多模态图片描述默认使用速度优先的 `travel_qwen_fast`（图片缩放 `1.25`）；需要更完整图片细节时可改为 `travel_qwen` 并将 `DOCLING_IMAGES_SCALE` 调为 `2.0`。解析缓存按文件哈希和上述配置隔离，切换配置后不会混用旧结果。

```powershell
uv sync
uv run langgraph dev --host 127.0.0.1 --port 2024 --no-browser
```

前端 `G:\DeepAgentsUi` 默认将 `/langgraph/*` 代理到 `http://127.0.0.1:2024`：

```powershell
npm --prefix "G:\DeepAgentsUi" install
npm --prefix "G:\DeepAgentsUi" run dev
```

如果后端使用其他端口，在启动或构建前端前设置 `LANGGRAPH_PROXY_TARGET`，并同步调整前端 Deployment URL。

## 验证

```powershell
uv run python -m unittest discover -s tests -t . -v
npm --prefix "G:\DeepAgentsUi" run lint
npm --prefix "G:\DeepAgentsUi" run build
```

## HTTP API

- `POST /documents/upload`：上传字段名为 `file`，返回 `document_id`。
- `GET /documents/capabilities`：支持的格式和限制。
- `GET /test-suites/{suite_id}`：读取完整结果。
- `GET /test-suites/{suite_id}/download?format=xlsx|json|md`：下载结果。

当前 LangGraph 开发服务使用内存会话存储，重启会丢失对话线程；`.data` 中的文档和测试套件仍保留。
