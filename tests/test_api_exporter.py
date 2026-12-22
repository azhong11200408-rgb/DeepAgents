import io
import json
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from openpyxl import load_workbook
from starlette.testclient import TestClient

from case_agent.api import app
from case_agent.services.exporter import suite_to_markdown, suite_to_xmind
from case_agent.services.storage import DocumentStore
from tests.factories import make_suite


class ApiAndExporterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = DocumentStore(self.temporary.name)
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.temporary.cleanup()

    def test_multipart_upload_stores_binary_document(self):
        with patch("case_agent.api.store", self.store):
            response = self.client.post(
                "/documents/upload",
                files={"file": ("登录需求.md", "# 登录需求".encode(), "text/markdown")},
            )
        self.assertEqual(response.status_code, 201, response.text)
        document_id = response.json()["document_id"]
        _, content = self.store.read_source(document_id)
        self.assertEqual(content.decode(), "# 登录需求")

    def test_invalid_upload_is_rejected(self):
        response = self.client.post(
            "/documents/upload",
            files={"file": ("bad.exe", b"content", "application/octet-stream")},
        )
        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.json()["error"]["code"], "unsupported_format")

    def test_suite_preview_and_all_download_formats(self):
        suite = make_suite()
        self.store.save_suite(suite)
        with patch("case_agent.api.store", self.store):
            preview = self.client.get(f"/test-suites/{suite.suite_id}")
            json_download = self.client.get(f"/test-suites/{suite.suite_id}/download?format=json")
            md_download = self.client.get(f"/test-suites/{suite.suite_id}/download?format=md")
            xlsx_download = self.client.get(f"/test-suites/{suite.suite_id}/download?format=xlsx")
            xmind_download = self.client.get(f"/test-suites/{suite.suite_id}/download?format=xmind")
            capabilities = self.client.get("/documents/capabilities")
            invalid = self.client.get(f"/test-suites/{suite.suite_id}/download?format=xml")

        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.json()["cases"][0]["id"], "TC-001")
        self.assertEqual(json_download.status_code, 200)
        self.assertIn("第五次密码错误", md_download.content.decode())
        self.assertIn("attachment", xlsx_download.headers["content-disposition"])
        self.assertEqual(xmind_download.status_code, 200)
        self.assertEqual(xmind_download.headers["content-type"], "application/vnd.xmind.workbook")
        self.assertIn("filename=\"test-cases.xmind\"", xmind_download.headers["content-disposition"])
        self.assertIn(".xmind", xmind_download.headers["content-disposition"])
        self.assertEqual(capabilities.json()["exports"], ["xmind", "xlsx", "json", "md"])
        self.assertEqual(invalid.status_code, 400)

        workbook = load_workbook(io.BytesIO(xlsx_download.content))
        self.assertEqual(workbook.sheetnames, ["测试用例", "测试点", "待澄清问题"])
        self.assertEqual(workbook["测试用例"]["A2"].value, "TC-001")
        self.assertEqual(workbook["测试点"]["E2"].value, "连续五次密码错误后锁定账户 30 分钟。")

    def test_markdown_contains_step_level_expectations(self):
        markdown = suite_to_markdown(make_suite())
        self.assertIn("| 步骤 | 操作 | 预期结果 |", markdown)
        self.assertIn("第 5 次提交后提示账户锁定 30 分钟", markdown)


    def test_xmind_zip_contains_expected_hierarchy_and_priority_markers(self):
        base_suite = make_suite()
        cases = []
        for index, priority in enumerate(("P0", "P1", "P2", "P3"), 1):
            cases.append(
                base_suite.cases[0].model_copy(
                    update={"id": f"TC-{index:03d}", "priority": priority}
                )
            )
        suite = base_suite.model_copy(update={"cases": cases})
        payload = suite_to_xmind(suite)

        with zipfile.ZipFile(io.BytesIO(payload)) as workbook:
            self.assertEqual(
                set(workbook.namelist()),
                {"content.json", "metadata.json", "manifest.json"},
            )
            content = json.loads(workbook.read("content.json"))
            metadata = json.loads(workbook.read("metadata.json"))
            manifest = json.loads(workbook.read("manifest.json"))

        self.assertEqual(len(content), 1)
        self.assertEqual(content[0]["class"], "sheet")
        root = content[0]["rootTopic"]
        self.assertEqual(root["structureClass"], "org.xmind.ui.logic.right")
        self.assertEqual(root["title"], "登录需求.md - 测试套件")
        point = root["children"]["attached"][0]
        self.assertEqual(point["title"], "TP-001 连续失败锁定")
        self.assertIn("连续五次密码错误", point["notes"]["plain"]["content"])
        for index, case in enumerate(point["children"]["attached"], 1):
            self.assertEqual(case["markers"], [{"markerId": f"priority-{index}"}])
            self.assertEqual(case["labels"], ["反向"])
            step = case["children"]["attached"][0]
            self.assertTrue(step["title"].startswith("步骤 1："))
            self.assertTrue(
                step["children"]["attached"][0]["title"].startswith("预期：")
            )
        questions = root["children"]["attached"][-1]
        self.assertEqual(questions["title"], "待澄清问题（1）")
        self.assertEqual(metadata["creator"]["name"], "DeepAgents CaseAgent")
        self.assertEqual(
            manifest["file-entries"], {"content.json": {}, "metadata.json": {}}
        )

    def test_update_test_suite_persists_and_reflects_in_exports(self):
        suite = make_suite()
        self.store.save_suite(suite)
        updated_payload = {
            "points": [
                *suite.model_dump(mode="json")["points"],
                {
                    "id": "TP-002",
                    "title": "手动补充测试点",
                    "business_rule": "手机号验证码登录 60 秒内禁止重复发送",
                    "scenario": "频繁点击发送验证码",
                    "source_excerpt": "手动补充",
                    "source_chunk": 1,
                },
            ],
            "cases": [
                *suite.model_dump(mode="json")["cases"],
                {
                    "id": "TC-002",
                    "point_id": "TP-002",
                    "title": "60秒内重复发送验证码被拦截",
                    "priority": "P0",
                    "category": "boundary",
                    "preconditions": ["未登录且手机号有效"],
                    "test_data": ["13800138000"],
                    "steps": [
                        {
                            "action": "连续两次点击获取验证码按钮",
                            "expected_result": "第二次请求被按钮倒计时拦截且返回 429 频率限制提示",
                        }
                    ],
                    "assumptions": [],
                },
            ],
            "open_questions": ["是否支持语音验证码兜底？", "  "],
        }
        with patch("case_agent.api.store", self.store):
            res = self.client.put(
                f"/test-suites/{suite.suite_id}",
                json=updated_payload,
            )
            fetched = self.client.get(f"/test-suites/{suite.suite_id}")
            xmind_res = self.client.get(
                f"/test-suites/{suite.suite_id}/download?format=xmind"
            )
            xlsx_res = self.client.get(
                f"/test-suites/{suite.suite_id}/download?format=xlsx"
            )

        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(len(body["suite"]["points"]), 2)
        self.assertEqual(len(body["suite"]["cases"]), 2)
        self.assertEqual(body["suite"]["open_questions"], ["是否支持语音验证码兜底？"])
        self.assertIn("quality_score", body["audit_summary"])
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["cases"][1]["id"], "TC-002")

        with zipfile.ZipFile(io.BytesIO(xmind_res.content)) as workbook:
            content = json.loads(workbook.read("content.json"))
        point_titles = [
            item["title"] for item in content[0]["rootTopic"]["children"]["attached"]
        ]
        self.assertIn("TP-002 手动补充测试点", point_titles)

        xlsx = load_workbook(io.BytesIO(xlsx_res.content))
        self.assertEqual(xlsx["测试用例"]["A3"].value, "TC-002")

    def test_update_test_suite_rejects_broken_point_reference_and_duplicates(self):
        suite = make_suite()
        self.store.save_suite(suite)
        base = suite.model_dump(mode="json")

        broken = {
            "points": base["points"],
            "cases": [{**base["cases"][0], "point_id": "TP-999"}],
            "open_questions": [],
        }
        dup_case = {
            "points": base["points"],
            "cases": [base["cases"][0], base["cases"][0]],
            "open_questions": [],
        }
        with patch("case_agent.api.store", self.store):
            res_broken = self.client.put(f"/test-suites/{suite.suite_id}", json=broken)
            res_dup = self.client.put(f"/test-suites/{suite.suite_id}", json=dup_case)
            res_missing = self.client.put(
                "/test-suites/suite_00000000000000000000000000000000",
                json={"points": [], "cases": [], "open_questions": []},
            )

        self.assertEqual(res_broken.status_code, 400)
        self.assertEqual(res_broken.json()["error"]["code"], "invalid_point_ref")
        self.assertEqual(res_dup.status_code, 400)
        self.assertEqual(res_dup.json()["error"]["code"], "duplicate_case_id")
        self.assertEqual(res_missing.status_code, 404)

    def test_run_logs_redacts_secrets_and_serves_api_and_download(self):
        from case_agent.services.run_logs import RunLogStore, redact_secrets

        log_store = RunLogStore(self.temporary.name)
        run_id = "call_test_run_001"
        log_store.start_run(run_id, tool="generate_test_cases", title="快递鸟文档.pdf")
        log_store.append(
            level="WARN",
            event="llm_retry",
            message="重试请求：Authorization: Bearer secret_token_987654321 sk-1234567890abcdef",
            run_id=run_id,
            stage="generating",
            span="generate.batch.18",
            attributes={"api_key": "sk-topsecret99999", "batch": 18, "status_code": 429},
        )
        log_store.finish_run(
            run_id,
            status="error",
            elapsed_ms=135000,
            failed_stage="generating",
            error_code="llm_unavailable",
            error_summary="RateLimitError (HTTP 429)",
            checkpoint_progress="测试点 382 个，已完成 17/128 批",
        )

        self.assertNotIn("sk-1234567890abcdef", redact_secrets("key=sk-1234567890abcdef"))
        with patch("case_agent.api.log_store", log_store):
            runs_res = self.client.get("/logs/runs")
            detail_res = self.client.get(f"/logs/runs/{run_id}")
            download_res = self.client.get(f"/logs/runs/{run_id}?download=1")
            server_res = self.client.get("/logs/server?level=WARN")
            missing_res = self.client.get("/logs/runs/nonexistent_run")

        self.assertEqual(runs_res.status_code, 200)
        self.assertEqual(runs_res.json()["runs"][0]["run_id"], run_id)
        self.assertEqual(runs_res.json()["runs"][0]["checkpoint_progress"], "测试点 382 个，已完成 17/128 批")

        self.assertEqual(detail_res.status_code, 200)
        body = detail_res.json()
        entry = body["entries"][0]
        self.assertNotIn("sk-1234567890abcdef", entry["message"])
        self.assertNotIn("secret_token_987654321", entry["message"])
        self.assertEqual(entry["attributes"]["api_key"], "[REDACTED]")
        self.assertEqual(entry["attributes"]["batch"], 18)

        self.assertEqual(download_res.status_code, 200)
        self.assertIn("attachment", download_res.headers["content-disposition"])
        self.assertIn("generate.batch.18", download_res.text)
        self.assertNotIn("sk-1234567890abcdef", download_res.text)

        self.assertEqual(server_res.status_code, 200)
        self.assertEqual(len(server_res.json()["entries"]), 1)
        self.assertEqual(missing_res.status_code, 404)


if __name__ == "__main__":
    unittest.main()
