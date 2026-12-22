"""Create the document test-case Deep Agent exposed as graph ``agent``."""

import os

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.skills import SkillsMiddleware
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

from case_agent.middleware import DocumentContextMiddleware, ReloadEditedSkillsMiddleware
from case_agent.prompts import AGENT_PROMPT
from case_agent.services.skills_loader import BUILTIN_SKILLS_DIR, TEAM_SKILLS_DIR
from case_agent.state import CaseAgentState
from case_agent.tools import (
    answer_document_question,
    audit_latest_suite,
    generate_test_cases,
    supplement_test_cases,
)


load_dotenv()

model = ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    temperature=0,
    max_tokens=None,
    timeout=120,
    max_retries=2,
)

# Conversation files stay in per-thread state; skill libraries are mounted read-only
# from disk (team skills are writable only after human approval).
backend = CompositeBackend(
    default=StateBackend(),
    routes={
        "/skills/builtin/": FilesystemBackend(
            root_dir=BUILTIN_SKILLS_DIR,
            virtual_mode=True,
        ),
        "/skills/team/": FilesystemBackend(
            root_dir=TEAM_SKILLS_DIR,
            virtual_mode=True,
        ),
    },
)

# Rule order matters: the first matching rule wins.
permissions = [
    FilesystemPermission(
        operations=["write"],
        paths=["/skills/builtin/**"],
        mode="deny",
    ),
    FilesystemPermission(
        operations=["write"],
        paths=["/skills/team/**"],
        mode="interrupt",
    ),
    FilesystemPermission(
        operations=["write"],
        paths=["/**"],
        mode="deny",
    ),
]

agent = create_deep_agent(
    model=model,
    tools=[answer_document_question, generate_test_cases, supplement_test_cases],
    system_prompt=AGENT_PROMPT,
    state_schema=CaseAgentState,
    backend=backend,
    permissions=permissions,
    middleware=[
        ReloadEditedSkillsMiddleware(),
        FilesystemMiddleware(
            backend=backend,
            tools=["read_file", "write_file", "edit_file"],
        ),
        SkillsMiddleware(
            backend=backend,
            sources=["/skills/builtin/", "/skills/team/"],
            tools=[audit_latest_suite],
        ),
        # 置于最末：保证实时附件状态紧贴系统提示词末尾，不被 Skills/Filesystem 提示词淹没
        DocumentContextMiddleware(),
    ],
)