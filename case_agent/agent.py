"""Create the document test-case Deep Agent exposed as graph ``agent``."""

import os

from deepagents import create_deep_agent
from deepagents.middleware.filesystem import FilesystemMiddleware
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

from case_agent.middleware import DocumentContextMiddleware
from case_agent.prompts import AGENT_PROMPT
from case_agent.state import CaseAgentState
from case_agent.tools import answer_document_question, generate_test_cases


load_dotenv()

model = ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    temperature=0,
    max_tokens=None,
    timeout=120,
    max_retries=2,
)

agent = create_deep_agent(
    model=model,
    tools=[answer_document_question, generate_test_cases],
    system_prompt=AGENT_PROMPT,
    state_schema=CaseAgentState,
    middleware=[
        DocumentContextMiddleware(),
        # No filesystem writes or shell are needed for this use case.
        FilesystemMiddleware(tools=["read_file"]),
    ],
)
