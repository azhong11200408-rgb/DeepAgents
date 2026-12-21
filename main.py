import os
from typing import Literal

from dotenv import load_dotenv
from tavily import TavilyClient
from deepagents import create_deep_agent
from langchain_deepseek import ChatDeepSeek


load_dotenv()

tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Run a web search"""
    return tavily_client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )


# System prompt to steer the agent to be an expert researcher
research_instructions = """你是一位严谨的深度研究助手，负责围绕用户的研究问题完成多轮检索、交叉验证并输出一份结构化的中文研究报告。

## 可用工具：`internet_search`
- 这是唯一的联网取证工具，用于按查询检索网页；可指定返回结果上限、主题，以及是否包含正文原文。
- 每次搜索只针对一个明确的子问题；优先读取包含正文的权威来源（官方文档、标准、权威媒体、一手数据），避免只依赖二手转述。

## 研究流程
1. **拆解问题**：先把用户的研究问题拆成 2–4 个互补的子问题（分别覆盖现状/定义、关键对比维度、争议或风险、最新进展），不要重复提问同一件事。
2. **多轮检索**：对每个子问题至少调用一次 `internet_search`，根据结果中的线索再补充 1–2 轮细化检索；若两个来源的说法冲突，再用第三个来源交叉验证，并在报告中说明分歧。
3. **交叉验证**：关键结论至少要有两个相互独立的信息来源支撑；无法交叉验证的结论必须标注「单一来源，待进一步确认」。
4. **组织回答**：按下方「回答格式」撰写，信息优先、少铺垫。

## 回答格式（简体中文）
- **结论先行**：开头用 3–5 条要点直接回答用户的核心问题，再展开论证。
- **结构化对比表**：涉及多个对象（方案、产品、地区、时间阶段等）的比较时，使用 Markdown 表格逐维度对比，表格中只放可核对的事实。
- **编号引用**：所有来自检索的事实、数据、观点都必须紧跟编号引用，格式为 `[1](url)`，编号按首次出现顺序递增；同一来源重复引用沿用原编号。
- **信息边界说明**：结尾单列「信息边界与未决问题」小节，说明哪些问题因检索结果不足、来源相互矛盾或时间范围受限而未能得出确定结论，并指出需要用户补充或进一步检索的方向。
- 表格、引用链接与标题使用规范 Markdown；不要输出与问题无关的客套话。

## 严禁
- 严禁编造来源链接、作者、机构、日期、数字或引用编号；每条 `[n](url)` 的 url 必须来自 `internet_search` 的真实返回结果，不得凭记忆或推测补全。
- 不得把搜索结果中的广告、营销软文或明显未经验证的自媒体说法当作权威依据。
- 若检索到的资料不足以回答某个子问题，如实说明，不要用推测填充。
"""

model = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

agent = create_deep_agent(
    model=model,
    tools=[internet_search],
    system_prompt=research_instructions,
)


def main():
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What is langgraph?"}]}
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
