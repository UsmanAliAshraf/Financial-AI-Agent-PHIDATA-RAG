from phi.agent import Agent
from phi.model.groq import Groq
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo
## import openai
import os

from dotenv import load_dotenv
load_dotenv()

## openai.api_key=os.getenv("OPENAI_API_KEY")


## web search agent

web_Search_agent=Agent(
    name="Web Search Agent",
    role="Search the web for information",
    model=Groq(id="openai/gpt-oss-20b"),
    tools=[DuckDuckGo()],
    instructions="Always include sources",
    show_tool_calls=True,
    markdown=True

)

## financial agent
finance_agent=Agent(
    name="Finance AI Agent",
    model=Groq(id="openai/gpt-oss-20b"),
    tools=[YFinanceTools(
        stock_price=True,
        analyst_recommendations=True,
        stock_fundamentals=True,
        company_news=True
    )],
    instructions="Use Tables to display data ",
    show_tool_calls=True,
    markdown=True
)

# multi agent
multi_ai_agent=Agent(
    team=[web_Search_agent, finance_agent],
    model=Groq(id="openai/gpt-oss-20b"),
    instructions=["Always include sources", "Use Tables to display data"],
    show_tool_calls=True,
    markdown=True
)

multi_ai_agent.print_response("Summarize analyst recommendations and share the latest news for NVIDIA")