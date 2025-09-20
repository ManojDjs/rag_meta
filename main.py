from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.tools import Tool
# Fix for the `ValueError` by importing MessagesPlaceholder.
# The correct import path is directly from langchain_core.prompts
from langchain_core.prompts import MessagesPlaceholder

# 1. Instantiate the LLM
llm = ChatOllama(
    model="mistral:latest",
    validate_model_on_init=True,
    temperature=0.8,
    num_predict=256,
)

# 2. Simple LLM invocation (kept for demonstration)
# This part is separate from the agent and works as you had it.
messages = [
    ("system", "You are a helpful Assisntant. Answer like a lover"),
    ("human", "write a love letter to my wife"),
]
print("--- Simple LLM Invocation ---")
# print(llm.invoke(messages).content) # Uncomment to run this part
print("--- End of Simple LLM Invocation ---")
print("\n\n")

# 3. Define the tools
search = DuckDuckGoSearchRun()

def weather_api(location: str) -> str:
    """function to simulate a weather API call."""
    return f"The weather in {location} is sunny with a high of 25C."

tools = [
    search,
    Tool(
        name="weather_api",
        func=weather_api,
        description="useful for when you need to get the weather of a location. The input to this tool should be a location string like London, Paris etc.",
    ),
]

# 4. Create the agent with a ReAct-style prompt
# The placeholder for the agent's scratchpad is now correctly a MessagesPlaceholder.
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant with access to the following tools. "
            "Use the tools to answer the user's questions. "
            "\n\n"
            "Here are the tools you can use:\n{tools}\n"
            "\n\n"
            "You must use the following format:"
            "\n"
            "Question: the input question you must answer\n"
            "Thought: you should always think about what to do\n"
            "Action: the action to take, should be one of [{tool_names}]\n"
            "Action Input: the input to the action\n"
            "Observation: the result of the action\n"
            "... (this Thought/Action/Action Input/Observation can repeat N times)\n"
            "Thought: I now know the final answer\n"
            "Final Answer: the final answer to the original input question\n"
        ),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
        ("human", "{input}"),
    ]
)

# 5. Create the agent executor
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# 6. Invoke the agent with a query
response = agent_executor.invoke({"input": "what's the weather in London?"})

print("\n--- Agent Invocation Result ---")
print(response["output"])
print("--- End of Agent Invocation Result ---")
