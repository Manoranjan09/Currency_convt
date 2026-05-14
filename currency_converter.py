from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain_core.tools import (
    tool,
    InjectedToolArg
)

from langchain_core.messages import (
    HumanMessage,
    ToolMessage
)

from typing import Annotated

from langchain.agents import (
    initialize_agent,
    AgentType
)

import requests

import json


# ================================
# LOAD ENV VARIABLES
# ================================

load_dotenv()


# ================================
# INITIALIZE GROQ LLM
# ================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile"
)


# ================================
# TOOL 1 : GET CONVERSION FACTOR
# ================================

@tool
def get_conversion_factor(
    base_currency: str,
    target_currency: str
) -> float:
    """
    Fetches currency conversion factor between base currency and target currency
    """

    url = f"https://v6.exchangerate-api.com/v6/c754eab14ffab33112e380ca/pair/{base_currency}/{target_currency}"

    response = requests.get(url)

    return response.json()


# ================================
# TOOL 2 : CONVERT CURRENCY
# ================================

@tool
def convert(
    base_currency_value: int,
    conversion_rate: Annotated[float, InjectedToolArg]
) -> float:
    """
    Converts base currency value into target currency value
    """

    return base_currency_value * conversion_rate


# ================================
# TOOL DETAILS
# ================================

print(convert.args)
# ================================
# TEST TOOL 1
# ================================

print(
    get_conversion_factor.invoke({
        "base_currency": "USD",
        "target_currency": "INR"
    })
)

# ================================
# TEST TOOL 2
# ================================

print(
    convert.invoke({
        "base_currency_value": 10,
        "conversion_rate": 85.16
    })
)


# ================================
# TOOL BINDING
# ================================

llm_with_tools = llm.bind_tools([
    get_conversion_factor,
    convert
])


# ================================
# USER QUERY
# ================================

messages = [
    HumanMessage(
        content="""
        What is the conversion factor between INR and USD,
        and based on that can you convert 10 INR to USD
        """
    )
]


# ================================
# LLM TOOL CALL
# ================================

ai_message = llm_with_tools.invoke(messages)

messages.append(ai_message)

print(ai_message.tool_calls)


# ================================
# EXECUTE TOOLS
# ================================

for tool_call in ai_message.tool_calls:

    # Tool 1
    if tool_call["name"] == "get_conversion_factor":

        tool_message1 = get_conversion_factor.invoke(
            tool_call["args"]
        )

        conversion_rate = tool_message1["conversion_rate"]

        messages.append(
            ToolMessage(
                content=str(tool_message1),
                tool_call_id=tool_call["id"]
            )
        )

    # Tool 2
    if tool_call["name"] == "convert":

        tool_call["args"]["conversion_rate"] = conversion_rate

        tool_message2 = convert.invoke(
            tool_call["args"]
        )

        messages.append(
            ToolMessage(
                content=str(tool_message2),
                tool_call_id=tool_call["id"]
            )
        )


# ================================
# FINAL RESPONSE
# ================================

final_response = llm_with_tools.invoke(messages)

print(final_response.content)


# ================================
# AGENT INITIALIZATION
# ================================

agent_executor = initialize_agent(

    tools=[
        get_conversion_factor,
        convert
    ],

    llm=llm,

    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,

    verbose=True
)


# ================================
# RUN AGENT
# ================================

response = agent_executor.invoke(
    "Convert 1 USD to INR"
)

print(response)