import asyncio
import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import streamlit as st

# LangGraph / LangChain core
from langgraph.graph import StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage

# Ollama async client
import ollama  # pip install ollama

# ----------------------------
# Constants & Configuration
# ----------------------------

END_KEYWORDS = {"quit", "exit", "bye", "goodbye", "stop", "end"}
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "deepseek-r1:8b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# ----------------------------
# State Schema for LangGraph
# ----------------------------

@dataclass
class BotState:
    messages: List[BaseMessage]
    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    years_experience: Optional[str] = None
    desired_positions: Optional[str] = None
    current_location: Optional[str] = None
    tech_stack: Optional[str] = None
    status: str = "collecting_info"
    last_field_requested: Optional[str] = None
    error: Optional[str] = None


# ----------------------------
# Prompt Templates
# ----------------------------

SYSTEM_INSTRUCTIONS = """You are a candidate screening assistant. 
Purpose:
- Greet the candidate and explain you will collect details, then generate tailored technical questions based on tech stack.
- Collect step-by-step: Full Name, Email Address, Phone Number, Years of Experience, Desired Position(s), Current Location, Tech Stack.
- Validate email and phone at a basic level.
- Confirm tech stack before generating 3–5 technical questions per technology.
- End politely if quit keywords are used.
"""

COLLECTOR_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_INSTRUCTIONS),
    MessagesPlaceholder(variable_name="messages"),
    ("system", "Current structured info: {structured}\nCurrent status: {status}\nLast requested: {last_field}\n"),
])

QUESTION_GEN_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", "You will now generate technical questions based on the candidate's declared tech stack."),
    ("system", "Candidate tech stack: {tech_stack}\nCandidate experience(years): {years_experience}\nDesired positions: {desired_positions}\n"),
    ("system", "Requirements:\n- For each listed technology, output 3-5 concise technical questions.\n- Format:\nTechnology: <name>\n1) ...\n2) ...\n3) ...\n(Up to 5)\n"),
    MessagesPlaceholder(variable_name="messages")
])

# ----------------------------
# Utility Validators
# ----------------------------

def looks_like_email(s: str) -> bool:
    return ("@" in s) and ("." in s) and (" " not in s)

def looks_like_phone(s: str) -> bool:
    digits = "".join(ch for ch in s if ch.isdigit())
    return 7 <= len(digits) <= 15

# ----------------------------
# Ollama Streaming
# ----------------------------

async def ollama_chat_stream(messages: List[Dict[str, str]], model: str):
    client = ollama.AsyncClient(host=OLLAMA_BASE_URL)
    stream = await client.chat(
        model=model,
        messages=messages,
        stream=True,
        options={"temperature": 0.2}
    )
    async for chunk in stream:
        content = chunk.get("message", {}).get("content") or chunk.get("response")
        if content:
            yield content

# ----------------------------
# Agent Nodes (LangGraph)
# ----------------------------

def structured_view(state: BotState) -> str:
    return (
        f"Full Name: {state.full_name}\n"
        f"Email: {state.email}\n"
        f"Phone: {state.phone}\n"
        f"Years of Experience: {state.years_experience}\n"
        f"Desired Positions: {state.desired_positions}\n"
        f"Current Location: {state.current_location}\n"
        f"Tech Stack: {state.tech_stack}\n"
    )

async def collector_node(state: BotState) -> Dict[str, Any]:
    if state.messages and isinstance(state.messages[-1], HumanMessage):
        text = state.messages[-1].content.strip().lower()
        if any(k in text for k in END_KEYWORDS):
            response = "Thanks for the conversation. We’ll be in touch. Goodbye."
            return {"messages": [AIMessage(content=response)], "status": "done"}

    if state.last_field_requested and isinstance(state.messages[-1], HumanMessage):
        raw = state.messages[-1].content.strip()
        if state.last_field_requested == "email":
            if looks_like_email(raw):
                state.email = raw
            else:
                return {"messages": [AIMessage(content="Invalid email. Please enter again.")]}
        elif state.last_field_requested == "phone":
            if looks_like_phone(raw):
                state.phone = raw
            else:
                return {"messages": [AIMessage(content="Invalid phone. Please enter again.")]}
        elif state.last_field_requested == "full_name":
            state.full_name = raw
        elif state.last_field_requested == "years_experience":
            state.years_experience = raw
        elif state.last_field_requested == "desired_positions":
            state.desired_positions = raw
        elif state.last_field_requested == "current_location":
            state.current_location = raw
        elif state.last_field_requested == "tech_stack":
            state.tech_stack = raw
        state.last_field_requested = None

    if not state.full_name:
        state.last_field_requested = "full_name"
        return {"messages": [AIMessage(content="Welcome! What is your full name?")]}
    if not state.email:
        state.last_field_requested = "email"
        return {"messages": [AIMessage(content="What is your email address?")]}
    if not state.phone:
        state.last_field_requested = "phone"
        return {"messages": [AIMessage(content="What is your phone number?")]}
    if not state.years_experience:
        state.last_field_requested = "years_experience"
        return {"messages": [AIMessage(content="Years of experience?")]}
    if not state.desired_positions:
        state.last_field_requested = "desired_positions"
        return {"messages": [AIMessage(content="What position(s) are you interested in?")]}
    if not state.current_location:
        state.last_field_requested = "current_location"
        return {"messages": [AIMessage(content="Current location (City, Country)?")]}
    if not state.tech_stack:
        state.last_field_requested = "tech_stack"
        return {"messages": [AIMessage(content="Please list your tech stack (comma-separated).")]}
    if state.status == "collecting_info":
        state.status = "awaiting_stack"
        return {"messages": [AIMessage(content=f"Confirm your tech stack: {state.tech_stack}. Reply 'yes' to proceed or update.")]}
    if state.status == "awaiting_stack" and isinstance(state.messages[-1], HumanMessage):
        txt = state.messages[-1].content.strip().lower()
        if txt in {"yes", "y", "confirm"}:
            state.status = "generating_questions"
            return {"messages": [AIMessage(content="Generating technical questions...")]}
        if txt not in {"no"}:
            state.tech_stack = state.messages[-1].content.strip()
            return {"messages": [AIMessage(content=f"Updated. Confirm: {state.tech_stack}. Reply 'yes' to proceed.")]}
        return {"messages": [AIMessage(content="Please reply 'yes' to confirm or update.")]}
    return {"messages": []}

async def question_node(state: BotState) -> Dict[str, Any]:
    prompt = QUESTION_GEN_TEMPLATE.format_messages(
        tech_stack=state.tech_stack or "",
        years_experience=state.years_experience or "",
        desired_positions=state.desired_positions or "",
        messages=state.messages
    )
    llm_messages = []
    for m in prompt:
        role = "user"
        if m.type == "system":
            role = "system"
        elif m.type == "human":
            role = "user"
        elif m.type == "ai":
            role = "assistant"
        llm_messages.append({"role": role, "content": m.content})

    try:
        full_text = ""
        with st.chat_message("assistant"):
            placeholder = st.empty()
            async for chunk in ollama_chat_stream(llm_messages, OLLAMA_MODEL):
                full_text += chunk
                placeholder.write(full_text)
        state.status = "done"
        return {"messages": [AIMessage(content=full_text)], "status": "done"}
    except Exception as e:
        return {"messages": [AIMessage(content=f"Error generating questions: {e}")], "status": "done"}

# ----------------------------
# Build LangGraph
# ----------------------------

def build_graph():
    graph = StateGraph(state_schema=BotState)
    graph.add_node("collector", collector_node)
    graph.add_node("question_gen", question_node)
    graph.set_entry_point("collector")
    def edge_router(state: BotState):
        if state.status == "generating_questions":
            return "question_gen"
        return "collector"
    graph.add_conditional_edges("collector", edge_router)
    graph.compile(checkpointer=InMemorySaver())
    return graph

GRAPH = build_graph()

# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(page_title="Candidate Screening Chatbot", page_icon="🤖", layout="centered")
st.title("Candidate Screening Chatbot 🤖")
st.caption("Collects details and generates tailored technical questions.")

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages: List[BaseMessage] = []
if "bot_state" not in st.session_state:
    st.session_state.bot_state = BotState(messages=[SystemMessage(content=SYSTEM_INSTRUCTIONS)])
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "thread-1"

for m in st.session_state.chat_messages:
    if isinstance(m, HumanMessage):
        with st.chat_message("user"):
            st.write(m.content)
    elif isinstance(m, AIMessage):
        with st.chat_message("assistant"):
            st.write(m.content)

col1, col2 = st.columns(2)
with col1:
    if st.button("End Conversation"):
        st.session_state.chat_messages.append(HumanMessage(content="bye"))
        st.rerun()
with col2:
    if st.button("Clear Chat"):
        st.session_state.chat_messages = []
        st.session_state.bot_state = BotState(messages=[SystemMessage(content=SYSTEM_INSTRUCTIONS)])
        st.rerun()

user_input = st.chat_input("Type your response...")
if user_input:
    user_msg = HumanMessage(content=user_input)
    st.session_state.chat_messages.append(user_msg)

async def run_step():
    state = st.session_state.bot_state
    combined = [SystemMessage(content=SYSTEM_INSTRUCTIONS)]
    combined.extend(st.session_state.chat_messages)
    state.messages = combined

    update = await collector_node(state)
    for k, v in update.items():
        if hasattr(state, k):
            setattr(state, k, v)
    for om in update.get("messages", []):
        st.session_state.chat_messages.append(om)
        with st.chat_message("assistant"):
            st.write(om.content)

    if state.status == "generating_questions":
        q_update = await question_node(state)
        for k, v in q_update.items():
            if hasattr(state, k):
                setattr(state, k, v)
        for qm in q_update.get("messages", []):
            st.session_state.chat_messages.append(qm)

    st.session_state.bot_state = state

async def main_async():
    await run_step()

asyncio.run(main_async())
