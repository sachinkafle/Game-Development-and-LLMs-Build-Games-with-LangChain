# Python file to serve as the frontend (no deprecation warnings)

import streamlit as st
from streamlit_chat import message
from dotenv import load_dotenv, find_dotenv

# LangChain (modern LCEL stack)
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories.streamlit import (
    StreamlitChatMessageHistory,
)

# --- Setup ---
load_dotenv(find_dotenv())

st.set_page_config(page_title="LangChain ChatBot", page_icon=":robot:")
st.header("LangChain ChatBot")

# Streamlit-backed chat history
msgs = StreamlitChatMessageHistory(key="special_app_key")

# Prompt: system + prior history + latest human input
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an AI chatbot having a conversation with a human."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{human_input}"),
    ]
)

# Model + parser
llm = ChatOpenAI(model="gpt-4o-mini")
chain = prompt | llm | StrOutputParser()

# Wire the chain to use our Streamlit chat history
def get_history(session_id: str):
    # We only keep a single session via StreamlitChatMessageHistory
    return msgs

chat = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="human_input",
    history_messages_key="history",
)

# --- Minimal session state for input wiring ---
if "user_input" not in st.session_state:
    st.session_state.user_input = ""
if "widget_input" not in st.session_state:
    st.session_state.widget_input = ""

def submit():
    st.session_state.user_input = st.session_state.widget_input
    st.session_state.widget_input = ""

st.text_input("You:", key="widget_input", on_change=submit)

# --- Handle a new user message ---
if st.session_state.user_input:
    _ = chat.invoke(
        {"human_input": st.session_state.user_input},
        config={"configurable": {"session_id": "default"}},
    )
    st.session_state.user_input = ""

# --- Render the conversation from history ---
for m in msgs.messages:
    if isinstance(m, HumanMessage):
        message(m.content, is_user=True)
    elif isinstance(m, AIMessage):
        message(m.content)
    else:
        # Fallback for other message types (e.g., System/Tool if ever present)
        message(m.content)
