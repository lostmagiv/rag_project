
import streamlit as st
from openai import OpenAI

st.title("Mini Project 2: Streamlit Chatbot")

# 连接本地Ollama（不用OpenAI API Key）
client = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1"
)

# 获取对话历史（Part 3会用到）
def get_conversation() -> str:
    conversation = ""
    for msg in st.session_state.messages:
        conversation += f"{msg['role']}: {msg['content']}\n"
    return conversation

# 初始化session state
if "openai_model" not in st.session_state:
    st.session_state.openai_model = "llama3.2"

if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史聊天记录
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 等待用户输入
if prompt := st.chat_input("What would you like to chat about?"):

    # 把用户消息加入历史
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)

    # 生成AI回复
    with st.chat_message("assistant"):
        response = client.chat.completions.create(
            model=st.session_state.openai_model,
            messages=st.session_state.messages  # 发送完整历史
        )
        answer = response.choices[0].message.content
        st.markdown(answer)

    # 把AI回复加入历史
    st.session_state.messages.append({"role": "assistant", "content": answer})
