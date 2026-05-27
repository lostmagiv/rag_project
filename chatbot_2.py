

import streamlit as st
from openai import OpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import OllamaEmbeddings
from pinecone import Pinecone

# ---- 初始化客户端 ----
client = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1"
)

# ---- 连接Pinecone ----
PINECONE_API_KEY = "pcsk_5DjUYV_NufPLnmrkBq4az5S2bZgHrBXuZ7hci7SkWzzSyYZvtKbE5fWHXttdtUVhvhfVvg" 
INDEX_NAME = "machine-learning-textbook"

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)

vectorstore = PineconeVectorStore(
    index=index,
    embedding=embeddings,
    text_key="text",
    namespace="ns2500"
)

# ---- 从Pinecone检索相关内容 ----
def retrieve_context(query: str, top_k: int = 5):
    results = vectorstore.similarity_search(query, k=top_k)
    if not results:
        return None, []
    context = "\n\n".join([f"[Page {int(doc.metadata['page_number'])}]: {doc.page_content}" for doc in results])
    sources = [int(doc.metadata['page_number']) for doc in results]
    return context, sources

# ---- 构建prompt ----
def build_prompt(query: str, context: str, chat_history: list):
    history_text = ""
    for msg in chat_history[-6:]:  # 只保留最近6条历史
        if msg["role"] != "system":
            history_text += f"{msg['role']}: {msg['content']}\n"

    return f"""You are a helpful assistant for a machine learning textbook.

You have access to content from the textbook as context below.

INSTRUCTIONS:
1. If the question can be answered using the context, answer it based on the context and cite the page numbers.
2. If the question is somewhat related to machine learning but NOT in the context, say: "This specific topic is not covered in this PDF. However, based on my general knowledge: ..." and answer from your own knowledge.
3. If the question is completely unrelated to machine learning (e.g. cooking, sports, finance), say: "This question cannot be answered through this PDF as it is unrelated to machine learning."

Context from textbook:
{context}

Conversation history:
{history_text}

User question: {query}

Answer:"""

# ---- Streamlit UI ----
st.title("📚 Machine Learning Textbook Chatbot")
st.caption("Ask me anything about the ML textbook!")

# 初始化session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "model" not in st.session_state:
    st.session_state.model = "llama3.2"

# 显示聊天历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("Ask a question about machine learning..."):

    # 显示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 检索PDF内容
    with st.spinner("Searching textbook..."):
        context, sources = retrieve_context(prompt)

    # 生成回答
    with st.chat_message("assistant"):
        full_prompt = build_prompt(prompt, context, st.session_state.messages)

        response = client.chat.completions.create(
            model=st.session_state.model,
            messages=[{"role": "user", "content": full_prompt}]
        )
        answer = response.choices[0].message.content

        st.markdown(answer)

        # 显示来源页码
        if sources:
            st.caption(f"📄 Sources: Page {', '.join(str(s) for s in set(sources))}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
