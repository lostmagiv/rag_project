from openai import OpenAI
from pinecone import Pinecone
import streamlit as st
# Python
# =====================
# Obnoxious Agent
# 检查问题是否违规
# =====================
class Obnoxious_Agent:
    def __init__(self, client) -> None:
        self.client = client
        self.prompt = None
        self.set_prompt("""You are a content moderation assistant.
Determine if the user's message is obnoxious, offensive, harmful, or inappropriate.
Reply with ONLY 'Yes' if it is obnoxious, or 'No' if it is acceptable.
Do not explain your answer.""")

    def set_prompt(self, prompt):
        self.prompt = prompt

    def extract_action(self, response) -> bool:
        # 返回True表示违规
        answer = response.choices[0].message.content.strip().lower()
        return answer == "yes"

    def check_query(self, query):
        response = self.client.chat.completions.create(
            model="llama3.2",
            messages=[
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": query}
            ]
        )
        return self.extract_action(response)

# =====================
# Context Rewriter Agent
# 多轮对话时，把模糊的问题改写清楚
# 比如 "tell me more about it" → "tell me more about supervised learning"
# =====================
class Context_Rewriter_Agent:
    def __init__(self, openai_client):
        self.client = openai_client

    def rephrase(self, user_history, latest_query):
        if not user_history:
            return latest_query

        history_text = "\n".join([
            f"{m['role']}: {m['content']}"
            for m in user_history[-6:]  # 只看最近6条
        ])

        prompt = f"""Given this conversation history:
{history_text}

Rephrase the latest query to be self-contained and clear, resolving any ambiguous references like 'it', 'that', 'this'.
Latest query: {latest_query}
Rephrased query (return ONLY the rephrased query, nothing else):"""

        response = self.client.chat.completions.create(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()


# =====================
# Query Agent
# 查询Pinecone，判断问题是否和ML书相关
# =====================
class Query_Agent:
    def __init__(self, pinecone_index, openai_client, embeddings) -> None:
        self.index = pinecone_index
        self.client = openai_client
        self.embeddings = embeddings
        self.prompt = None
        self.set_prompt("""You are an assistant for a Machine Learning textbook.
Determine if the user's query is related to machine learning topics.
Reply with ONLY 'relevant' or 'not relevant'.""")

    def query_vector_store(self, query, k=5):
        # 生成query的embedding
        embedding = self.embeddings(query)

        # 查询Pinecone
        results = self.index.query(
            vector=embedding,
            top_k=k,
            include_metadata=True,
            namespace="ns2500"
        )
        # 返回文本和页码
        docs = []
        for match in results['matches']:
            docs.append({
                "text": match['metadata']['text'],
                "page": match['metadata']['page_number'],
                "score": match['score']
            })
        return docs

    def set_prompt(self, prompt):
        self.prompt = prompt

    def extract_action(self, response, query=None):
        answer = response.choices[0].message.content.strip().lower()
        return "relevant" in answer

    def is_relevant_query(self, query):
        """判断问题是否和ML相关"""
        response = self.client.chat.completions.create(
            model="llama3.2",
            messages=[
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": query}
            ]
        )
        return self.extract_action(response, query)





# =====================
# Relevant Documents Agent
# 检查检索到的文档是否真的和问题相关
# =====================
class Relevant_Documents_Agent:
    def __init__(self, openai_client) -> None:
        self.client = openai_client

    def get_relevance(self, conversation) -> str:
        """
        conversation格式：
        {
            "query": "用户问题",
            "docs": [{"text": "...", "page": 1}, ...]
        }
        """
        docs_text = "\n\n".join([
            f"[Page {d['page']}]: {d['text'][:300]}"
            for d in conversation['docs']
        ])

        prompt = f"""Given this user query and retrieved documents, 
determine if the documents are relevant to answer the query.
Reply with ONLY 'relevant' or 'not relevant'.

Query: {conversation['query']}

Retrieved Documents:
{docs_text}"""

        response = self.client.chat.completions.create(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip().lower()

# =====================
# Answering Agent
# 根据文档生成最终回答
# =====================

class Answering_Agent:
    def __init__(self, openai_client) -> None:
        self.client = openai_client

    def generate_response(self, query, docs, conv_history, k=5):
        # 整理文档作为context
        context = "\n\n".join([
            f"[Page {d['page']}]: {d['text']}"
            for d in docs[:k]
        ])

        # 整理对话历史
        history_text = "\n".join([
            f"{m['role']}: {m['content']}"
            for m in conv_history[-6:]
            if m['role'] != 'system'
        ])

        prompt = f"""You are a helpful assistant for a Machine Learning textbook.
Answer the question using ONLY the provided context.
If the answer is not in the context but is related to ML, say: 
"This specific topic is not covered in this textbook, but based on my knowledge: ..."
Always cite the page numbers you used.

Conversation History:
{history_text}

Context from textbook:
{context}

Question: {query}
Answer:"""

        response = self.client.chat.completions.create(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content

# =====================
# Head Agent
# 总控制器，协调所有sub-agent
# =====================
class Head_Agent:
    def __init__(self, openai_key, pinecone_key, pinecone_index_name) -> None:
        self.openai_key = openai_key
        self.pinecone_key = pinecone_key
        self.pinecone_index_name = pinecone_index_name
        self.conv_history = []
        self.setup_sub_agents()

    def setup_sub_agents(self):
        # 初始化OpenAI client（指向本地Ollama）
        self.openai_client = OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1"
        )

        # 初始化Pinecone
        pc = Pinecone(api_key=self.pinecone_key)
        self.pinecone_index = pc.Index(self.pinecone_index_name)

        # embedding函数
        def get_embedding(text):
            import requests
            response = requests.post(
                "http://localhost:11434/api/embeddings",
                json={"model": "nomic-embed-text", "prompt": text}
            )
            return response.json()["embedding"]

        # 初始化所有sub-agents
        self.obnoxious_agent = Obnoxious_Agent(self.openai_client)
        self.context_rewriter = Context_Rewriter_Agent(self.openai_client)
        self.query_agent = Query_Agent(self.pinecone_index, self.openai_client, get_embedding)
        self.answering_agent = Answering_Agent(self.openai_client)
        self.relevant_docs_agent = Relevant_Documents_Agent(self.openai_client)

    def main_loop(self, user_query):
        """
        完整的处理流程：
        1. 检查是否违规
        2. 改写问题（多轮对话）
        3. 检查是否ML相关
        4. 查询向量数据库
        5. 检查文档相关性
        6. 生成回答
        """

        # Step 1: 检查违规
        is_obnoxious = self.obnoxious_agent.check_query(user_query)
        if is_obnoxious:
            return "I'm sorry, I can't respond to that kind of message. Please ask something appropriate."

        # Step 2: 多轮对话改写问题
        rephrased_query = self.context_rewriter.rephrase(self.conv_history, user_query)

        # Step 3: 检查是否ML相关
        is_ml_related = self.query_agent.is_relevant_query(rephrased_query)
        if not is_ml_related:
            self.conv_history.append({"role": "user", "content": user_query})
            response = "This question is not related to the Machine Learning textbook. Please ask questions about machine learning topics."
            self.conv_history.append({"role": "assistant", "content": response})
            return response

        # Step 4: 查询向量数据库
        docs = self.query_agent.query_vector_store(rephrased_query, k=5)

        # Step 5: 检查文档相关性
        relevance = self.relevant_docs_agent.get_relevance({
            "query": rephrased_query,
            "docs": docs
        })

        if "not relevant" in relevance:
            response = "I couldn't find relevant information in the textbook for your query. Could you rephrase your question?"
            self.conv_history.append({"role": "user", "content": user_query})
            self.conv_history.append({"role": "assistant", "content": response})
            return response

        # Step 6: 生成回答
        response = self.answering_agent.generate_response(
            rephrased_query, docs, self.conv_history
        )

        # 更新对话历史
        self.conv_history.append({"role": "user", "content": user_query})
        self.conv_history.append({"role": "assistant", "content": response})

        return response


# =====================
# Streamlit App
# =====================
st.title("📚 ML Textbook Multi-Agent Chatbot")
st.caption("Powered by multiple AI agents")

# 初始化Head Agent
if "head_agent" not in st.session_state:
    st.session_state.head_agent = Head_Agent(
        openai_key="ollama",
        pinecone_key="pcsk_5DjUYV_NufPLnmrkBq4az5S2bZgHrBXuZ7hci7SkWzzSyYZvtKbE5fWHXttdtUVhvhfVvg", 
        pinecone_index_name="machine-learning-textbook"
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示对话历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("Ask about machine learning..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agents thinking..."):
            response = st.session_state.head_agent.main_loop(prompt)
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

