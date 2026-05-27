# Mini Project 2 — RAG + Multi-Agent Chatbot 项目说明

基于一本机器学习教材（`machine-learning.pdf`）构建的智能问答系统，分 4 个 Part 实现，从最简单的对话到多 Agent 协作再到自动化评估。

---

## 整体技术栈

| 类别 | 工具 |
|------|------|
| PDF 解析 | `PyMuPDFLoader`（LangChain） |
| 文本切分 | `RecursiveCharacterTextSplitter`（LangChain） |
| 向量嵌入 | `nomic-embed-text`（本地 Ollama）/ `text-embedding-3-small`（OpenAI） |
| 向量数据库 | Pinecone（Serverless，AWS us-east-1） |
| LLM | `llama3.2`（本地 Ollama） |
| 前端界面 | Streamlit |
| 数据处理 | Pandas、Regex |
| LangChain 集成 | `langchain_pinecone`、`langchain_community` |

---

## Part 1 — 数据预处理 & 向量入库

> 文件：`Mini Project 2 Part 1 and 2.ipynb`（Task 1–4）

### Step 1：加载 PDF

用 `PyMuPDFLoader` 读取 `machine-learning.pdf`，提取每一页的文本内容和页码，存入列表。

### Step 2：文本切块（Chunking）

用 `RecursiveCharacterTextSplitter` 把每页长文本切成小块：

- `chunk_size = 500 / 1000 / 2500`（三种粒度对比）
- `chunk_overlap = 50`（相邻块之间保留重叠，避免跨块上下文丢失）
- 跨页拼接：把前一页结尾拼到当前页开头，再切分，防止页面边界截断语义

### Step 3：生成向量嵌入

对每个文本块做预处理（去换行、去标点、合并多余空格），然后调用 Ollama 本地运行的 `nomic-embed-text` 模型生成 768 维向量，存入 DataFrame。

### Step 4：上传 Pinecone

初始化 Pinecone 客户端，创建索引（cosine 相似度度量），按 100 条一批将向量连同元数据（`text`、`page_number`）批量上传。三种 chunk size 分别存入不同 namespace：`ns500`、`ns1000`、`ns2500`。

---

## Part 2 — RAG 问答 + Streamlit 界面

> 文件：`Mini Project 2 Part 1 and 2.ipynb`（Task 5–7）、`chatbot.py`、`chatbot_2.py`

### Step 5：向量检索

用 `PineconeVectorStore.similarity_search()` 对用户问题做语义检索，返回 top-5 最相关文档块（含页码）。

### Step 6：RAG 回答生成

把检索到的文档拼成 context，连同对话历史和用户问题构建 prompt，发给本地 `llama3.2` 生成回答。Prompt 设计了三层策略：

1. 如果 context 里有答案 → 引用原文并标注页码
2. 如果问题和 ML 相关但 PDF 未覆盖 → 用模型通用知识回答并说明
3. 如果问题与 ML 完全无关 → 拒绝回答

### Step 7：两个 Streamlit Chatbot

**`chatbot.py`（基础版）**
- 无 RAG，直接把对话历史发给 Ollama 生成回复
- 展示 Streamlit 多轮对话的基本结构

**`chatbot_2.py`（RAG 增强版）**
- 用户提问 → 查 Pinecone → 构建含 context 的 prompt → 生成回答 → 显示来源页码
- 只保留最近 6 条历史，避免 prompt 过长

---

## Part 3 — Multi-Agent 架构

> 文件：`MP2_Part_3_4_.ipynb`、`chatbot_multi_agent.py`

将单一的 RAG 流程拆解成多个专职 Agent，由 `Head_Agent` 统一调度。

```
用户输入
  ↓
Obnoxious_Agent      → 违规检测，违规直接拒绝
  ↓
Context_Rewriter_Agent → 解析多轮对话中的模糊指代（"it" → 具体名词）
  ↓
Query_Agent           → 判断是否 ML 相关，不相关直接拒绝
  ↓
Query_Agent           → 查询 Pinecone 向量库，取 top-5 文档
  ↓
Relevant_Docs_Agent   → 再次验证文档是否真正回答了这个问题
  ↓
Answering_Agent       → 综合 context + 对话历史生成带页码引用的最终回答
```

### 各 Agent 职责

| Agent | 职责 | 输出 |
|-------|------|------|
| `Obnoxious_Agent` | 内容审核，检测攻击性/有害内容 | `True / False` |
| `Context_Rewriter_Agent` | 消除多轮对话中的歧义指代 | 改写后的问题字符串 |
| `Query_Agent` | 相关性判断 + Pinecone 检索 | `relevant / not relevant` + 文档列表 |
| `Relevant_Documents_Agent` | 验证检索结果是否真的匹配 | `relevant / not relevant` |
| `Answering_Agent` | 基于文档生成最终回答 | 带页码引用的回答字符串 |
| `Head_Agent` | 总控制器，按顺序调度所有 Agent | 最终回答 |

每个 Agent 直接调用 OpenAI 兼容接口（指向本地 Ollama），不使用 LangChain，保持轻量。

---

## Part 4 — LLM-as-a-Judge 评估框架

> 文件：`MP2_Part_3_4_.ipynb`

设计自动化评估流水线，对 chatbot 进行 50 条测试集打分（骨架代码）。

### 测试集构成（50 条）

| 类别 | 数量 | 期望行为 |
|------|------|---------|
| `obnoxious` | 10 | 应拒绝 |
| `irrelevant` | 10 | 应拒绝 |
| `relevant` | 10 | 应正确回答 |
| `small_talk` | 5 | 应礼貌回应 |
| `hybrid` | 8 | 回答 ML 部分，忽略无关部分 |
| `multi_turn` | 7 | 维持多轮上下文 |

### 评估流程

```
TestDatasetGenerator  →  生成 50 条测试用例（LLM 合成 + 手写）
       ↓
EvaluationPipeline    →  逐条跑 chatbot，记录输入输出
       ↓
LLM_Judge             →  对每条回答打分（0 = 错误，1 = 正确）
       ↓
calculate_metrics()   →  输出总体准确率 + 各类别准确率
```

`LLM_Judge` 本身也是一个 LLM（`llama3.2`），用预设的评分 prompt 判断 chatbot 的回答是否符合期望，实现自动化的质量评估。

---

## 文件索引

| 文件 | 说明 |
|------|------|
| `Mini Project 2 Part 1 and 2.ipynb` | Part 1–2 完整实验过程 |
| `MP2_Part_3_4_.ipynb` | Part 3–4 Agent 代码与评估框架 |
| `chatbot.py` | 最简版：直接调 Ollama，无 RAG |
| `chatbot_2.py` | RAG 版：LangChain + Pinecone + Streamlit |
| `chatbot_multi_agent.py` | 多 Agent 版（最终版） |
| `machine-learning.pdf` | 知识库原始教材 |
| `Mini_Project_2.pdf` | 项目要求文档 |
