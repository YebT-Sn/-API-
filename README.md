# 星火 AI 知识库问答（RAG）

基于 LangChain + Sentence Transformers + Chroma + Streamlit + 星火大模型的本地知识库问答示例。

## 功能
- 上传并解析本地 TXT / PDF 文档，自动切分文本片段
- 使用 Sentence Transformers 向量化，存储在 Chroma 内存/本地向量库
- 基于向量检索 + 星火大模型的 RAG 问答
- Streamlit Web 界面：文件上传、入库、提问、引用片段展示

## 目录
```
F:\sxai
├─ app.py              # Streamlit 前端与流程入口
├─ rag_pipeline.py     # 文档加载、切分、向量化、检索、调用星火
├─ spark_client.py     # 星火 WebSocket Chat 模型的 LangChain 封装
├─ requirements.txt    # 依赖列表
├─ .env.example        # 环境变量模板（填写星火凭据）
└─ uploads/            # 运行时保存上传的文件（首次运行会自动创建）
```

## 快速开始
1) 准备 Python 3.10+ 环境，推荐虚拟环境
```powershell
python -m venv .venv
.venv\Scripts\activate
```

2) 安装依赖
```powershell
pip install -r requirements.txt
```

3) 配置环境变量：复制 `.env.example` 为 `.env`，填写星火 API 凭据
```
SPARK_APP_ID=xxx
SPARK_API_KEY=xxx
SPARK_API_SECRET=xxx
SPARK_DOMAIN=generalv3.5
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
PERSIST_DIR=./chroma_store
```

4) 运行应用
```powershell
streamlit run app.py
```

5) 使用说明
- 在侧边栏查看当前向量库目录与嵌入模型
- 上传 TXT/PDF 后点击“入库 / 追加”完成切分与写库
- 输入问题并发送，页面展示答案与引用片段

## 依赖与模型
- 嵌入：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（首次运行会自动下载，需网络）
- 向量库：Chroma 持久化到 `PERSIST_DIR`
- 大模型：星火 Chat（需有效的 APP_ID / API_KEY / API_SECRET）

## 常见问题
- **凭据缺失**：未在 `.env` 填写会抛出“缺少星火 API 凭据”。
- **网络下载慢**：首次下载嵌入模型或依赖时，请保持可访问外网。可提前手动下载模型放入 HuggingFace 缓存目录。
- **端口占用**：Streamlit 默认 8501，可用 `streamlit run app.py --server.port 8502` 更换。

## 后续可优化
- 支持更多文件格式（如 DOCX、Markdown）
- 增加聊天历史与反馈记录
- 向量库去重、清理与版本管理
