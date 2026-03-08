import io
import os
from datetime import datetime
from pathlib import Path
from typing import List

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline

load_dotenv()

st.set_page_config(page_title="星火知识库问答", page_icon="📚", layout="wide")
st.title("📚 星火 AI 知识库问答")
st.markdown(
    """
    1. 上传 TXT 或 PDF 文件，系统将自动分块并建立向量库。
    2. 输入问题，机器人将基于文档内容回答。
    3. 星火 API 凭据请在 `.env` 中配置。
    """
)

# --- 初始化 RAG Pipeline ---
if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()

pipeline: RAGPipeline = st.session_state.pipeline

uploads_dir = Path("uploads")
uploads_dir.mkdir(exist_ok=True)

with st.sidebar:
    st.header("配置 & 状态")
    st.caption(f"向量库存储目录: `{pipeline.persist_dir}`")
    st.caption(f"嵌入模型: `{pipeline.embedding_model}`")
    st.caption("星火域名: " + os.getenv("SPARK_DOMAIN", "generalv3.5"))

# --- 上传与入库 ---
st.subheader("上传文档并入库")
uploaded_files = st.file_uploader(
    "选择本地文件 (支持 TXT / PDF)", type=["txt", "pdf"], accept_multiple_files=True
)

if st.button("入库 / 追加", type="primary"):
    if not uploaded_files:
        st.warning("请先选择文件后再入库。")
    else:
        saved_paths: List[Path] = []
        for file in uploaded_files:
            dest = uploads_dir / file.name
            with open(dest, "wb") as f:
                f.write(file.getbuffer())
            saved_paths.append(dest)

        docs = pipeline.load_files(saved_paths)
        chunk_count = pipeline.add_documents(docs)
        st.success(f"成功入库 {len(docs)} 份文档，切分并写入 {chunk_count} 个片段。")

# --- 提问 ---
st.subheader("基于知识库的问答")
question = st.text_area("请输入你的问题", height=120, placeholder="例如：这份文档的核心结论是什么？")

if st.button("发送问题", type="primary"):
    if not question.strip():
        st.warning("请输入问题后再提交。")
    else:
        with st.spinner("检索并向星火提问中..."):
            try:
                answer, docs = pipeline.answer(question)
            except Exception as exc:
                st.error(f"请求失败：{exc}")
            else:
                st.markdown("### 答案")
                st.write(answer)

                # 记录最近一次问答，用于后续保存
                st.session_state["last_question"] = question
                st.session_state["last_answer"] = answer
                st.session_state["last_docs"] = docs

                if docs:
                    st.markdown("### 参考片段")
                    for idx, doc in enumerate(docs, start=1):
                        with st.expander(f"[{idx}] {doc.metadata.get('source', '未知来源')}"):
                            st.write(doc.page_content)
                else:
                    st.info("未检索到参考片段，请确认已入库文档。")

# --- 答案保存 ---
st.markdown("### 保存答案到文件")
default_save_path = Path("results/answers.txt")
save_path_str = st.text_input("保存路径（会自动创建目录）", value=str(default_save_path))

if st.button("保存答案到文件"):
    last_answer = st.session_state.get("last_answer")
    last_question = st.session_state.get("last_question")
    last_docs: List = st.session_state.get("last_docs") or []

    if not last_answer or not last_question:
        st.warning("请先完成一次问答后再保存。")
    else:
        try:
            dest = Path(save_path_str).expanduser()
            if dest.is_dir():
                dest = dest / "answers.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            refs_lines = []
            for idx, doc in enumerate(last_docs, start=1):
                source = doc.metadata.get("source", "未知来源")
                snippet = (doc.page_content or "").strip()
                snippet = snippet[:200] + ("..." if len(snippet) > 200 else "")
                refs_lines.append(f"[{idx}] {source} | {snippet}")

            block = (
                "==============================\n"
                f"时间: {timestamp}\n"
                f"问题: {last_question}\n"
                f"答案:\n{last_answer}\n"
                "参考片段:\n" + ("\n".join(refs_lines) if refs_lines else "无") + "\n"
            )

            with open(dest, "a", encoding="utf-8") as f:
                f.write(block)

            st.success(f"已保存到 {dest}")
        except Exception as exc:
            st.error(f"保存失败：{exc}")
