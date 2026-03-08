import os
import warnings
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple
from dotenv import load_dotenv
from langchain.docstore.document import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from spark_client import SparkChatModel

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    warnings.warn(
        "未安装 langchain-huggingface，继续使用 langchain_community.HuggingFaceEmbeddings（将来会移除）。"
        " 如需消除告警，请安装：pip install -U langchain-huggingface",
        DeprecationWarning,
        stacklevel=1,
    )

load_dotenv()

DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
DEFAULT_PERSIST_DIR = os.getenv("PERSIST_DIR", "./chroma_store")
DEFAULT_SPARK_HOST = os.getenv("SPARK_HOST", "spark-api.xf-yun.com")
DEFAULT_SPARK_PATH = os.getenv("SPARK_PATH", "/v3.5/chat")


class RAGPipeline:
    """RAG pipeline for loading docs, building a Chroma index, and querying SparkAI."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        embedding_model: str | None = None,
        spark_config: dict | None = None,
        collection_name: str = "sxai_docs",
    ) -> None:
        self.persist_dir = Path(persist_dir or DEFAULT_PERSIST_DIR)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model or DEFAULT_EMBEDDING_MODEL
        self.hf_cache_dir = os.getenv("HF_CACHE_DIR")
        self.embedding_local_only = os.getenv("EMBEDDING_LOCAL_ONLY", "false").lower() == "true"

        # 支持镜像或本地-only 加载，避免访问 huggingface.co 超时
        hf_endpoint = os.getenv("HF_ENDPOINT") or os.getenv("HF_MIRROR")
        if hf_endpoint:
            os.environ.setdefault("HF_ENDPOINT", hf_endpoint)

        model_kwargs: dict = {"local_files_only": True} if self.embedding_local_only else {}

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            cache_folder=self.hf_cache_dir,
            model_kwargs=model_kwargs,
        )
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_dir),
        )
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

        self.spark_config = spark_config or self._load_spark_config()
        self._chat_model: SparkChatModel | None = None

    # --- Public API ---
    def load_files(self, paths: Iterable[Path]) -> List[Document]:
        docs: List[Document] = []
        for path in paths:
            if not path.exists() or not path.is_file():
                continue
            # 优先针对 TXT 做自适应解码，避免乱码
            if path.suffix.lower() == ".txt":
                txt_doc = self._load_text_file(path)
                if txt_doc:
                    docs.append(txt_doc)
                continue

            loader = self._loader_for_path(path)
            if not loader:
                continue
            loaded = loader.load()
            for doc in loaded:
                doc.metadata.setdefault("source", str(path))
            docs.extend(loaded)
        return docs

    def add_documents(self, docs: Sequence[Document]) -> int:
        if not docs:
            return 0
        chunks = self.splitter.split_documents(list(docs))
        self.vectorstore.add_documents(chunks)
        self.vectorstore.persist()
        return len(chunks)

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        return self.vectorstore.similarity_search(query, k=k)

    def answer(self, question: str, k: int = 4) -> Tuple[str, List[Document]]:
        retrieved = self.vectorstore.as_retriever(search_kwargs={"k": k}).get_relevant_documents(question)
        retrieved_texts = [doc.page_content.strip() for doc in retrieved if doc.page_content and doc.page_content.strip()]

        context_blocks = []
        for idx, doc in enumerate(retrieved):
            prefix = f"[{idx + 1}]"
            source = doc.metadata.get("source", "未知来源")
            context_blocks.append(f"{prefix} 来源: {source}\n{doc.page_content}")
        context_text = "\n\n".join(context_blocks) if context_blocks else "(暂无参考片段)"

        messages = [
            SystemMessage(
                content=(
                    "你是一个企业内知识库问答助手。\n"
                    "- 只能基于参考材料作答，不要编造、不要总结不存在的信息。\n"
                    "- 引用内容时必须标注对应编号（如：[1]）。\n"
                    "- 如果参考材料中已经包含相关内容（哪怕很短），必须基于该内容直接回答，禁止说“未覆盖”。\n"
                    "- 只有在参考材料完全没有相关信息时，才回答“参考资料未覆盖该问题，请补充资料。”。\n"
                    "- 回答使用中文，保持简洁且准确。"
                )
            ),
            HumanMessage(
                content=(
                    f"用户问题：{question}\n\n"
                    f"参考材料：\n{context_text}\n\n"
                    "请基于参考材料逐条作答，并在引用内容时标注对应的编号。"
                )
            ),
        ]

        chat_model = self._get_chat_model()
        ai_message = chat_model.invoke(messages)
        answer_text = ai_message.content if hasattr(ai_message, "content") else str(ai_message)

        # Guardrail: 如果已经检索到参考片段，但模型仍声称未覆盖，直接用参考内容回答
        if retrieved_texts and ("未覆盖" in answer_text or "补充资料" in answer_text):
            primary = retrieved_texts[0]
            answer_text = f"参考片段显示：{primary}\n（引用：[1]）"

        return answer_text, retrieved

    # --- Internal helpers ---
    def _loader_for_path(self, path: Path):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return PyPDFLoader(str(path))
        return None

    def _load_text_file(self, path: Path) -> Document | None:
        """Robust TXT读取，尝试 BOM、常见编码并避免二进制/乱码。"""
        raw = path.read_bytes()

        # 粗筛：若二进制字符比例过高，跳过
        if raw:
            non_printable = sum(b < 9 or (13 < b < 32) for b in raw[:4096])
            if non_printable / max(len(raw[:4096]), 1) > 0.2:
                return None

        encoding_used = None

        # BOM 优先
        bom_map = {
            b"\xef\xbb\xbf": "utf-8-sig",
            b"\xff\xfe": "utf-16-le",
            b"\xfe\xff": "utf-16-be",
        }
        for sig, enc in bom_map.items():
            if raw.startswith(sig):
                try:
                    text = raw.decode(enc)
                    encoding_used = enc
                    break
                except UnicodeDecodeError:
                    text = None
                    break
        else:
            text = None

        if text is None:
            encodings_to_try = [
                "utf-8",
                "utf-8-sig",
                "utf-16",
                "utf-16-le",
                "utf-16-be",
                "gbk",
                "gb2312",
                "big5",
            ]
            for enc in encodings_to_try:
                try:
                    text = raw.decode(enc)
                    encoding_used = enc
                    break
                except UnicodeDecodeError:
                    continue

        if text is None:
            # 兜底：忽略错误，尽力读取
            encoding_used = "utf-8 (ignore errors)"
            text = raw.decode("utf-8", errors="ignore")

        text = text.strip()
        if not text:
            return None
        return Document(
            page_content=text,
            metadata={"source": str(path), "encoding": encoding_used or "unknown"},
        )

    def _load_spark_config(self) -> dict:
        return {
            "app_id": os.getenv("SPARK_APP_ID"),
            "api_key": os.getenv("SPARK_API_KEY"),
            "api_secret": os.getenv("SPARK_API_SECRET"),
            "domain": os.getenv("SPARK_DOMAIN", "generalv3.5"),
            "host": os.getenv("SPARK_HOST", DEFAULT_SPARK_HOST),
            "path": os.getenv("SPARK_PATH", DEFAULT_SPARK_PATH),
        }

    def _get_chat_model(self) -> SparkChatModel:
        if self._chat_model:
            return self._chat_model

        missing = [
            key
            for key in ("app_id", "api_key", "api_secret")
            if not self.spark_config.get(key)
        ]
        if missing:
            raise RuntimeError(
                "缺少星火 API 凭据：" + ", ".join(missing) + "。请在 .env 中填写。"
            )

        self._chat_model = SparkChatModel(
            app_id=self.spark_config["app_id"],
            api_key=self.spark_config["api_key"],
            api_secret=self.spark_config["api_secret"],
            domain=self.spark_config.get("domain", "generalv3.5"),
            host=self.spark_config.get("host", DEFAULT_SPARK_HOST),
            path=self.spark_config.get("path", DEFAULT_SPARK_PATH),
        )
        return self._chat_model
