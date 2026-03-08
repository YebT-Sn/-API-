import base64
import hashlib
import hmac
import json
from email.utils import formatdate
from typing import Any, List, Optional
from urllib.parse import quote

import websocket
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class SparkChatModel(BaseChatModel):
    """LangChain ChatModel wrapper for iFlytek Spark (星火) chat API via WebSocket."""

    model_name: str = "spark"
    app_id: str
    api_key: str
    api_secret: str
    domain: str = "generalv3.5"
    host: str = "spark-api.xf-yun.com"
    path: str = "/v3.5/chat"
    temperature: float = 0.3
    max_tokens: int = 800
    request_timeout: int = 30

    def __init__(
        self,
        app_id: str,
        api_key: str,
        api_secret: str,
        domain: str = "generalv3.5",
        host: str = "spark-api.xf-yun.com",
        path: str = "/v3.5/chat",
        temperature: float = 0.3,
        max_tokens: int = 800,
        request_timeout: int = 30,
        **kwargs: Any,
    ) -> None:
        # BaseModel prevents setting undeclared attributes; pass them into super
        super().__init__(
            app_id=app_id,
            api_key=api_key,
            api_secret=api_secret,
            domain=domain,
            host=host,
            path=path,
            temperature=temperature,
            max_tokens=max_tokens,
            request_timeout=request_timeout,
            **kwargs,
        )

    @property
    def _llm_type(self) -> str:
        return "sparkai-chat"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_messages = self._convert_messages(messages)
        content = self._call_spark(prompt_messages)
        generation = ChatGeneration(message=AIMessage(content=content))
        return ChatResult(generations=[generation])

    # --- Internal helpers ---
    def _convert_messages(self, messages: List[BaseMessage]) -> List[dict]:
        converted = []
        for msg in messages:
            role = "user"
            if isinstance(msg, SystemMessage):
                role = "system"
            elif isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = "assistant"
            converted.append({"role": role, "content": msg.content})
        return converted

    def _build_auth_url(self) -> str:
        date = formatdate(timeval=None, localtime=False, usegmt=True)
        signature_origin = f"host: {self.host}\ndate: {date}\nGET {self.path} HTTP/1.1"
        signature_sha = hmac.new(
            self.api_secret.encode("utf-8"), signature_origin.encode("utf-8"), hashlib.sha256
        ).digest()
        signature_sha_base64 = base64.b64encode(signature_sha).decode("utf-8")
        authorization_origin = (
            f'api_key="{self.api_key}", algorithm="hmac-sha256", '
            f'headers="host date request-line", signature="{signature_sha_base64}"'
        )
        authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode("utf-8")
        return (
            f"wss://{self.host}{self.path}?authorization={authorization}&date={quote(date)}&host={self.host}"
        )

    def _call_spark(self, prompt_messages: List[dict]) -> str:
        url = self._build_auth_url()
        ws = websocket.create_connection(url, timeout=self.request_timeout)
        request_data = {
            "header": {"app_id": self.app_id, "uid": "langchain"},
            "parameter": {
                "chat": {
                    "domain": self.domain,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
            },
            "payload": {"message": {"text": prompt_messages}},
        }

        ws.send(json.dumps(request_data))
        responses: List[str] = []
        try:
            while True:
                raw_msg = ws.recv()
                if raw_msg is None:
                    break
                data = json.loads(raw_msg)
                header = data.get("header", {})
                code = header.get("code", 0)
                if code != 0:
                    raise RuntimeError(f"Spark API error: code={code}, message={header.get('message')}")

                payload = data.get("payload", {})
                for text_block in payload.get("choices", {}).get("text", []):
                    content = text_block.get("content")
                    if content:
                        responses.append(content)

                if header.get("status") == 2:  # 2 means completed
                    break
        finally:
            ws.close()

        return "".join(responses)
