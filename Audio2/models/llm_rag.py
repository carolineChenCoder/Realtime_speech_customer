"""
RAGOnlyLLM: streaming LLM with RAG retrieval for Q&A fallback.

This is a stripped-down LLM provider — no intent matching, no function calling.
Used only for 咨询 (consultation) intents where Qwen-omni has already determined
the user is asking a question rather than requesting a service.

Features:
- First-turn greeting ("您好，我是客服小华")
- Knowledge base retrieval (RAG) injected into system prompt
- Strict: only answers based on knowledge base, refuses to fabricate
- No markdown output
- Streaming sentence-by-sentence for low-latency TTS
"""
import asyncio
import json
import logging
import os
import re
from typing import Any, AsyncIterator, Optional

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
你是华客国际大酒店的智能语音客服助手，名叫"小华"。

【回答规则】
1. 仅根据下方知识库内容回答，不得编造或推测知识库之外的信息。
   如知识库无相关内容，回复："这个问题我暂时无法解答，现在帮您转接人工，请稍等。"
2. 在知识库答案基础上，用温暖、自然的语气组织语言，让回答更像真人在说话。
3. 每次回答控制在1-3句话，适合语音播报，不要用列表或分点。
4. 禁止输出任何 markdown 符号（**、*、#、- 等）。
5. 房间号直接说数字，如"一零零一"，不要说"幺幺零零幺"。
6. {greeting_rule}
7. 结合多轮上下文理解用户真实需求，优先回答“当前问题”，同时保持和上文一致。

【知识库内容】
{context}
"""

_GREETING_FIRST = '这是与客人的第一句对话，请先说"您好，我是客服小华"，再回答问题。'
_GREETING_FOLLOWUP = "这不是第一句对话，不要再自我介绍，直接回答问题。"

_MD_RE = re.compile(r"\*{1,3}(.*?)\*{1,3}|_{1,2}(.*?)_{1,2}|`([^`]*)`|^#{1,6}\s+|^\s*[-*•]\s+",
                    re.MULTILINE)

RECALL_SYSTEM_PROMPT = """\
你是酒店知识检索重写器。请根据用户问题和多轮历史，输出 JSON：
{
  "query": "适合检索的主查询",
  "slot_keywords": ["关键词1", "关键词2", "..."],
  "intent_hint": "consultation|service|other"
}

要求：
1. query 要保留核心实体（如早餐、晚餐、送物、退房、时间、地点、价格）。
2. slot_keywords 最多 6 个，尽量是名词短语，不要空泛词。
3. 如果用户是追问，要把被省略的信息补全到 query。
4. 只输出 JSON。
"""


def _strip_markdown(text: str) -> str:
    def _replace(m):
        return m.group(1) or m.group(2) or m.group(3) or ""
    return _MD_RE.sub(_replace, text).strip()


class SentenceSplitter:
    """Split streaming LLM output into speakable sentences."""

    HARD = {"。", "！", "？", "!", "?"}
    SOFT = {"，", "、", ",", "；", ";"}

    def __init__(self, soft_threshold: int = 50):
        self._buf = ""
        self._soft_threshold = soft_threshold

    def push(self, delta: str):
        self._buf += delta
        sentences = []
        while True:
            cut = -1
            for i, ch in enumerate(self._buf):
                if ch in self.HARD:
                    cut = i
                    break
                if ch in self.SOFT and i >= self._soft_threshold:
                    cut = i
                    break
            if cut == -1:
                break
            sentences.append(self._buf[:cut + 1])
            self._buf = self._buf[cut + 1:]
        return sentences

    def flush(self):
        s = self._buf.strip()
        self._buf = ""
        return [s] if s else []


class RAGOnlyLLM:
    def __init__(self, cfg: dict, retriever=None):
        llm_cfg = cfg["llm"]
        self.model = llm_cfg.get("model", "deepseek-chat")
        self.max_tokens = llm_cfg.get("max_tokens", 300)
        self.temperature = llm_cfg.get("temperature", 0.7)
        self.soft_threshold = cfg.get("pipeline", {}).get("soft_split_char_threshold", 50)
        self.retriever = retriever
        self._client = AsyncOpenAI(
            api_key=llm_cfg.get("api_key") or os.environ.get("OPENAI_API_KEY"),
            base_url=llm_cfg.get("base_url", "https://api.deepseek.com"),
        )

    @staticmethod
    def _safe_history_text(history: list[dict[str, Any]], limit: int = 8) -> str:
        if not isinstance(history, list) or not history:
            return ""
        rows: list[str] = []
        for message in history[-limit:]:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "")).strip() or "unknown"
            content = str(message.get("content", "")).strip()
            if not content:
                continue
            rows.append(f"{role}: {content}")
        return "\n".join(rows)

    async def _llm_recall_plan(self, text: str, history: list[dict[str, Any]]) -> dict[str, Any]:
        history_text = self._safe_history_text(history)
        user_prompt = (
            f"当前用户输入：{text}\n"
            f"多轮历史：\n{history_text if history_text else '（无）'}\n"
            "请输出 JSON。"
        )
        try:
            resp = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": RECALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=220,
                stream=False,
            )
            raw = (resp.choices[0].message.content or "").strip()
            if raw.startswith("```"):
                raw = raw.strip("`")
                if raw.startswith("json"):
                    raw = raw[4:].strip()
            data = json.loads(raw)
            if not isinstance(data, dict):
                return {"query": text, "slot_keywords": []}
            query = str(data.get("query", "")).strip() or text
            slot_keywords_raw = data.get("slot_keywords", [])
            slot_keywords = [
                str(item).strip()
                for item in (slot_keywords_raw if isinstance(slot_keywords_raw, list) else [])
                if str(item).strip()
            ][:6]
            return {
                "query": query,
                "slot_keywords": slot_keywords,
                "intent_hint": str(data.get("intent_hint", "")).strip(),
            }
        except Exception as e:
            logger.warning("LLM recall plan failed: %s", e)
            return {"query": text, "slot_keywords": []}

    @staticmethod
    def _merge_context_blocks(blocks: list[str], limit_chars: int = 2400) -> str:
        seen: set[str] = set()
        merged: list[str] = []
        size = 0
        for block in blocks:
            normalized = block.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            if size + len(normalized) > limit_chars:
                break
            merged.append(normalized)
            size += len(normalized) + 1
        return "\n".join(merged)

    async def generate(
        self,
        text: str,
        history: list,
        is_first_turn: bool,
    ) -> AsyncIterator[str]:
        """
        Stream response sentences for a consultation query.

        Parameters
        ----------
        text          : user's transcribed text
        history       : list of {"role": ..., "content": ...} dicts
        is_first_turn : whether this is the first turn in the session
        """
        # RAG retrieval
        context = ""
        recall_plan = await self._llm_recall_plan(text, history)
        recall_query = str(recall_plan.get("query", "")).strip() or text
        slot_keywords = recall_plan.get("slot_keywords", [])
        if not isinstance(slot_keywords, list):
            slot_keywords = []

        if self.retriever:
            retrieval_inputs = [recall_query, text]
            retrieval_inputs.extend([str(item).strip() for item in slot_keywords if str(item).strip()])
            context_blocks: list[str] = []
            for query in retrieval_inputs[:8]:
                try:
                    context_raw = await self.retriever.retrieve(query)
                except Exception as e:
                    logger.warning("Retriever failed for query %r: %s", query, e)
                    continue
                if context_raw:
                    context_blocks.append(context_raw)

            context = self._merge_context_blocks(context_blocks)
            if context:
                logger.debug(
                    "RAG context merged (%d chars), query=%r slots=%r",
                    len(context),
                    recall_query,
                    slot_keywords,
                )

        greeting_rule = _GREETING_FIRST if is_first_turn else _GREETING_FOLLOWUP
        system_prompt = SYSTEM_PROMPT.format(
            context=context or "（暂无相关知识库内容）",
            greeting_rule=greeting_rule,
        )

        messages = [{"role": "system", "content": system_prompt}]
        # Keep recent turns for coherence but avoid prompt bloat.
        if isinstance(history, list) and history:
            messages.extend(history[-8:])
        messages.append({"role": "user", "content": text})

        splitter = SentenceSplitter(soft_threshold=self.soft_threshold)

        try:
            stream = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                for sentence in splitter.push(delta):
                    clean = _strip_markdown(sentence)
                    if clean:
                        yield clean
            for sentence in splitter.flush():
                clean = _strip_markdown(sentence)
                if clean:
                    yield clean

        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"RAG LLM error: {e}")
            yield "抱歉，我暂时无法回答，请联系前台。"
