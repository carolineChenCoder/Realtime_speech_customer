"""
QwenOmniASRIntent: end-to-end audio → text + intent + slots via DashScope API.

Uses qwen2.5-omni-7b (or qwen3.5-omni-flash) via OpenAI-compatible endpoint.
Sends WAV audio as base64, returns structured JSON with transcription + intent.

Output schema:
{
  "text":        "转录的文字",
  "intent":      "送物|预约打扫|维修报修|叫醒服务|洗衣烘干|咨询|其他",
  "item":        "物品名 or null",
  "device":      "设施名 or null",
  "amount":      整数 or null,
  "room_number": "房间号 or null"
}
"""
import asyncio
import base64
import io
import json
import logging
import re
import ssl
import wave

logger = logging.getLogger(__name__)
SYSTEM_PROMPT = """
你是酒店语音助手。仔细听用户的语音，然后只输出以下JSON格式，不要输出任何其他内容：
{"text":"转录文字","intent":"服务|咨询|其他"}

意图定义（只选其中一个，不确定时选其他）：
- 送物服务：客人明确要求酒店执行操作，具体到送东西，或者有相似意思的，例如"帮我送毛巾""送两瓶水"
- 打扫清洁服务：客人明确要求酒店执行操作，具体到打扫，清洁，清理等意思相近的，例如"打扫一下房间""帮我打扫卫生"
- 维修服务：客人明确要求酒店执行操作，具体到维修，东西堵了，东西坏了等意思相近的，例如"水管堵了""电视打不开了""马桶堵了""空调坏了"
- 闲聊：客人说问候语、感谢、告别等社交性话语，不需要酒店执行任何操作，例如"早上好""谢谢""再见""你好""晚安""下午好""辛苦了"
- 咨询：客人询问信息或表达意愿但未明确要求执行，例如"早餐在哪""几点退房""想去吃早餐""健身房怎么走""有没有游泳池""温泉在哪"
- 其他：不属于以上类别，或无法判断

注意区分：
- "早上好""谢谢""再见""晚安" → 闲聊
- "想去吃早餐""早餐几点" → 咨询
- "送早餐到房间""帮我预约早餐" → 服务
- "附近有什么餐厅"、"有什么好吃的推荐" → 咨询 (获取信息，无需动作)
- "帮我订个餐厅"、"帮我叫辆车去餐厅" → 服务 (需要助手执行具体代办事项)
- "马桶堵了""空调坏了""灯不亮了" → 维修服务（不是打扫清洁）
"""

# Used during slot-filling turns — only need the transcription, no intent analysis.
# NOTE: Not currently wired in — the pipeline always runs full intent detection
# so the backend can detect topic switches during slot-filling. Kept for future
# use if the latency trade-off changes.
TRANSCRIBE_ONLY_PROMPT = """请将用户的语音转录为文字，只输出转录内容，不要任何解释。"""


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class QwenOmniASRIntent:
    """
    Calls DashScope Qwen-Omni API to transcribe audio and extract intent+slots.
    No local model required.
    """

    def __init__(self, cfg: dict):
        qo_cfg = cfg.get("qwen_omni", {})
        self.api_key: str = qo_cfg.get("api_key", "")
        self.base_url: str = qo_cfg.get(
            "base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        self.model: str = qo_cfg.get("model", "qwen2.5-omni-7b")
        self.sample_rate: int = cfg["audio"]["sample_rate"]
        self.insecure_skip_verify: bool = bool(qo_cfg.get("insecure_skip_verify", False))

    # Placeholder texts from the prompt template — model echoes these on silence
    _PLACEHOLDER_TEXTS = {"转录文字", "转录的文字", ""}
    _GEN_HINT_PATTERNS = (
        "你可以",
        "建议你",
        "通常",
        "如果找不到",
        "别急",
        "我可以帮你",
        "请检查",
        "比如",
    )
    # Strong assistant-style markers. If a transcribe-only output contains any
    # of these, it is almost certainly a hallucinated agent reply rather than a
    # user utterance: users do not address themselves with "您" and do not say
    # "帮您/给您/为您/抱歉" to themselves.
    _ASSISTANT_STYLE_MARKERS = (
        "您",
        "帮您",
        "给您",
        "为您",
        "抱歉",
        "不好意思",
        "马上给",
        "稍等",
        "稍候",
        "请稍",
        "我来帮",
        "我帮您",
        "我马上",
        "给您带来",
        "给您送",
        "给您确认",
        "请您",
    )

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text or "").strip()

    def _looks_like_generated_transcript(self, text: str) -> bool:
        """
        Detect model-generated 'assistant-style' output in transcribe-only mode.
        Qwen3-Omni-Flash tends to *answer* the audio instead of transcribing it;
        forwarding such a hallucination to the backend as a slot answer breaks
        the whole turn (wrong slot, reply lags a turn behind the real question).
        """
        t = self._normalize_text(text)
        if not t:
            return False

        # Hard cap: user slot answers are usually short; very long paragraphs
        # are almost always generation artifacts in this mode.
        if len(t) >= 220:
            return True

        # Any assistant-style honorific / service verb is a strong signal.
        # Users don't say "您" / "帮您" / "抱歉" to themselves in a slot answer.
        if any(marker in t for marker in self._ASSISTANT_STYLE_MARKERS):
            return True

        sentence_count = t.count("。") + t.count("？") + t.count("！")
        has_list = "\n-" in text or "1." in text or "2." in text
        has_gen_hints = any(k in t for k in self._GEN_HINT_PATTERNS)

        # Multi-sentence explanatory style (with or without gen hints): a genuine
        # slot answer is almost never 3+ sentences long.
        if len(t) >= 60 and (sentence_count >= 3 or has_list):
            return True
        if len(t) >= 80 and has_gen_hints:
            return True
        return False

    def _call_api(self, wav_bytes: bytes, transcribe_only: bool = False) -> dict:
        """Call DashScope native multimodal-generation API."""
        import json
        from urllib.request import Request, urlopen
        from urllib.error import HTTPError

        audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")
        system_prompt = TRANSCRIBE_ONLY_PROMPT if transcribe_only else SYSTEM_PROMPT
        payload = {
            "model": self.model,
            "input": {
                "messages": [
                    {"role": "system", "content": [{"text": system_prompt}]},
                    {"role": "user", "content": [
                        {"audio": f"data:audio/wav;base64,{audio_b64}"},
                    ]},
                ]
            },
        }
        req = Request(
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=30, context=self._ssl_context()) as resp:
                result = json.loads(resp.read())
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DashScope {exc.code}: {body}") from exc

        content = result["output"]["choices"][0]["message"]["content"]
        raw = content[0].get("text", "") if isinstance(content, list) else str(content)
        raw = self._normalize_text(raw)
        logger.debug("[QwenOmni] raw: %r", raw)

        if transcribe_only:
            if self._looks_like_generated_transcript(raw):
                logger.warning("[QwenOmni] transcribe-only hallucination dropped: %r", raw)
                return {"text": "", "intent": "_slot_answer"}
            logger.info("[QwenOmni] transcribe-only text=%r", raw)
            return {"text": raw, "intent": "_slot_answer"}

        return self._parse_output(raw)

    def _parse_output(self, raw: str) -> dict:
        """Parse JSON output → {text, intent}. Only transcription + 3-way intent."""
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()
        try:
            data = json.loads(raw)
            text = str(data.get("text", "")).strip()
            intent = str(data.get("intent", "其他"))

            if text in self._PLACEHOLDER_TEXTS:
                logger.info("[QwenOmni] placeholder detected (%r), treating as empty", text)
                return {"text": "", "intent": "其他"}

            # Same safety net as transcribe-only: drop hallucinated assistant
            # replies that Qwen sometimes emits instead of a user transcription.
            if self._looks_like_generated_transcript(text):
                logger.warning("[QwenOmni] full-intent hallucination dropped: %r", text)
                return {"text": "", "intent": "其他"}

            logger.info("[QwenOmni] text=%r intent=%r", text, intent)
            return {"text": text, "intent": intent}
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("[QwenOmni] JSON parse failed (%s), raw=%r", e, raw)
            return {"text": raw, "intent": "其他"}

    async def process(self, pcm_bytes: bytes, transcribe_only: bool = False) -> dict:
        wav_bytes = _pcm_to_wav(pcm_bytes, self.sample_rate)
        return await asyncio.get_event_loop().run_in_executor(
            None, self._call_api, wav_bytes, transcribe_only
        )

    def _ssl_context(self):
        if self.insecure_skip_verify:
            logger.warning("[QwenOmni] SSL verification disabled (insecure_skip_verify=true).")
            return ssl._create_unverified_context()
        try:
            import certifi

            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            return ssl.create_default_context()
