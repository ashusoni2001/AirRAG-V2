"""Unified LLM client. One class, three backends: OpenAI, Anthropic, local GGUF."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import AsyncIterator

from airrag.config import AirRAGConfig, LLMConfig
from airrag.hardware import detect_gpu, resolve_gpu_layers
from airrag.types import LLMResponse, Message, Role, ToolCall

log = logging.getLogger(__name__)


# ── Capabilities ───────────────────────────────────────────────────────────


@dataclass
class ProviderCapabilities:
    tool_use: bool
    vision: bool
    streaming: bool
    max_context: int
    json_mode: bool

    def summary(self) -> str:
        flags = []
        if self.tool_use:
            flags.append("tools")
        if self.vision:
            flags.append("vision")
        if self.streaming:
            flags.append("streaming")
        return f"capabilities=[{', '.join(flags)}] ctx={self.max_context}"


# ── LLM Client ─────────────────────────────────────────────────────────────


class LLMClient:
    """Unified LLM interface. Handles OpenAI, Anthropic, and local GGUF.

    Usage:
        client = LLMClient(config)
        await client.initialize()
        response = await client.chat(messages, tools=tool_defs)
        await client.shutdown()
    """

    def __init__(self, config: AirRAGConfig):
        self._config = config
        self._llm_config = config.llm
        self._provider = config.llm.provider
        self._client = None  # OpenAI/Anthropic async client
        self._local_model = None  # llama-cpp Llama instance
        self._capabilities: ProviderCapabilities | None = None
        self._initialized = False

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def capabilities(self) -> ProviderCapabilities:
        if not self._capabilities:
            raise RuntimeError("LLMClient not initialized. Call initialize() first.")
        return self._capabilities

    @property
    def model_id(self) -> str:
        if self._provider == "openai":
            return self._llm_config.openai.model
        elif self._provider == "anthropic":
            return self._llm_config.anthropic.model
        elif self._provider == "local":
            return self._llm_config.local.model_path.split("/")[-1].split("\\")[-1]
        elif self._provider == "ollama":
            return self._llm_config.ollama.model
        return "unknown"

    async def initialize(self) -> None:
        """Initialize the LLM backend. Must be called before chat()."""
        if self._initialized:
            return

        if self._provider == "openai":
            await self._init_openai()
        elif self._provider == "anthropic":
            await self._init_anthropic()
        elif self._provider == "local":
            await self._init_local()
        elif self._provider == "ollama":
            await self._init_ollama()
        else:
            raise ValueError(f"Unknown LLM provider: {self._provider}")

        self._initialized = True
        log.info(f"LLM initialized: provider={self._provider} model={self.model_id}")
        log.info(f"  {self.capabilities.summary()}")

    async def shutdown(self) -> None:
        """Release resources."""
        if self._local_model is not None:
            import gc

            del self._local_model
            self._local_model = None
            gc.collect()
            log.info("Local model unloaded")

        if self._client is not None:
            try:
                if hasattr(self._client, "aclose"):
                    await self._client.aclose()
                elif hasattr(self._client, "close"):
                    await self._client.close()
            except TypeError:
                # Fallback for clients where aclose/close isn't a proper coroutine
                pass
            self._client = None

        self._initialized = False

    # ── Chat ───────────────────────────────────────────────────────────────

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict | None = None,
    ) -> LLMResponse:
        """Send messages to the LLM and get a response.

        Args:
            messages: Conversation messages.
            tools: Tool definitions (OpenAI function-calling format).
            temperature: Override config temperature.
            max_tokens: Override config max_tokens.
            tool_choice: Force a tool-use strategy. Provider-specific.
                For Anthropic: "auto" | "any" | {"type": "tool", "name": "<tool>"}.
                Ignored by providers that don't support it.

        Returns:
            LLMResponse with content and/or tool_calls.
        """
        if not self._initialized:
            raise RuntimeError("LLMClient not initialized. Call initialize() first.")

        max_retries = 3
        base_delay = 1.0  # seconds

        for attempt in range(max_retries):
            try:
                coro = self._dispatch_chat(messages, tools, temperature, max_tokens, tool_choice)
                timeout = self._llm_config.timeout
                # Local models (Ollama) are slower — use a longer timeout
                if self._provider == "ollama" and timeout and timeout > 0:
                    timeout = max(timeout, 300.0)
                if timeout and timeout > 0:
                    return await asyncio.wait_for(coro, timeout=timeout)
                return await coro
            except asyncio.TimeoutError:
                # Don't retry timeouts for local models — same prompt will timeout again
                if self._provider in ("ollama", "local") or attempt == max_retries - 1:
                    raise TimeoutError(
                        f"LLM call timed out after {timeout}s "
                        f"(provider={self._provider}, attempt {attempt + 1}/{max_retries})"
                    )
                log.warning(f"LLM timeout (attempt {attempt + 1}/{max_retries}), retrying...")
            except (ConnectionError, OSError) as e:
                if attempt == max_retries - 1:
                    raise
                log.warning(f"LLM connection error ({e}), retrying ({attempt + 1}/{max_retries})...")
            except Exception as e:
                # Retry on rate limit (HTTP 429) or server error (5xx)
                err_str = str(e).lower()
                is_retryable = (
                    "429" in err_str or "rate" in err_str
                    or "500" in err_str or "502" in err_str
                    or "503" in err_str or "504" in err_str
                    or "overloaded" in err_str
                )
                if not is_retryable or attempt == max_retries - 1:
                    raise
                log.warning(f"LLM retryable error ({e}), retrying ({attempt + 1}/{max_retries})...")

            delay = base_delay * (2 ** attempt)
            await asyncio.sleep(delay)

        # Should not reach here, but just in case
        raise RuntimeError("LLM chat failed after all retries")

    async def _dispatch_chat(
        self, messages, tools, temperature, max_tokens, tool_choice=None,
    ) -> LLMResponse:
        if self._provider == "openai":
            return await self._chat_openai(messages, tools, temperature, max_tokens, tool_choice)
        elif self._provider == "anthropic":
            return await self._chat_anthropic(messages, tools, temperature, max_tokens, tool_choice)
        elif self._provider == "local":
            return await self._chat_local(messages, tools, temperature, max_tokens)
        elif self._provider == "ollama":
            return await self._chat_ollama(messages, tools, temperature, max_tokens)
        raise ValueError(f"Unknown provider: {self._provider}")

    async def chat_stream(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Stream tokens from the LLM. Yields text chunks.

        Note: Tool calls are NOT streamed — if the LLM wants to call a tool,
        use chat() instead. Streaming is for final text responses only.
        """
        if not self._initialized:
            raise RuntimeError("LLMClient not initialized. Call initialize() first.")

        if self._provider == "openai":
            async for chunk in self._stream_openai(messages, tools, temperature, max_tokens):
                yield chunk
        elif self._provider == "anthropic":
            async for chunk in self._stream_anthropic(messages, tools, temperature, max_tokens):
                yield chunk
        elif self._provider == "local":
            async for chunk in self._stream_local(messages, temperature, max_tokens):
                yield chunk
        elif self._provider == "ollama":
            async for chunk in self._stream_ollama(messages, tools, temperature, max_tokens):
                yield chunk

    async def chat_stream_full(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator["str | LLMResponse"]:
        """Stream tokens with full tool-call support.

        Yields ``str`` tokens as they arrive from the LLM, then a final
        ``LLMResponse`` containing the accumulated content and any tool_calls.

        For backends that don't support streaming tool deltas (Anthropic, local
        GGUF), falls back to non-streaming ``chat()`` and emits the content as
        a single str chunk followed by the LLMResponse.
        """
        if not self._initialized:
            raise RuntimeError("LLMClient not initialized. Call initialize() first.")

        if self._provider == "openai":
            async for item in self._stream_openai_full(messages, tools, temperature, max_tokens):
                yield item
        elif self._provider == "ollama":
            async for item in self._stream_ollama_full(messages, tools, temperature, max_tokens):
                yield item
        else:
            # Anthropic / local GGUF: non-streaming fallback
            response = await self.chat(messages, tools, temperature, max_tokens)
            if response.content:
                yield response.content
            yield response

    # ── OpenAI Backend ─────────────────────────────────────────────────────

    async def _init_openai(self) -> None:
        from openai import AsyncOpenAI

        cfg = self._llm_config.openai
        self._client = AsyncOpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
        )
        self._capabilities = ProviderCapabilities(
            tool_use=True,
            vision="gpt-4" in cfg.model or "o" in cfg.model,
            streaming=True,
            max_context=128000,
            json_mode=True,
        )

    async def _chat_openai(
        self, messages, tools, temperature, max_tokens, tool_choice=None,
    ) -> LLMResponse:
        cfg = self._llm_config.openai
        kwargs: dict = {
            "model": cfg.model,
            "messages": [m.to_openai_dict() for m in messages],
            "temperature": temperature if temperature is not None else cfg.temperature,
            "max_tokens": max_tokens or cfg.max_tokens,
        }
        if tools and self._capabilities.tool_use:
            kwargs["tools"] = tools
            if tool_choice is not None:
                # OpenAI format: "auto" | "required" | {"type": "function", "function": {"name": "..."}}
                if isinstance(tool_choice, dict) and tool_choice.get("type") == "tool":
                    kwargs["tool_choice"] = {
                        "type": "function",
                        "function": {"name": tool_choice["name"]},
                    }
                elif tool_choice == "any":
                    kwargs["tool_choice"] = "required"
                else:
                    kwargs["tool_choice"] = tool_choice

        response = await self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError) as e:
                    log.warning(f"Failed to parse tool arguments for {tc.function.name}: {e}")
                    args = {}
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args,
                    )
                )

        return LLMResponse(
            content=choice.message.content or "",
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
        )

    async def _stream_openai(self, messages, tools, temperature, max_tokens):
        cfg = self._llm_config.openai
        kwargs: dict = {
            "model": cfg.model,
            "messages": [m.to_openai_dict() for m in messages],
            "temperature": temperature if temperature is not None else cfg.temperature,
            "max_tokens": max_tokens or cfg.max_tokens,
            "stream": True,
        }
        if tools and self._capabilities.tool_use:
            kwargs["tools"] = tools

        stream = await self._client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def _stream_openai_full(self, messages, tools, temperature, max_tokens):
        """Stream with tool-call delta accumulation (OpenAI / vLLM compatible)."""
        cfg = self._llm_config.openai
        kwargs: dict = {
            "model": cfg.model,
            "messages": [m.to_openai_dict() for m in messages],
            "temperature": temperature if temperature is not None else cfg.temperature,
            "max_tokens": max_tokens or cfg.max_tokens,
            "stream": True,
        }
        if tools and self._capabilities.tool_use:
            kwargs["tools"] = tools

        stream = await self._client.chat.completions.create(**kwargs)

        content_parts: list[str] = []
        tool_calls_by_index: dict[int, dict] = {}
        finish_reason = "stop"

        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            # Content tokens — yield immediately
            if delta and delta.content:
                content_parts.append(delta.content)
                yield delta.content

            # Tool-call deltas — accumulate silently
            if delta and delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_by_index:
                        tool_calls_by_index[idx] = {
                            "id": "", "name": "", "arguments_parts": [],
                        }
                    entry = tool_calls_by_index[idx]
                    if tc_delta.id:
                        entry["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            entry["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            entry["arguments_parts"].append(
                                tc_delta.function.arguments
                            )

        # Assemble tool calls from accumulated deltas
        tool_calls: list[ToolCall] = []
        for idx in sorted(tool_calls_by_index.keys()):
            entry = tool_calls_by_index[idx]
            args_str = "".join(entry["arguments_parts"])
            try:
                args = json.loads(args_str) if args_str else {}
            except (json.JSONDecodeError, TypeError):
                log.warning(
                    f"Failed to parse streamed tool args for "
                    f"{entry['name']}: {args_str[:120]}"
                )
                args = {}
            tool_calls.append(ToolCall(
                id=entry["id"], name=entry["name"], arguments=args,
            ))

        yield LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else finish_reason,
            prompt_tokens=0,
            completion_tokens=0,
        )

    # ── Anthropic Backend ──────────────────────────────────────────────────

    async def _init_anthropic(self) -> None:
        from anthropic import AsyncAnthropic

        cfg = self._llm_config.anthropic
        self._client = AsyncAnthropic(api_key=cfg.api_key)
        self._capabilities = ProviderCapabilities(
            tool_use=True,
            vision=True,
            streaming=True,
            max_context=200000,
            json_mode=True,
        )

    async def _chat_anthropic(
        self, messages, tools, temperature, max_tokens, tool_choice=None,
    ) -> LLMResponse:
        cfg = self._llm_config.anthropic

        system_text, chat_messages = self._format_anthropic_messages(messages)

        kwargs: dict = {
            "model": cfg.model,
            "messages": chat_messages,
            "max_tokens": max_tokens or cfg.max_tokens,
            "temperature": temperature if temperature is not None else cfg.temperature,
        }
        if system_text.strip():
            kwargs["system"] = system_text.strip()

        # Convert tools to Anthropic format
        if tools and self._capabilities.tool_use:
            anthropic_tools = []
            for t in tools:
                func = t.get("function", t)
                anthropic_tools.append({
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
                })
            kwargs["tools"] = anthropic_tools
            # tool_choice: "auto" (default) | "any" | {"type": "tool", "name": "<tool>"}
            if tool_choice is not None:
                if isinstance(tool_choice, str):
                    kwargs["tool_choice"] = {"type": tool_choice}
                else:
                    kwargs["tool_choice"] = tool_choice

        response = await self._client.messages.create(**kwargs)

        content = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=block.input)
                )

        finish = "stop"
        if response.stop_reason == "tool_use":
            finish = "tool_calls"
        elif response.stop_reason == "max_tokens":
            finish = "length"

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish,
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
        )

    @staticmethod
    def _format_anthropic_messages(messages: list[Message]) -> tuple[str, list[dict]]:
        """Convert Message list to Anthropic's format (system text + chat messages).

        Handles all role types correctly:
        - SYSTEM → extracted to separate system text
        - TOOL → formatted as tool_result content blocks
        - ASSISTANT with tool_calls → formatted as tool_use content blocks
        - USER/ASSISTANT (plain) → standard role/content dicts
        """
        system_text = ""
        chat_messages = []
        for m in messages:
            if m.role == Role.SYSTEM:
                system_text += m.content + "\n"
            elif m.role == Role.TOOL:
                chat_messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.tool_call_id,
                            "content": m.content,
                        }
                    ],
                })
            elif m.role == Role.ASSISTANT and m.tool_calls:
                content_blocks = []
                if m.content:
                    content_blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    })
                chat_messages.append({"role": "assistant", "content": content_blocks})
            else:
                chat_messages.append({"role": m.role.value, "content": m.content})
        return system_text, chat_messages

    async def _stream_anthropic(self, messages, tools, temperature, max_tokens):
        cfg = self._llm_config.anthropic

        system_text, chat_messages = self._format_anthropic_messages(messages)

        kwargs: dict = {
            "model": cfg.model,
            "messages": chat_messages,
            "max_tokens": max_tokens or cfg.max_tokens,
            "temperature": temperature if temperature is not None else cfg.temperature,
        }
        if system_text.strip():
            kwargs["system"] = system_text.strip()

        async with self._client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text

    # ── Ollama Backend ──────────────────────────────────────────────────────

    async def _init_ollama(self) -> None:
        """Initialize Ollama via its native API.

        Uses /api/chat (not /v1 OpenAI-compat) so we can:
        - Pass ``think: false`` to disable Qwen3.5 extended thinking
        - Pass ``options.num_ctx`` to control context window / VRAM
        - Get content in the ``content`` field (not hidden in ``reasoning``)
        """
        import httpx

        cfg = self._llm_config.ollama
        base = cfg.base_url.rstrip("/")

        # Verify Ollama is reachable before creating the client
        try:
            async with httpx.AsyncClient(timeout=5.0) as http:
                resp = await http.get(f"{base}/api/tags")
                resp.raise_for_status()
                models_data = resp.json()
                available = [m["name"] for m in models_data.get("models", [])]
                if cfg.model not in available:
                    base_name = cfg.model.split(":")[0]
                    matching = [m for m in available if m == cfg.model or m.startswith(base_name + ":")]
                    if not matching:
                        log.warning(
                            f"Ollama model '{cfg.model}' not found. "
                            f"Available: {available[:10]}. Will attempt to use it anyway."
                        )
                    else:
                        log.info(f"Ollama model '{cfg.model}' available")
                else:
                    log.info(f"Ollama model '{cfg.model}' available")
        except Exception as e:
            raise ConnectionError(
                f"Cannot connect to Ollama at {base}. "
                f"Is Ollama running? Error: {e}"
            ) from e

        # Persistent HTTP client for Ollama native API.
        # Timeout is generous — asyncio.wait_for in chat() controls the real deadline.
        self._client = httpx.AsyncClient(
            base_url=base,
            timeout=httpx.Timeout(300.0, connect=10.0),
        )
        self._capabilities = ProviderCapabilities(
            tool_use=True,
            vision=False,
            streaming=True,
            max_context=cfg.num_ctx,
            json_mode=True,
        )

    @staticmethod
    def _message_to_ollama(m: "Message") -> dict:
        """Convert a Message to Ollama's native /api/chat format.

        Differs from OpenAI format in two ways:
        - tool_calls[].function.arguments must be a dict, not a JSON string
        - tool_calls[] must NOT include ``"type": "function"``
        """
        msg: dict = {"role": m.role.value, "content": m.content}
        if m.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in m.tool_calls
            ]
        if m.tool_call_id:
            msg["tool_call_id"] = m.tool_call_id
        return msg

    def _build_ollama_payload(
        self, messages, tools, temperature, max_tokens, *, stream: bool,
    ) -> dict:
        """Build the JSON payload for Ollama's native /api/chat endpoint."""
        cfg = self._llm_config.ollama
        payload: dict = {
            "model": cfg.model,
            "messages": [self._message_to_ollama(m) for m in messages],
            "stream": stream,
            "think": False,
            "options": {
                "num_ctx": cfg.num_ctx,
                "temperature": temperature if temperature is not None else cfg.temperature,
                "num_predict": max_tokens or cfg.max_tokens,
            },
        }
        if tools and self._capabilities.tool_use:
            payload["tools"] = tools
        return payload

    async def _chat_ollama(
        self, messages, tools, temperature, max_tokens
    ) -> LLMResponse:
        """Chat via Ollama native API (/api/chat)."""
        payload = self._build_ollama_payload(
            messages, tools, temperature, max_tokens, stream=False,
        )

        resp = await self._client.post("/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()

        msg = data.get("message", {})
        content = msg.get("content", "") or ""

        tool_calls = []
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                func = tc.get("function", {})
                args = func.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                tool_calls.append(
                    ToolCall(
                        id=tc.get("id", f"call_{id(tc)}"),
                        name=func.get("name", ""),
                        arguments=args,
                    )
                )

        finish = "stop"
        if tool_calls:
            finish = "tool_calls"
        elif data.get("done_reason") == "length":
            finish = "length"

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
        )

    async def _stream_ollama(self, messages, tools, temperature, max_tokens):
        """Stream via Ollama native API (/api/chat, NDJSON)."""
        payload = self._build_ollama_payload(
            messages, tools, temperature, max_tokens, stream=True,
        )

        async with self._client.stream("POST", "/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = data.get("message", {})
                token = msg.get("content", "")
                if token:
                    yield token

    async def _stream_ollama_full(self, messages, tools, temperature, max_tokens):
        """Stream with tool-call support via Ollama native API.

        Ollama sends tool_calls in the final ``done: true`` message.
        Content tokens are yielded as they arrive.
        """
        payload = self._build_ollama_payload(
            messages, tools, temperature, max_tokens, stream=True,
        )

        content_parts: list[str] = []
        final_data: dict | None = None

        async with self._client.stream("POST", "/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = data.get("message", {})
                token = msg.get("content", "")
                if token:
                    content_parts.append(token)
                    yield token
                if data.get("done"):
                    final_data = data

        # Parse tool calls from the final message
        tool_calls: list[ToolCall] = []
        if final_data:
            msg = final_data.get("message", {})
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    args = func.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                    tool_calls.append(ToolCall(
                        id=tc.get("id", f"call_{id(tc)}"),
                        name=func.get("name", ""),
                        arguments=args,
                    ))

        finish = "tool_calls" if tool_calls else "stop"
        if final_data and final_data.get("done_reason") == "length":
            finish = "length"

        yield LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            finish_reason=finish,
            prompt_tokens=final_data.get("prompt_eval_count", 0) if final_data else 0,
            completion_tokens=final_data.get("eval_count", 0) if final_data else 0,
        )

    # ── Local GGUF Backend ─────────────────────────────────────────────────

    async def _init_local(self) -> None:
        cfg = self._llm_config.local
        gpu_layers = resolve_gpu_layers(cfg.n_gpu_layers)

        gpu_info = detect_gpu()
        log.info(f"Hardware: {gpu_info.summary()}")
        log.info(f"  Using n_gpu_layers={gpu_layers}")

        # Load model in thread pool (blocking operation)
        def _load():
            from llama_cpp import Llama

            return Llama(
                model_path=cfg.model_path,
                n_ctx=cfg.n_ctx,
                n_threads=cfg.n_threads,
                n_threads_batch=cfg.n_threads_batch,
                n_gpu_layers=gpu_layers,
                flash_attn=cfg.flash_attn,
                verbose=False,
            )

        self._local_model = await asyncio.to_thread(_load)

        self._capabilities = ProviderCapabilities(
            tool_use=True,  # attempt native tool calling, fallback to JSON
            vision=False,
            streaming=True,
            max_context=cfg.n_ctx,
            json_mode=True,
        )

    async def _chat_local(
        self, messages, tools, temperature, max_tokens
    ) -> LLMResponse:
        cfg = self._llm_config.local

        openai_messages = [m.to_openai_dict() for m in messages]
        temp = temperature if temperature is not None else cfg.temperature
        max_tok = max_tokens or cfg.max_gen_tokens

        # Try native tool calling first (works for Qwen2.5, Llama-3.1+, etc.)
        if tools and self._capabilities.tool_use:
            response = await self._chat_local_with_tools(
                openai_messages, tools, temp, max_tok
            )
            if response is not None:
                return response

        # Fallback: plain chat (no tools)
        def _generate():
            return self._local_model.create_chat_completion(
                messages=openai_messages,
                temperature=temp,
                max_tokens=max_tok,
                top_p=cfg.top_p,
            )

        result = await asyncio.to_thread(_generate)
        choice = result["choices"][0]
        content = choice["message"].get("content", "") or ""
        content = self._clean_local_response(content)

        usage = result.get("usage", {})
        return LLMResponse(
            content=content,
            finish_reason=choice.get("finish_reason", "stop"),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )

    async def _chat_local_with_tools(
        self, messages, tools, temperature, max_tokens
    ) -> LLMResponse | None:
        """Try native tool calling via llama-cpp-python's function calling support."""
        try:
            def _generate():
                return self._local_model.create_chat_completion(
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

            result = await asyncio.to_thread(_generate)
            choice = result["choices"][0]
            msg = choice["message"]

            tool_calls = []
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    args = tc["function"]["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    tool_calls.append(
                        ToolCall(
                            id=tc.get("id", f"call_{id(tc)}"),
                            name=tc["function"]["name"],
                            arguments=args,
                        )
                    )

            finish = choice.get("finish_reason", "stop")
            if tool_calls:
                finish = "tool_calls"

            usage = result.get("usage", {})
            return LLMResponse(
                content=msg.get("content", "") or "",
                tool_calls=tool_calls,
                finish_reason=finish,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            )
        except Exception as e:
            log.warning(f"Native tool calling failed, will use plain chat: {e}")
            return None

    async def _stream_local(self, messages, temperature, max_tokens):
        cfg = self._llm_config.local
        openai_messages = [m.to_openai_dict() for m in messages]

        # Bridge sync generator → async iterator via queue.
        # The sync generator runs in a thread and pushes chunks to the queue.
        # The async side yields from the queue as items arrive.
        _SENTINEL = object()
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _producer():
            try:
                for chunk in self._local_model.create_chat_completion(
                    messages=openai_messages,
                    temperature=temperature if temperature is not None else cfg.temperature,
                    max_tokens=max_tokens or cfg.max_gen_tokens,
                    top_p=cfg.top_p,
                    stream=True,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _SENTINEL)

        # Start producer thread (non-blocking)
        thread_future = loop.run_in_executor(None, _producer)

        # Consume from queue as chunks arrive
        while True:
            item = await queue.get()
            if item is _SENTINEL:
                break
            if isinstance(item, Exception):
                raise item
            delta = item["choices"][0].get("delta", {})
            if "content" in delta and delta["content"]:
                yield delta["content"]

        # Ensure thread is done (propagate any unhandled errors)
        await thread_future

    @staticmethod
    def _clean_local_response(text: str) -> str:
        """Remove model artifacts like Qwen3 <think> blocks."""
        import re

        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text
