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
            if hasattr(self._client, "close"):
                await self._client.close()
            self._client = None

        self._initialized = False

    # ── Chat ───────────────────────────────────────────────────────────────

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send messages to the LLM and get a response.

        Args:
            messages: Conversation messages.
            tools: Tool definitions (OpenAI function-calling format).
            temperature: Override config temperature.
            max_tokens: Override config max_tokens.

        Returns:
            LLMResponse with content and/or tool_calls.
        """
        if not self._initialized:
            raise RuntimeError("LLMClient not initialized. Call initialize() first.")

        if self._provider == "openai":
            return await self._chat_openai(messages, tools, temperature, max_tokens)
        elif self._provider == "anthropic":
            return await self._chat_anthropic(messages, tools, temperature, max_tokens)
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
        self, messages, tools, temperature, max_tokens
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
        self, messages, tools, temperature, max_tokens
    ) -> LLMResponse:
        cfg = self._llm_config.anthropic

        # Anthropic requires system prompt separate from messages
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

    async def _stream_anthropic(self, messages, tools, temperature, max_tokens):
        cfg = self._llm_config.anthropic

        system_text = ""
        chat_messages = []
        for m in messages:
            if m.role == Role.SYSTEM:
                system_text += m.content + "\n"
            else:
                chat_messages.append({"role": m.role.value, "content": m.content})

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
        """Initialize Ollama via its OpenAI-compatible endpoint."""
        from openai import AsyncOpenAI

        cfg = self._llm_config.ollama
        # Ollama serves OpenAI-compatible API at /v1
        self._client = AsyncOpenAI(
            api_key="ollama",  # Ollama doesn't need a real key
            base_url=f"{cfg.base_url.rstrip('/')}/v1",
        )
        self._capabilities = ProviderCapabilities(
            tool_use=True,
            vision=False,
            streaming=True,
            max_context=cfg.num_ctx,
            json_mode=True,
        )

    async def _chat_ollama(
        self, messages, tools, temperature, max_tokens
    ) -> LLMResponse:
        """Chat via Ollama — uses OpenAI-compatible API."""
        cfg = self._llm_config.ollama
        kwargs: dict = {
            "model": cfg.model,
            "messages": [m.to_openai_dict() for m in messages],
            "temperature": temperature if temperature is not None else cfg.temperature,
            "max_tokens": max_tokens or cfg.max_tokens,
        }
        if tools and self._capabilities.tool_use:
            kwargs["tools"] = tools

        response = await self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError) as e:
                    log.warning(f"Ollama: failed to parse tool arguments for {tc.function.name}: {e}")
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

    async def _stream_ollama(self, messages, tools, temperature, max_tokens):
        """Stream via Ollama — uses OpenAI-compatible API."""
        cfg = self._llm_config.ollama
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

        def _generate_stream():
            return list(
                self._local_model.create_chat_completion(
                    messages=openai_messages,
                    temperature=temperature if temperature is not None else cfg.temperature,
                    max_tokens=max_tokens or cfg.max_gen_tokens,
                    top_p=cfg.top_p,
                    stream=True,
                )
            )

        chunks = await asyncio.to_thread(_generate_stream)
        for chunk in chunks:
            delta = chunk["choices"][0].get("delta", {})
            if "content" in delta and delta["content"]:
                yield delta["content"]

    @staticmethod
    def _clean_local_response(text: str) -> str:
        """Remove model artifacts like Qwen3 <think> blocks."""
        import re

        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text
