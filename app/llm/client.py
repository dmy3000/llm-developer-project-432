"""LLM-клиент как слой: обёртка над OpenAI Agents SDK с таймаутом и ретраями.

Единственное место в приложении, которое знает про LLM API:
retry-политика, таймаут, различие ошибок 429/5xx/4xx — всё здесь.
Сервисы вызывают run_agent() и не знают про провайдера.
"""
import asyncio
import json
import random

from agents import (
    Agent,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.agents.prompts import structured_card_agent
from app.core.config import settings
from app.core.logging import get_logger
from app.llm.usage import (
    MeteredHttpClient,
    ModelCallBudget,
    Operation,
    Role,
    calls,
    record_calls,
)

log = get_logger(__name__)

_client_configured = False


def setup_llm() -> None:
    """Инициализация OpenAI-compatible клиента (LM Studio / OpenRouter / Z.ai).

    Вызывается один раз на процесс. Идемпотентна.
    """
    global _client_configured
    if _client_configured:
        return

    client = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_s,
        max_retries=0,  # Повторами управляет run_agent.
        http_client=MeteredHttpClient(),
    )
    set_default_openai_client(client)
    set_default_openai_api("chat_completions")
    set_tracing_disabled(True)
    _client_configured = True


def _retryable(exc: Exception) -> bool:
    """Ретраим только транспортные и серверные ошибки: 429, 5xx, таймаут, сеть.

    4xx (кроме 429) — ошибка запроса, повтор бессмыслен.
    """
    if isinstance(exc, (APIConnectionError, APITimeoutError, TimeoutError)):
        return True
    return isinstance(exc, APIStatusError) and (
        exc.status_code == 429 or exc.status_code >= 500
    )


def is_permanent_model_error(exc: Exception) -> bool:
    return isinstance(exc, APIStatusError) and 400 <= exc.status_code < 500 and not _retryable(exc)


async def run_agent(
    agent: Agent, prompt: str, *, role: Role | None = None, deadline: float | None = None,
    operation: Operation | None = None, budget: ModelCallBudget | None = None,
):
    """Запустить агента с ретраями: экспоненциальная задержка + jitter.

    За повторы вызовов LLM отвечает клиент. За повторы шагов отвечает workflow.
    """
    setup_llm()
    if role is None:
        role = "aux" if agent.name in {"Extractor", "Critic"} else "main"
    model = {"aux": settings.llm_aux_model, "judge": settings.llm_judge_model}.get(role)
    if model is not None and model != agent.model:
        agent = agent.clone(model=model)
    recording = []
    token = calls.set(recording)
    try:
        max_attempts = settings.llm_max_retries
        if budget is not None:
            max_attempts = min(max_attempts, budget.remaining)
        async with asyncio.timeout_at(deadline):
            return await _run_with_retries(agent, prompt, max_attempts, single_turn=budget is not None)
    finally:
        calls.reset(token)
        if budget is not None:
            budget.used += len(recording)
        await record_calls(recording, role, operation)


async def _run_with_retries(agent: Agent, prompt: str, max_attempts: int, *, single_turn: bool):
    # Один проход агента соответствует одному запросу детектора к модели.
    run_options = {"max_turns": 1} if single_turn else {}
    for attempt in range(1, max_attempts + 1):
        try:
            result = await asyncio.wait_for(
                Runner.run(agent, prompt, **run_options), timeout=settings.llm_timeout_s
            )
            return result.final_output
        except Exception as exc:
            details = {"agent": agent.name, "attempt": attempt, "error_type": type(exc).__name__}
            if attempt == max_attempts or not _retryable(exc):
                log.error("llm_call_failed", **details)
                raise
            delay = min(2**attempt * 0.5, 8.0) * (1 + random.random() * 0.25)
            log.warning("llm_call_retry", delay_s=delay, **details)
            await asyncio.sleep(delay)


async def run_structured(prompt: str, schema: dict, deadline: float) -> str | None:
    # Полная схема не работает в строгом режиме текущего рантайма LM Studio.
    prompt = (
        f"JSON Schema описывает структуру. Значения из метаданных схемы в ответ не копируй.\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\n{prompt}"
    )
    return await run_agent(structured_card_agent, prompt, deadline=deadline)
