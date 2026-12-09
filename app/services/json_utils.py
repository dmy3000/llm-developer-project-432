"""Выделение одного JSON-объекта из текстового ответа модели."""
import json


class LLMJsonError(ValueError):
    pass


class JsonResponseError(LLMJsonError):
    """Ошибка разбора в существующих пайплайнах и отчётах."""


def _unique_pairs(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise JsonResponseError("JSON содержит повторяющиеся ключи")
    return result


def _reject_constant(_value: str) -> None:
    raise JsonResponseError("JSON содержит недопустимое числовое значение")


def read_strict_json_object(text: str | None) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise JsonResponseError("Модель вернула пустой ответ")
    try:
        value = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except json.JSONDecodeError:
        raise JsonResponseError("В ответе должен быть ровно один полный JSON-объект") from None
    if not isinstance(value, dict):
        raise JsonResponseError("В ответе должен быть ровно один полный JSON-объект")
    return value


def read_json_object(text: str | None) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise JsonResponseError("Модель вернула пустой ответ")

    objects = []
    stack: list[str] = []
    quoted = escaped = False
    start = 0
    delimiters = {"{": "}", "[": "]"}
    for index, character in enumerate(text):
        if not stack:
            if character in delimiters:
                start = index
                stack.append(delimiters[character])
            continue
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in delimiters:
            stack.append(delimiters[character])
        elif character in "}]":
            if character != stack.pop():
                raise JsonResponseError("В JSON не совпадают скобки")
            if not stack:
                try:
                    value = json.loads(
                        text[start:index + 1], object_pairs_hook=_unique_pairs, parse_constant=_reject_constant,
                    )
                except json.JSONDecodeError:
                    continue
                objects.append(value)
    if stack or len(objects) != 1 or not isinstance(objects[0], dict):
        raise JsonResponseError("В ответе должен быть ровно один полный JSON-объект")
    return objects[0]


def parse_llm_json(text: str | None) -> dict:
    return read_json_object(text)
