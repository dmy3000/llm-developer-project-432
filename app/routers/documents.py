"""Загрузка файла поставщика и чтение состояния обработки."""
from collections.abc import AsyncIterator
from pathlib import PurePosixPath
from typing import cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from temporalio.service import RPCError, RPCStatusCode

from app.core.config import settings
from app.core.db import connection
from app.repositories import documents
from app.schemas.documents import DocumentAccepted, DocumentOut
from app.services.documents.common import DocumentFormat
from app.services.documents.parsing import (
    PARSERS,
    DocumentTooLarge,
    InvalidFormat,
    check_format,
)
from app.temporal.client import start_document_workflow

router = APIRouter(tags=["documents"])
MULTIPART_OVERHEAD_BYTES = 64 * 1024
UPLOAD_REQUEST_BODY = {
    "required": True,
    "content": {
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "properties": {"file": {"type": "string", "format": "binary"}},
                "required": ["file"],
            },
        },
    },
}


class _UploadTooLarge(MultiPartException):
    pass


async def _bounded_body(request: Request, limit: int) -> AsyncIterator[bytes]:
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > limit:
            raise _UploadTooLarge("Запрос превышает лимит размера")
        yield chunk


class _DocumentUploadParser(MultiPartParser):
    def __init__(self, request: Request, file_limit: int, body_limit: int) -> None:
        super().__init__(request.headers, _bounded_body(request, body_limit), max_files=1, max_fields=0)
        self.file_limit = file_limit
        self.file_bytes = 0

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        self.file_bytes += end - start
        if self.file_bytes > self.file_limit:
            raise _UploadTooLarge("Файл превышает лимит размера")
        super().on_part_data(data, start, end)


async def _read_upload(request: Request, limit: int) -> tuple[str, bytes]:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise HTTPException(422, "Передайте файл в поле file")
    body_limit = limit + MULTIPART_OVERHEAD_BYTES
    try:
        content_length = int(request.headers.get("content-length", "0"))
        if content_length < 0:
            raise ValueError
    except ValueError as error:
        raise HTTPException(400, "Некорректный Content-Length") from error
    if content_length > body_limit:
        raise HTTPException(413, "Запрос превышает лимит размера")

    try:
        form = await _DocumentUploadParser(request, limit, body_limit).parse()
    except _UploadTooLarge as error:
        raise HTTPException(413, str(error)) from error
    except MultiPartException as error:
        raise HTTPException(400, "Некорректная multipart-загрузка") from error

    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(422, "Передайте файл в поле file")
        return file.filename or "", await file.read()
    finally:
        await form.close()


def _reserve_upload(filename: str, kind: DocumentFormat, data: bytes, limit: int) -> DocumentAccepted:
    check_format(data, kind, limit)
    with connection() as conn:
        return documents.reserve(conn, filename, kind, data)


@router.post(
    "/documents", status_code=202, response_model=DocumentAccepted,
    openapi_extra={"requestBody": UPLOAD_REQUEST_BODY},
)
async def upload_document(request: Request) -> DocumentAccepted:
    limit = settings.document_max_bytes
    original_name, data = await _read_upload(request, limit)
    filename = PurePosixPath(original_name.replace("\\", "/")).name
    extension = PurePosixPath(filename).suffix.lower().removeprefix(".")
    if not filename or len(filename) > 255 or "\x00" in filename:
        raise HTTPException(422, "Некорректное имя файла")
    if extension not in PARSERS:
        raise HTTPException(415, "Допустимы только PDF, DOCX и XLSX")

    if not data:
        raise HTTPException(422, "Загружен пустой файл")

    try:
        document = await run_in_threadpool(
            _reserve_upload, filename, cast(DocumentFormat, extension), data, limit,
        )
    except InvalidFormat as error:
        raise HTTPException(415, str(error)) from error
    except DocumentTooLarge as error:
        raise HTTPException(413, str(error)) from error
    except (OperationalError, PoolTimeout) as error:
        raise HTTPException(503, "PostgreSQL недоступен") from error

    if document.status == "pending":
        try:
            await start_document_workflow(document.id)
        except RPCError as error:
            retryable = error.status in (
                RPCStatusCode.UNAVAILABLE, RPCStatusCode.DEADLINE_EXCEEDED,
                RPCStatusCode.CANCELLED, RPCStatusCode.RESOURCE_EXHAUSTED,
            )
            raise HTTPException(503 if retryable else 502, "Temporal не подтвердил запуск разбора") from error
        except RuntimeError as error:
            raise HTTPException(503, "Сервер Temporal недоступен") from error
    return document


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: str) -> DocumentOut:
    try:
        with connection() as conn:
            document = documents.get(conn, document_id)
    except (OperationalError, PoolTimeout) as error:
        raise HTTPException(503, "PostgreSQL недоступен") from error
    if document is None:
        raise HTTPException(404, "Документ не найден")
    return document
