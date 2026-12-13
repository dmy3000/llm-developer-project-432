import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest
from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook
from psycopg.errors import CheckViolation
from temporalio.service import RPCError, RPCStatusCode

from app.core.config import settings
from app.core.db import connection, pool
from app.core.migrate import apply_migrations
from app.main import app
from app.repositories import documents
from app.routers import documents as document_routes
from app.services.documents.common import (
    CHUNK_SIZE,
    DocumentError,
    normalize,
    text_chunks,
)
from app.services.documents.parsing import parse_document
from app.services.documents.pdf import without_running_headers
from app.services.documents.processing import process_document
from app.temporal import client as temporal

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def api(database, monkeypatch):
    apply_migrations(database)

    def intercept_start(start):
        async def connect():
            return SimpleNamespace(start_workflow=start)

        monkeypatch.setattr(temporal, "connect", connect)

    with TestClient(app) as client:
        yield client, intercept_start


def _upload(client, name="kettle_spec.xlsx", *, content=None):
    if content is None:
        content = (DATA / name).read_bytes()
    return client.post("/documents", files={"file": (name, content, "application/octet-stream")})


def test_xlsx_keeps_headers_and_source_coordinates():
    parts = parse_document((DATA / "kettle_spec.xlsx").read_bytes(), "xlsx")

    assert [part.article for part in parts] == ["KTL-1700", "KTL-1000", "KTL-THRM"]
    assert parts[0].brand == "КеттлПро"
    assert parts[0].location == {"sheet": "Спецификация", "row": 2}
    assert parts[0].page == 1 and parts[0].page_kind == "logical"
    assert "Мощность, Вт: 2200" in parts[0].content and "Объём, л: 1,7" in parts[0].content
    assert all("Мощность, Вт:" in part.content and "Объём, л:" in part.content for part in parts)


def test_xlsx_oversized_row_is_indivisible_and_pages_follow_sheets():
    workbook = Workbook()
    workbook.active.title = "Первая"
    workbook.active.append(["Артикул", "Описание"])
    workbook.active.append(["LONG", "текст " * CHUNK_SIZE])
    sheet = workbook.create_sheet("Вторая")
    sheet.append(["Артикул", "Описание"])
    sheet.append(["SECOND", "другой лист"])
    content = BytesIO()
    workbook.save(content)
    workbook.close()

    parts = parse_document(content.getvalue(), "xlsx")

    assert len(parts) == 2 and len(parts[0].content) > CHUNK_SIZE
    assert parts[0].article == "LONG" and parts[0].location["row"] == 2
    assert parts[1].page == 2 and parts[1].section == "Вторая"


def test_docx_preserves_sections_paragraphs_and_table_rows():
    parts = parse_document((DATA / "blender_kp.docx").read_bytes(), "docx")

    assert parts[0].section == "Коммерческое предложение" and parts[0].location == {"paragraph": 1}
    selected = next(part for part in parts if part.article == "BLD-800")
    assert selected.section == "Прайс-лист (опт)"
    assert selected.location == {"table": 1, "row": 3}
    assert "Мощность: 800 Вт" in selected.content and "Цвет: графитовый" in selected.content
    assert all(part.page > 0 and part.page_kind == "logical" for part in parts)


def test_docx_preserves_one_row_table_with_source_coordinates():
    document = Document()
    document.add_heading("Условия гарантии", level=1)
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Гарантия"
    table.cell(0, 1).text = "24 месяца"
    content = BytesIO()
    document.save(content)

    parts = parse_document(content.getvalue(), "docx")

    row = next(part for part in parts if "24 месяца" in part.content)
    assert "Гарантия" in row.content and row.section == "Условия гарантии"
    assert row.page == 1 and row.page_kind == "logical"
    assert row.location == {"table": 1, "row": 1}


@pytest.mark.parametrize(("filename", "article", "expected"), [
    ("blender_passport.pdf", "BLD-800", "Мощность 800 Вт"),
    ("kettle_manual.pdf", "KTL-1700", "Мощность 2200 Вт"),
])
def test_supplied_pdf_has_physical_pages(filename, article, expected):
    parts = parse_document((DATA / filename).read_bytes(), "pdf")

    assert any(expected in normalize(part.content) for part in parts)
    assert all(part.article == article and part.location == {"page": part.page} for part in parts)
    assert all(part.page_kind == "physical" and part.section for part in parts)
    if article == "BLD-800":
        assert {part.page for part in parts} == {1, 2}
        assert all("supplies@" not in part.content for part in parts)


def test_scan_and_corrupt_pdf_have_distinct_errors():
    with pytest.raises(DocumentError, match="отсутствует текстовый слой"):
        parse_document((DATA / "boiler_scan.pdf").read_bytes(), "pdf")
    with pytest.raises(DocumentError, match="структуру PDF"):
        parse_document(b"%PDF-1.7\ntruncated", "pdf")


def test_normalization_and_two_page_headers_preserve_body():
    assert normalize("  мощ-\nность\u00a0  ﬁ  см³") == "мощность fi см³"
    assert normalize("мощ\u00ad\nность 2200") == "мощность 2200"
    pages = [
        ["Организация — стр. 1", "Первый текст", "Название серии", "Служебная строка"],
        ["Организация — стр. 2", "Второй текст", "Название серии", "Служебная строка"],
    ]
    assert list(without_running_headers(pages)) == [
        ["Первый текст", "Название серии"], ["Второй текст", "Название серии"],
    ]
    assert list(without_running_headers([pages[0]])) == [pages[0]]


@pytest.mark.parametrize(("source", "expected"), [
    ("Бренд Север-\nЗапад", "Бренд Север-Запад"),
    ("Артикул BLD-\n800", "Артикул BLD-800"),
    ("мощ-\nность", "мощность"),
    ("мощ\u00ad\nность", "мощность"),
])
def test_normalization_distinguishes_hyphens_and_line_breaks(source, expected):
    assert normalize(source) == expected


def test_chunks_overlap_within_source():
    content = " ".join(f"слово{index}" for index in range(250))
    chunks = list(text_chunks(content))

    assert len(chunks) > 2 and all(len(chunk) <= CHUNK_SIZE for chunk in chunks)
    assert chunks[0].startswith("слово0 ") and chunks[-1].endswith("слово249")
    assert all(left.split()[-1] in right.split() for left, right in pairwise(chunks))


def test_upload_checks_real_format_and_size_before_reserving(api, monkeypatch):
    client, intercept = api

    async def unexpected_start(*args, **kwargs):
        pytest.fail("Невалидный файл дошёл до Temporal")

    intercept(unexpected_start)
    assert _upload(client, "fake.pdf", content=(DATA / "kettle_spec.xlsx").read_bytes()).status_code == 415
    assert _upload(client, "fake.xlsx", content=(DATA / "blender_kp.docx").read_bytes()).status_code == 415
    assert _upload(client, "file.txt", content=b"text").status_code == 415
    assert _upload(client, "empty.pdf", content=b"").status_code == 422
    fake_office = BytesIO()
    with ZipFile(fake_office, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", "<workbook/>")
        archive.writestr("xl/raw.xml", "X" * 10_000)
    assert _upload(client, "fake.xlsx", content=fake_office.getvalue()).status_code == 415
    monkeypatch.setattr(settings, "document_max_bytes", 1_000)
    assert len(fake_office.getvalue()) < settings.document_max_bytes
    assert _upload(client, "fake.xlsx", content=fake_office.getvalue()).status_code == 413
    monkeypatch.setattr(settings, "document_max_bytes", 12)
    assert _upload(client, "big.pdf", content=b"%PDF-1.7\nbody").status_code == 413
    with connection() as conn:
        assert conn.execute("SELECT count(*) FROM documents").fetchone() == (0,)


@pytest.mark.asyncio
@pytest.mark.parametrize("content_length", [None, "measured", "large"])
async def test_multipart_size_is_enforced_before_consuming_whole_body(monkeypatch, content_length):
    limit = 32
    monkeypatch.setattr(settings, "document_max_bytes", limit)

    def unexpected_storage(*args):
        pytest.fail("Слишком большой файл дошёл до сохранения")

    async def unexpected_dispatch(*args):
        pytest.fail("Слишком большой файл дошёл до Temporal")

    monkeypatch.setattr(document_routes, "_reserve_upload", unexpected_storage)
    monkeypatch.setattr(document_routes, "start_document_workflow", unexpected_dispatch)

    prefix = b'--probe\r\nContent-Disposition: form-data; name="file"; filename="probe.pdf"\r\n\r\n'
    suffix = b'\r\n--probe--\r\n'
    chunk = 32 * 1024 if content_length == "large" else 32
    sent = 0

    async def body():
        nonlocal sent
        yield prefix
        for _ in range(4):
            sent += chunk
            yield b"x" * chunk
        yield suffix

    headers = {"Content-Type": "multipart/form-data; boundary=probe"}
    if content_length:
        headers["Content-Length"] = str(len(prefix) + 4 * chunk + len(suffix))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/documents", content=body(), headers=headers)

    assert response.status_code == 413
    if content_length == "large":
        assert sent == 0
    else:
        assert sent <= 2 * chunk


@pytest.mark.parametrize("accepted_before_failure", [False, True])
def test_retry_recovers_after_storage_or_lost_reply(api, accepted_before_failure):
    client, intercept = api
    requests = []
    executions = set()

    async def start(workflow, document_id, *, id, **options):
        assert workflow == "DocumentWorkflow" and id == f"document-{document_id}"
        assert options["id_conflict_policy"].name == "USE_EXISTING"
        assert options["id_reuse_policy"].name == "REJECT_DUPLICATE"
        requests.append(id)
        if len(requests) == 1:
            if accepted_before_failure:
                executions.add(id)
            raise RPCError("Нет подтверждения запуска", RPCStatusCode.DEADLINE_EXCEEDED, b"")
        executions.add(id)

    intercept(start)
    first = _upload(client)
    after = _upload(client, "copy.xlsx", content=(DATA / "kettle_spec.xlsx").read_bytes())
    assert first.status_code == 503 and after.status_code == 202

    document_id = after.json()["id"]
    assert requests == [f"document-{document_id}"] * 2 and len(executions) == 1
    assert client.get(f"/documents/{document_id}").json()["filename"] == "kettle_spec.xlsx"
    with connection() as conn:
        assert conn.execute("SELECT count(*) FROM documents").fetchone() == (1,)


def test_parallel_uploads_share_one_document_and_do_not_hold_db_connection(api):
    client, intercept = api
    pool().resize(1, 1)
    arrived = asyncio.Event()
    calls = []

    async def start(_workflow, document_id, *, id, **_options):
        calls.append((id, document_id))
        if len(calls) == 2:
            arrived.set()
        await asyncio.wait_for(arrived.wait(), 5)

    intercept(start)
    with ThreadPoolExecutor(max_workers=2) as threads:
        first = threads.submit(_upload, client)
        second = threads.submit(_upload, client)
        results = first.result(timeout=10), second.result(timeout=10)

    assert all(result.status_code == 202 for result in results)
    assert results[0].json() == results[1].json() and calls[0] == calls[1]
    with connection() as conn:
        assert conn.execute("SELECT count(*) FROM documents").fetchone() == (1,)


def test_processing_publishes_all_fragments_atomically_and_retry_is_safe(api):
    client, intercept = api

    async def start(*args, **kwargs):
        return None

    intercept(start)
    document_id = _upload(client).json()["id"]
    parts = parse_document((DATA / "kettle_spec.xlsx").read_bytes(), "xlsx")

    with connection() as conn:
        assert documents.start_processing(conn, document_id) is not None
        with pytest.raises(CheckViolation):
            documents.publish(conn, document_id, [parts[0], replace(parts[1], page=0)])
        assert documents.get(conn, document_id).fragment_count == 0
        assert documents.get(conn, document_id).status == "processing"

    process_document(document_id)
    process_document(document_id)
    with connection() as conn:
        documents.record_error(conn, document_id, "failed", "Запоздалый результат")
    assert _upload(client).json() == {"id": document_id, "status": "indexed"}
    assert client.get(f"/documents/{document_id}").json() == {
        "id": document_id, "filename": "kettle_spec.xlsx", "status": "indexed", "fragment_count": 3, "error": None,
    }


def test_scan_is_rejected_with_reason(api):
    client, intercept = api

    async def start(*args, **kwargs):
        return None

    intercept(start)
    upload = _upload(client, "boiler_scan.pdf")
    document_id = upload.json()["id"]
    process_document(document_id)
    assert upload.status_code == 202
    status = client.get(f"/documents/{document_id}").json()
    assert status["status"] == "rejected" and status["fragment_count"] == 0
    assert "текстовый слой" in status["error"]
    assert client.get("/documents/unknown").status_code == 404
