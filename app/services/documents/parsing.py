"""Проверка контейнера и выбор парсера документа."""
from io import BytesIO
from xml.etree.ElementTree import ParseError, fromstring
from zipfile import BadZipFile, ZipFile

from lxml.etree import XMLSyntaxError
from openpyxl.utils.exceptions import InvalidFileException
from pypdf.errors import PyPdfError

from app.services.documents import docx, pdf, xlsx
from app.services.documents.common import DocumentError, DocumentFormat, Fragment

OFFICE_ENTRIES = {
    "docx": ("word/document.xml", "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"),
    "xlsx": ("xl/workbook.xml", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"),
}
PARSERS = {"pdf": pdf.parse, "docx": docx.parse, "xlsx": xlsx.parse}


class InvalidFormat(DocumentError):
    """Загруженное содержимое расходится с заявленным форматом."""


class DocumentTooLarge(DocumentError):
    """Файл превышает лимит в исходном виде или после распаковки."""


def check_format(data: bytes, kind: DocumentFormat, max_bytes: int) -> None:
    if kind == "pdf":
        if not data.startswith(b"%PDF-"):
            raise InvalidFormat("Содержимое файла не соответствует формату PDF")
        return

    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = set(archive.namelist())
            main_part, content_type = OFFICE_ENTRIES[kind]
            other_office_part = any(part != main_part and part in entries for part, _ in OFFICE_ENTRIES.values())
            if not {"[Content_Types].xml", main_part} <= entries or other_office_part:
                raise InvalidFormat(f"Содержимое файла не соответствует формату {kind.upper()}")
            if sum(item.file_size for item in archive.infolist()) > max_bytes * 8:
                raise DocumentTooLarge("Документ превышает лимит размера после распаковки")
            types = fromstring(archive.read("[Content_Types].xml"))
            if not any(
                elem.get("PartName") == f"/{main_part}" and elem.get("ContentType") == content_type
                for elem in types
            ):
                raise InvalidFormat(f"Содержимое файла не соответствует формату {kind.upper()}")
    except (BadZipFile, ParseError, RuntimeError, NotImplementedError):
        raise InvalidFormat(f"Файл {kind.upper()} не является корректным архивом Office") from None


def parse_document(data: bytes, kind: DocumentFormat) -> list[Fragment]:
    try:
        fragments = list(PARSERS[kind](data))
    except (BadZipFile, ParseError, XMLSyntaxError, PyPdfError, InvalidFileException, KeyError, ValueError) as error:
        if isinstance(error, DocumentError):
            raise
        raise DocumentError(f"Не удалось прочитать структуру {kind.upper()}") from None
    if not fragments:
        raise DocumentError("Документ пуст или не содержит читаемого текста")
    return fragments
