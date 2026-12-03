"""Проверка составного названия и числа с единицей из строки таблицы."""
import re
from decimal import Decimal

from app.schemas.cards import PRODUCT_TITLE_FIELD, field_key

NUMBER = r"[+\-−]?(?:[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?"
UNITS = r"вт|квт|мвт|гц|кгц|в|а|л|мл|кг|г|мг|мм|см|м|₽|руб\.?|шт\.?"
QUANTITY = re.compile(rf"(?P<number>{NUMBER}) *(?P<unit>{UNITS})?")
HEADER_UNIT = re.compile(rf"(?P<field>.+?)(?:, *(?P<comma>{UNITS})| *\((?P<bracket>{UNITS})\))")
LABELS = {"цена опт": "цена", "цена за единицу": "цена", "торговая марка": "бренд", "brand": "бренд",
          "model": "модель", "sku": "артикул"}


def _label(value: str) -> str:
    return LABELS.get(value, value)


def _quantity(text: str) -> tuple[Decimal, str] | None:
    match = QUANTITY.fullmatch(text)
    if match is None:
        return None
    number = match["number"].replace(" ", "").replace(",", ".").replace("−", "-")
    return Decimal(number), (match["unit"] or "").rstrip(".")


def _contains(text: str, value: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text) is not None


def _quotes_cell(quote: str, part: str) -> bool:
    return any(cell.strip().rstrip(".;") == part.rstrip(".;") for cell in quote.split("; "))


def table_support(field: str, value: str, quote: str, content: str, location: dict) -> bool | None:
    """Возвращает None, если применяются обычные правила проверки цитаты."""
    if "row" not in location or not {"table", "sheet"}.intersection(location):
        return None
    parts = [part.strip() for part in content.split("; ") if part.strip()]
    cells = []
    for part in parts:
        header, separator, cell = part.partition(": ")
        if separator and cell:
            header = field_key(header)
            unit = HEADER_UNIT.fullmatch(header)
            label = _label(unit["field"] if unit else header)
            header_unit = (unit["comma"] or unit["bracket"]).rstrip(".") if unit else ""
            cells.append((part, label, header_unit, cell))

    if field_key(field) == field_key(PRODUCT_TITLE_FIELD):
        if _contains(quote, value):
            return None
        brand = [cell for cell in cells if cell[1] == "бренд"]
        model = [cell for cell in cells if cell[1] == "модель"]
        if len(brand) == len(model) == 1 and value == f"{brand[0][3]} {model[0][3]}":
            return _quotes_cell(quote, brand[0][0]) and _quotes_cell(quote, model[0][0])
        return None

    header = field_key(field)
    unit = HEADER_UNIT.fullmatch(header)
    label = _label(unit["field"] if unit else header)
    quantity = _quantity(value)
    if quantity is None:
        quoted_labels = {
            cell_label for part, cell_label, _, cell in cells
            if _quotes_cell(quote, part) and _contains(cell, value)
        }
        if quoted_labels and label not in quoted_labels:
            return False
        return None
    matching = [cell for cell in cells if cell[1] == label]
    if not matching:
        return False if quantity[1] and any(cell[2] == quantity[1] for cell in cells) else None
    if len(matching) != 1:
        return False
    part, _, header_unit, text = matching[0]
    source_quantity = _quantity(text)
    if source_quantity is None:
        return None
    number, unit_in_cell = source_quantity
    if header_unit and unit_in_cell and header_unit != unit_in_cell:
        return False
    actual_unit = header_unit or unit_in_cell
    if quantity[0] != number or (quantity[1] and quantity[1] != actual_unit):
        return False
    if unit and (unit["comma"] or unit["bracket"]).rstrip(".") != actual_unit:
        return False
    if _quotes_cell(quote, part):
        return True
    # Цитата может содержать только значение, если оно однозначно задаёт ячейку.
    return quote == text and sum(_contains(other, text) for other in parts) == 1
