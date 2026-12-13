"""Проверка составного названия и числа с единицей из строки таблицы."""
import re
from decimal import Decimal

from app.schemas.cards import PRODUCT_TITLE_FIELD, field_key

NUMBER = r"[+\-−]?(?:[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?"
UNITS = r"вт|квт|мвт|гц|кгц|в|а|л|мл|кг|г|мг|мм|см|м|₽|руб\.?|шт\.?"
QUANTITY = re.compile(rf"(?P<number>{NUMBER}) *(?P<unit>{UNITS})?")
HEADER_UNIT = re.compile(rf"(?P<field>.+?)(?:, *(?P<comma>{UNITS})| *\((?P<bracket>{UNITS})\))", re.IGNORECASE)
PRICE_MINIMUM = re.compile(r"цена,\s*шт\.\s*от (?P<count>[1-9][0-9]*)")
POWER_CELL_NUMBER = re.compile(rf"(?:до |от |не менее |не более )?{NUMBER}(?=$|[, (])", re.IGNORECASE)
POWER_CELL_UNIT = re.compile(r"\s*[км]?вт\b", re.IGNORECASE)
LABELS = {"цена опт": "цена", "цена за единицу": "цена", "торговая марка": "бренд", "brand": "бренд",
          "model": "модель", "sku": "артикул"}
MATERIAL_FIELDS = {"материал": "Материал", "материал корпуса": "Материал корпуса"}
WEIGHT_IN_GRAMS = {"кг": Decimal(1000), "г": Decimal(1), "мг": Decimal("0.001")}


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


def table_cells(content: str, *, include_empty: bool = False) -> list[tuple[str, str, str, str]]:
    parts = [part.strip() for part in content.split("; ") if part.strip()]
    cells = []
    for part in parts:
        header, separator, cell = part.partition(": ")
        if include_empty and part.endswith(":") and not separator:
            header, separator = part[:-1], ":"
        if separator and (cell or include_empty):
            header = " ".join(header.replace("_", " ").split())
            unit = HEADER_UNIT.fullmatch(header)
            label = _label(field_key(unit["field"] if unit else header))
            header_unit = (unit["comma"] or unit["bracket"]).rstrip(".") if unit else ""
            cells.append((part, label, header_unit, cell))
    return cells


def power_cell_value(cell: str, header_unit: str) -> str:
    if header_unit.casefold() not in {"вт", "квт", "мвт"} or (amount := POWER_CELL_NUMBER.match(cell)) is None:
        return cell
    tail = cell[amount.end():]
    return cell if POWER_CELL_UNIT.match(tail) else f"{amount[0]} {header_unit}{tail}"


def table_quantity_value(field: str, value: str, quote: str) -> str:
    prefix, separator, quantity = value.partition(":")
    quantity = quantity.strip()
    if separator and field_key(prefix) == field_key(field) and _quantity(quantity.casefold()) is not None:
        return quantity

    header, separator, cell = quote.partition(": ")
    if not separator:
        return value
    header_unit = HEADER_UNIT.fullmatch(header)
    if header_unit is None:
        return value
    labels = {field_key(header), field_key(header_unit["field"])}
    if field_key(field) not in labels or field_key(value) not in labels | {field_key(quote)}:
        return value
    amount = _quantity(cell.casefold())
    unit = header_unit["comma"] or header_unit["bracket"]
    if amount is not None:
        if not amount[1]:
            return f"{cell} {unit}"
        if amount[1] == unit.casefold().rstrip("."):
            return cell
    return value


def conditional_price_value(label: str, cell: str) -> str | None:
    minimum = PRICE_MINIMUM.fullmatch(label)
    if minimum is None:
        return None
    amount = _quantity(cell.casefold())
    if amount is None or amount[1] not in {"₽", "руб"}:
        return None
    return f"{cell} за штуку при заказе от {minimum['count']} штук"


def table_weight(cell: str, header_unit: str) -> tuple[str | None, Decimal | None, bool]:
    """Возвращает значение, вес в граммах для сравнения и признак конфликта единиц."""
    quantity = _quantity(cell.casefold())
    if quantity is None:
        return None, None, False
    amount, cell_unit = quantity
    header = header_unit.casefold()
    unit = header or cell_unit
    if (header and cell_unit and header != cell_unit) or (unit and unit not in WEIGHT_IN_GRAMS):
        return None, None, True
    if not unit:
        return None, None, False
    return (cell if cell_unit else f"{cell} {header_unit}"), amount * WEIGHT_IN_GRAMS[unit], False


def _quotes_unique_cell(content: str, quote: str, part: str, text: str) -> bool:
    # Цитата может содержать только значение, если оно однозначно задаёт ячейку.
    return _quotes_cell(quote, part) or (
        quote == text and sum(_contains(source, text) for source in content.split("; ") if source.strip()) == 1
    )


def table_support(field: str, value: str, quote: str, content: str, location: dict) -> bool | None:
    """Возвращает None, если применяются обычные правила проверки цитаты."""
    if "row" not in location or not {"table", "sheet"}.intersection(location):
        return None
    return check_cells(field, value, quote, content)


def check_cells(field: str, value: str, quote: str, content: str) -> bool | None:
    cells = table_cells(content)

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
    conditional_prices = [
        (part, cell_label, text, price)
        for part, cell_label, _, text in cells
        if (price := conditional_price_value(cell_label, text)) is not None
    ]
    if conditional_prices:
        quoted = [
            (cell_label, price)
            for part, cell_label, _, price in conditional_prices if _quotes_cell(quote, part)
        ]
        if quoted:
            cell_label, price = quoted[0]
            return len(quoted) == 1 and label in {"цена", cell_label} and value == price
        if PRICE_MINIMUM.fullmatch(label) or any(quote == text for _, _, text, _ in conditional_prices):
            return False
        if label == "цена" and not any(cell[1] == "цена" for cell in cells):
            return False
    value = table_quantity_value(field, value, quote)
    quantity = _quantity(value)
    matching = [cell for cell in cells if cell[1] == label]
    if label in MATERIAL_FIELDS:
        if len(matching) != 1:
            return False
        part, _, _, text = matching[0]
        return value == text and _quotes_unique_cell(content, quote, part, text)
    if label == "вес":
        if len(matching) != 1 or quantity is None or not quantity[1]:
            return False
        _, _, header_unit, text = matching[0]
        if table_weight(text, header_unit)[0] is None:
            return False
    if quantity is None:
        if len(matching) == 1:
            part, _, header_unit, text = matching[0]
            expanded = power_cell_value(text, header_unit).casefold()
            if expanded != text and value == expanded:
                return _quotes_cell(quote, part)
            if _quantity(text) is not None:
                return False
        quoted_labels = {
            cell_label for part, cell_label, _, cell in cells
            if _quotes_cell(quote, part) and _contains(cell, value)
        }
        if quoted_labels and label not in quoted_labels:
            return False
        return None
    if not matching:
        return False if quantity[1] and any(cell[2] == quantity[1] for cell in cells) else None
    if len(matching) != 1:
        return False
    part, _, header_unit, text = matching[0]
    source_quantity = _quantity(text)
    if source_quantity is None:
        return None
    number, unit_in_cell = source_quantity
    header_unit = header_unit.casefold()
    if header_unit and unit_in_cell and header_unit != unit_in_cell:
        return False
    actual_unit = header_unit or unit_in_cell
    if quantity[0] != number or (quantity[1] and quantity[1] != actual_unit):
        return False
    if unit and (unit["comma"] or unit["bracket"]).rstrip(".") != actual_unit:
        return False
    return _quotes_unique_cell(content, quote, part, text)
