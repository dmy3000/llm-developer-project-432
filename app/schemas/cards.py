import unicodedata
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    Tag,
    TypeAdapter,
    model_validator,
)

MAX_TITLE_LENGTH = 60
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TITLE_LENGTH)]


def field_key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value.replace("_", " ")).casefold().split())


class SupplierFacts(BaseModel):
    """Результат extractor-агента: структурированные факты из текста поставщика."""

    product_name: str = Field(description="Название товара из текста поставщика")
    characteristics: dict[str, str] = Field(
        default_factory=dict, description="Характеристики: ключ-значение"
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Что не найдено в тексте (например: гарантия, цвет)",
    )
    evidence: dict[str, str] = Field(default_factory=dict)


class CardDraft(BaseModel):
    """Формат сохранённых карточек до шага 4."""

    title: str = Field(description="Заголовок карточки, до 60 символов")
    description: str = Field(description="Описание на 3-4 предложения")
    characteristics: dict[str, str] = Field(default_factory=dict)
    benefits: list[str] = Field(default_factory=list)


class SeoBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: Title
    description: NonBlank


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    field: NonBlank
    quote: NonBlank


class StructuredCard(CardDraft):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[2]
    title: Title
    description: NonBlank
    characteristics: dict[NonBlank, NonBlank]
    benefits: list[NonBlank]
    seo: SeoBlock
    sources: list[SourceReference]
    missing_fields: list[NonBlank]
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_fields(self) -> "StructuredCard":
        characteristics = [field_key(field) for field in self.characteristics]
        missing = [field_key(field) for field in self.missing_fields]
        sources = [field_key(source.field) for source in self.sources]
        if len(set(characteristics)) != len(characteristics) or len(set(missing)) != len(missing):
            raise ValueError("Названия характеристик и пропусков должны быть уникальны")
        if set(characteristics) & set(missing):
            raise ValueError("Подтверждённое поле не может одновременно быть пропуском")
        if set(sources) != set(characteristics) or len(sources) != len(characteristics):
            raise ValueError("У каждой подтверждённой характеристики должна быть одна цитата источника")
        return self


class TitleRepair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: Title


def _result_version(value: object) -> str:
    if isinstance(value, StructuredCard) or (
        isinstance(value, dict) and {"schema_version", "seo", "sources", "missing_fields", "confidence"} & value.keys()
    ):
        return "structured"
    return "legacy"


CardResult = Annotated[
    Annotated[StructuredCard, Tag("structured")] | Annotated[CardDraft, Tag("legacy")],
    Discriminator(_result_version),
]
_card_result_adapter = TypeAdapter(CardResult)


def read_card_result(result: dict | str) -> CardResult:
    if isinstance(result, str):
        return _card_result_adapter.validate_json(result)
    return _card_result_adapter.validate_python(result)


class CardSelection(BaseModel):
    """Номера фактов для сборки карточки в старом процессе."""

    description_fact_ids: list[int] = Field(default_factory=list)
    benefit_fact_ids: list[int] = Field(default_factory=list)


class CritiqueReport(BaseModel):
    verdict: Literal["approve", "regenerate"] = Field(
        description="approve — карточка годится; regenerate — переделать"
    )
    issues: list[str] = Field(default_factory=list, description="Список проблем с содержанием карточки.")
