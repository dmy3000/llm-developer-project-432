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

from app.schemas.legacy import CardDraft as LegacyCardDraft

MAX_TITLE_LENGTH = 60
PRODUCT_TITLE_FIELD = "Название товара"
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


class SourceRef(BaseModel):
    chunk_id: NonBlank
    doc_id: str = ""
    page: int | None = None
    score: float | None = None


class Seo(BaseModel):
    title: str = ""
    description: str = ""
    keywords: list[str] = Field(default_factory=list)


class CardDraft(LegacyCardDraft):
    """Черновик для контрактных операций генерации."""

    title: Title
    seo: Seo = Field(default_factory=Seo)
    sources: list[SourceRef] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_fields(self) -> "CardDraft":
        self.characteristics = {key: value for key, value in self.characteristics.items() if value.strip()}
        if {field_key(key) for key in self.characteristics} & {field_key(key) for key in self.missing_fields}:
            raise ValueError("Подтверждённое поле не может одновременно быть пропуском")
        return self


class SeoBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: Title
    description: NonBlank


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    field: NonBlank
    quote: NonBlank


class StructuredCard(LegacyCardDraft):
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
        self._validate_characteristic_sources([source.field for source in self.sources])
        return self

    def _validate_characteristic_sources(self, source_fields: list[str]) -> None:
        characteristics = [field_key(field) for field in self.characteristics]
        missing = [field_key(field) for field in self.missing_fields]
        sources = [field_key(field) for field in source_fields]
        if len(set(characteristics)) != len(characteristics) or len(set(missing)) != len(missing):
            raise ValueError("Названия характеристик и пропусков должны быть уникальны")
        if set(characteristics) & set(missing):
            raise ValueError("Подтверждённое поле не может одновременно быть пропуском")
        if set(sources) != set(characteristics) or len(sources) != len(characteristics):
            raise ValueError("У каждой подтверждённой характеристики должна быть одна цитата источника")


class TitleRepair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: Title


class FragmentReference(SourceReference):
    fragment_id: NonBlank
    document_id: NonBlank
    filename: NonBlank
    page: int = Field(ge=1)
    page_kind: Literal["physical", "logical"]
    section: NonBlank
    location: dict[str, int | str]


class DocumentWireCitation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: str
    fragment_id: str
    quote: str


class DocumentWireField(DocumentWireCitation):
    field: str


class DocumentWireDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    expected_fields: list[NonBlank] = Field(default_factory=list, max_length=16)
    title: DocumentWireCitation
    characteristics: list[DocumentWireField]


class DocumentCard(StructuredCard):
    schema_version: Literal[3]
    sources: list[FragmentReference]

    @model_validator(mode="after")
    def validate_fields(self) -> "DocumentCard":
        titles = [source for source in self.sources if source.field == PRODUCT_TITLE_FIELD]
        if len(titles) != 1 or any(field_key(key) == field_key(PRODUCT_TITLE_FIELD) for key in self.characteristics):
            raise ValueError("Карточке требуется один источник названия товара")
        self._validate_characteristic_sources(
            [source.field for source in self.sources if source.field != PRODUCT_TITLE_FIELD],
        )
        return self


def _result_version(value: object) -> str:
    if isinstance(value, DocumentCard) or (isinstance(value, dict) and value.get("schema_version") == 3):
        return "document"
    if isinstance(value, StructuredCard) or (
        isinstance(value, dict) and {"schema_version", "seo", "sources", "missing_fields", "confidence"} & value.keys()
    ):
        return "structured"
    return "legacy"


CardResult = Annotated[
    Annotated[DocumentCard, Tag("document")]
    | Annotated[StructuredCard, Tag("structured")]
    | Annotated[LegacyCardDraft, Tag("legacy")],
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
