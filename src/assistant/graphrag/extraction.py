"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict, ValidationError

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import EXTRACTION_SCHEMA, Chunk, Entity, ExtractionResult, Relation

SYSTEM = """Извлеки граф знаний из фрагмента технического документа. Следуй схеме JSON.
Все коды и названия бери из фрагмента. Объект связи никогда не ставь на место субъекта.
Допустимые связи и направление:
BELONGS_TO: Model -> ProductLine (модель входит в линейку).
HAS_PART: Model -> Part (деталь установлена в модели, в том числе в списке состава узлов).
IS_A: Part -> Component (номер детали соответствует виду узла).
INDICATES: ErrorCode -> Component (код ошибки указывает на узел).
FIXED_BY: ErrorCode -> Procedure (код устраняется по регламенту).
REPLACED_BY: Part -> Part (снятая или предыдущая деталь -> её замена).
SUPPLIED_BY: Part -> Supplier (деталь -> поставщик).
FAILED: Model -> Component (отказ фактически зафиксирован в отчёте о выезде).
Обработай все строки списков. У одной строки состава узлов могут быть три связи:
модель -> деталь, деталь -> узел, деталь -> поставщик. Не меняй направление и не дублируй связи.
Заголовок и тело одного фрагмента можно связывать. Не добавляй связи по догадке.
Пример: «Вместо детали P-1000 ставят деталь P-1000B» ->
{"entities":[{"type":"Part","name":"P-1000"},{"type":"Part","name":"P-1000B"}],"relations":[{"subject_type":"Part","subject":"P-1000","type":"REPLACED_BY","object_type":"Part","object":"P-1000B"}]}"""


class _EntityRow(BaseModel):
    model_config = ConfigDict(strict=True)
    type: str
    name: str


class _RelationRow(BaseModel):
    model_config = ConfigDict(strict=True)
    subject_type: str
    subject: str
    type: str
    object_type: str
    object: str


class _Extraction(BaseModel):
    model_config = ConfigDict(strict=True)
    entities: list[_EntityRow]
    relations: list[_RelationRow]


_MANUAL_PART = re.compile(r"-\s+(.+?)\s+[–—-]\s+деталь\s+([^,]+),\s+поставщик\s+«([^»]+)»", re.IGNORECASE)
_BULLETIN_REPLACEMENT = re.compile(
    r"Деталь\s+([^()\n]+)\s+\([^\n]+?\)\s+снята с производства\.\s*"
    r"Вместо неё устанавливается деталь\s+([^\.\n]+)\.",
    re.IGNORECASE,
)
_BULLETIN_ORDER = re.compile(r"Новые заказы оформляются только на\s+([^\.\n]+)\.", re.IGNORECASE)
_PRODUCT_LINE = re.compile(
    r'(?<!\w)(?P<model>[^\W\d_]{2}[- ]?\d{3})[ \t]+'
    r'(?:входит в линейку|относится к линейке|принадлежит линейке)[ \t]+'
    r'(?P<line>«[^»\n]+»|"[^"\n]+"|[^\s.!?,;:]+)',
    re.IGNORECASE,
)


def _product_line_relations(text: str, names: dict[str, list[str]]) -> Iterator[Relation]:
    lines = {name.casefold(): name for name in names.get("ProductLine", [])}
    for statement in _PRODUCT_LINE.finditer(text):
        model = normalize_code(statement["model"])
        line = lines.get(statement["line"].strip('«»"').casefold())
        if model and code_type(model) == "Model" and line:
            yield Relation(Entity("Model", model), "BELONGS_TO", Entity("ProductLine", line))


def _manual_relations(text: str, names: dict[str, list[str]]) -> Iterator[Relation]:
    """Восстанавливает явные связи в однотипных строках состава узлов."""
    title, _, body = text.partition("\n")
    models = [code for code in find_codes(title) if code_type(code) == "Model"]
    if not title.startswith("# Руководство ") or len(models) != 1:
        return
    model = Entity("Model", models[0])
    in_parts = False
    for line in body.splitlines():
        if line.startswith("## "):
            in_parts = line.strip() == "## Состав узлов"
        row = _MANUAL_PART.fullmatch(line.strip()) if in_parts else None
        if row is None:
            continue
        component, part, supplier = (
            canonical_name(kind, value, names)
            for kind, value in zip(("Component", "Part", "Supplier"), row.groups(), strict=True)
        )
        if part:
            detail = Entity("Part", part)
            yield Relation(model, "HAS_PART", detail)
            if component:
                yield Relation(detail, "IS_A", Entity("Component", component))
            if supplier:
                yield Relation(detail, "SUPPLIED_BY", Entity("Supplier", supplier))


def _bulletin_replacement(text: str, names: dict[str, list[str]]) -> Relation | None:
    """Подтверждает направление замены по старой детали и явному указанию для заказов."""
    match, order = _BULLETIN_REPLACEMENT.search(text), _BULLETIN_ORDER.search(text)
    if match and order:
        old, new, order_part = (canonical_name("Part", value, names) for value in (*match.groups(), order[1]))
        if old and new and old != new and new == order_part:
            return Relation(Entity("Part", old), "REPLACED_BY", Entity("Part", new))
    return None


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Извлекает граф, нормализует имена и отбрасывает неподтверждённые факты."""
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    names = vocabulary()
    codes = set(find_codes(chunk.text))
    manual_relations = list(_manual_relations(chunk.text, names))
    prompt = f"Словарь названий: {json.dumps(names, ensure_ascii=False)}\n\n{chunk.text}"
    if manual_relations:
        prompt += (
            "\n\nСтандартные строки «узел – деталь, поставщик» уже извлечены кодом. "
            "Не дублируй их связи HAS_PART, IS_A, SUPPLIED_BY и сущности, если они не нужны в других связях. "
            "Например, явно указанную связь модели с линейкой добавь как BELONGS_TO."
        )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]
    for _ in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=4096)
        try:
            parsed = _Extraction.model_validate_json(response.content)
            break
        except ValidationError:
            messages = [*messages, {"role": "user", "content": "Верни полный JSON по схеме, без пояснений."}]
    else:
        return result

    def entity(kind: str, raw: str) -> Entity | None:
        name = canonical_name(kind, raw, names)
        if name and (kind not in CODE_TYPES or name in codes):
            return Entity(kind, name)
        return None

    entities: dict[Entity, None] = {}
    relations: dict[Relation, None] = {}
    memberships = dict.fromkeys(_product_line_relations(chunk.text, names))
    replacement = _bulletin_replacement(chunk.text, names)
    reverse = Relation(replacement.object, replacement.type, replacement.subject) if replacement else None
    for row in parsed.entities:
        item = entity(row.type, row.name)
        if item is None:
            result.dropped += 1
        else:
            entities[item] = None
    for row in parsed.relations:
        source = entity(row.subject_type, row.subject)
        target = entity(row.object_type, row.object)
        if source is None or target is None:
            result.dropped += 1
            continue
        relation = Relation(source, row.type, target)
        if not relation.matches_schema() or source == target or relation == reverse:
            result.dropped += 1
            continue
        if relation.type == "BELONGS_TO" and relation not in memberships:
            result.dropped += 1
            continue
        entities.update(dict.fromkeys((source, target)))
        relations[relation] = None
    for relation in (*manual_relations, *memberships):
        entities.update(dict.fromkeys((relation.subject, relation.object)))
        relations[relation] = None
    if replacement:
        entities.update(dict.fromkeys((replacement.subject, replacement.object)))
        relations[replacement] = None
    result.entities = list(entities)
    result.relations = list(relations)
    return result
