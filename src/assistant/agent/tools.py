"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable
from dataclasses import asdict

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
PART = {"type": "string", "description": "Код детали, например P-1042B"}
WAREHOUSE = {"type": "string", "enum": WAREHOUSES}
QUESTION = {"type": "string", "description": "Вопрос о документированных фактах с исходными кодами и названиями"}


def _schema(name: str, description: str, **properties) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS = [
    _schema(
        "search_knowledge",
        "Поиск по документам о детали, замене, коде ошибки, регламенте или модели.",
        question=QUESTION,
    ),
    _schema("summarize_topic", "Обзор нескольких документов: частоты отказов и сводки по линейкам.", question=QUESTION),
    _schema("check_stock", "Точный остаток детали на указанном складе из ERP.", part_id=PART, warehouse=WAREHOUSE),
    _schema("get_price", "Точная цена детали в рублях из ERP.", part_id=PART),
    _schema(
        "create_service_order",
        "Подготовить сервисный заказ на запрошенное пользователем количество детали.",
        part_id=PART,
        warehouse=WAREHOUSE,
        qty={"type": "integer", "minimum": 1},
        model={"type": "string"},
    ),
]
_PARAMETERS = {item["function"]["name"]: item["function"]["parameters"]["properties"] for item in TOOL_SCHEMAS}


def validate_arguments(name: str, args: dict) -> dict:
    """Проверяет форму вызова и возвращает канонические аргументы инструмента."""
    properties = _PARAMETERS[name]
    if args.keys() != properties.keys():
        raise ValueError(f"Ожидаются аргументы: {', '.join(properties)}.")
    normalized = dict(args)
    for key, value in args.items():
        if key == "qty":
            if type(value) is not int or value < 1:
                raise ValueError("Количество должно быть целым числом больше нуля.")
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Аргумент {key} должен быть непустой строкой.")
        value = value.strip()
        if key in {"part_id", "model"}:
            kind = "Part" if key == "part_id" else "Model"
            code = normalize_code(value)
            if code is None or code_type(code) != kind:
                raise ValueError(f"Недопустимый код в аргументе {key}.")
            value = code
        if key == "warehouse" and value not in WAREHOUSES:
            raise ValueError(f"Неизвестный склад. Допустимые склады: {', '.join(WAREHOUSES)}.")
        normalized[key] = value
    return normalized


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Связывает инструментальные вызовы с поиском по графу и клиентом ERP."""

    def search(question: str, ask) -> dict:
        result = asdict(ask(question, kb, llm))
        result["answer"] = result.pop("text")
        return result

    def checked(name: str, action: Callable[..., dict]) -> Callable[..., dict]:
        def invoke(**args) -> dict:
            try:
                normalized = validate_arguments(name, args)
            except ValueError as exc:
                return {"error": str(exc)}
            try:
                return action(**normalized)
            except ErpNotFound as exc:
                return {"error": f"Данных в ERP нет: {exc}"}
            except ErpRejected as exc:
                return {"error": f"ERP отклонила запрос: {exc}"}

        return invoke

    actions = {
        "search_knowledge": lambda question: search(question, local_search),
        "summarize_topic": lambda question: search(question, global_search),
        "check_stock": erp.get_stock,
        "get_price": erp.get_price,
        "create_service_order": erp.create_order,
    }
    return {name: checked(name, action) for name, action in actions.items()}
