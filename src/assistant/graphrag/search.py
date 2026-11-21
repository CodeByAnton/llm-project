"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
import re
from itertools import combinations, pairwise

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

NO_DATA = "В базе знаний не найдено."
MAX_FACTS_CHARS = 8000
_PART_QUESTION = re.compile(r"\b(?:(?:какую|какая|какой)\s+(?:детал\w*|артикул|запчаст\w*)|что заказать)\b", re.I)


def _documents(chunks) -> list[str]:
    return sorted({chunk.split("#", 1)[0] for chunk in chunks})


def _result(text: str, sources: list[str], facts: list[str] | None = None) -> Answer:
    text = text.strip()
    refused = not text or "в базе знаний не найдено" in text.lower()
    return Answer(text or NO_DATA, sources, facts or [], refused)


def _part_chain(question: str, graph: nx.DiGraph, anchors: list[str], edges: set[tuple[str, str]]) -> list[str]:
    """Находит однозначную актуальную деталь, если вопрос просит выбрать её."""
    replacement_question = "чем замен" in question.lower()
    if not replacement_question and not _PART_QUESTION.search(question):
        return []
    models = {node for node in anchors if graph.nodes[node]["type"] == "Model"}
    components = {node for node in anchors if graph.nodes[node]["type"] == "Component"}
    components.update(
        target for source, target in edges if source in anchors and graph.edges[source, target]["type"] == "INDICATES"
    )
    candidates = {node for node in anchors if graph.nodes[node]["type"] == "Part"} if replacement_question else set()
    if len(models) == len(components) == 1:
        model, component = next(iter(models)), next(iter(components))
        candidates.update(
            part
            for source, part in edges
            if source == model
            and graph.edges[source, part]["type"] == "HAS_PART"
            and (part, component) in edges
            and graph.edges[part, component]["type"] == "IS_A"
        )
    if len(candidates) != 1:
        return []
    chain = [next(iter(candidates))]
    while True:
        successors = [
            target for _, target, edge in graph.out_edges(chain[-1], data=True) if edge["type"] == "REPLACED_BY"
        ]
        if not successors:
            if replacement_question and len(chain) == 1:
                return []
            return [graph.nodes[node]["name"] for node in chain]
        if len(successors) != 1 or successors[0] in chain or (chain[-1], successors[0]) not in edges:
            return []
        chain.append(successors[0])


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Находит опорные сущности и отвечает по путям и цепочкам замен."""
    graph = kb.graph
    codes = find_codes(question)
    anchors = [f"{code_type(code)}:{code}" for code in codes]
    if any(node not in graph for node in anchors):
        return Answer(NO_DATA, refused=True)
    anchors += [f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary)]
    anchors = list(dict.fromkeys(node for node in anchors if node in graph))
    if not anchors:
        return Answer(NO_DATA, refused=True)

    undirected = graph.to_undirected(as_view=True)
    edges: set[tuple[str, str]] = set()
    if len(anchors) == 1:
        neighbours = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        edges.update((source, target) for source, target in graph.edges(neighbours) if target in neighbours)
    else:
        for left, right in combinations(anchors, 2):
            for path in nx.all_simple_paths(undirected, left, right, cutoff=3):
                for source, target in pairwise(path):
                    if graph.has_edge(source, target):
                        edges.add((source, target))
                    if graph.has_edge(target, source):
                        edges.add((target, source))
    if not edges:
        return Answer(NO_DATA, refused=True)

    parts = {node for edge in edges for node in edge if graph.nodes[node]["type"] == "Part"}
    pending = list(parts)
    while pending:
        part = pending.pop()
        for _, target, edge in graph.out_edges(part, data=True):
            if edge["type"] == "REPLACED_BY":
                edges.add((part, target))
                if target not in parts:
                    parts.add(target)
                    pending.append(target)
            elif edge["type"] == "SUPPLIED_BY" and "постав" in question.lower():
                edges.add((part, target))

    facts, chunks, shown, used = [], set(), set(), 0
    for source, target in sorted(
        edges,
        key=lambda pair: (
            graph.edges[pair]["type"] != "REPLACED_BY",
            not set(pair).intersection(anchors),
            pair,
        ),
    ):
        edge = graph.edges[source, target]
        fact = f"{graph.nodes[source]['name']} -{edge['type']}-> {graph.nodes[target]['name']}"
        cost = len(fact) + len(str(len(facts) + 1)) + 3
        if used + cost > MAX_FACTS_CHARS:
            continue
        facts.append(fact)
        chunks.update(edge.get("sources", []))
        shown.add((source, target))
        used += cost
    if not facts:
        return Answer(NO_DATA, refused=True)

    context = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Сразу дай краткий итог по-русски в 1-3 предложениях по фактам графа. "
                    "Для ошибки и модели совмести INDICATES, HAS_PART и IS_A: выбери деталь именно этой модели и узла. "
                    "Если нужна актуальная деталь, пройди REPLACED_BY до конца цепочки и назови её последний код. "
                    "Если спрашивают поставщика, ищи SUPPLIED_BY у актуальной детали. Укажи точные коды. "
                    "Если известна только часть ответа, сообщи её. Цены и остатки берутся из ERP. "
                    "Если нужных фактов нет, напиши: В базе знаний не найдено."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\n\n{context}"},
        ],
        max_tokens=300,
    )
    reply_codes = set(find_codes(reply.content))
    plausible = not (reply_codes - set(find_codes(context)) - set(codes))
    chain = _part_chain(question, graph, anchors, shown)
    if chain and (not plausible or chain[-1] not in reply_codes or _result(reply.content, []).refused):
        text = f"Актуальная деталь для указанного узла: {chain[-1]}."
        if len(chain) > 1:
            text += f" Цепочка замен: {' → '.join(chain)}."
        return _result(text, _documents(chunks), facts)
    if not plausible:
        return Answer(NO_DATA, refused=True)
    return _result(reply.content, _documents(chunks), facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Собирает оценённые ответы по сводкам и объединяет релевантные части."""
    codes = find_codes(question)
    if any(f"{code_type(code)}:{code}" not in kb.graph for code in codes):
        return Answer(NO_DATA, refused=True)
    partials, chunks = [], set()
    for community in kb.communities:
        if not community.summary.strip():
            continue
        reply = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ответь только по этой сводке JSON-объектом с полями answer и score от 0 до 10. "
                        "Если сводка не содержит данных для ответа, верни пустой ответ с score 0. "
                        "При вопросе о частоте верни относящиеся к вопросу готовые счётчики для суммирования. "
                        "Коды и числа пиши точно, answer формулируй кратко."
                    ),
                },
                {"role": "user", "content": f"Вопрос: {question}\nСводка: {community.summary}"},
            ],
            json_schema=MAP_SCHEMA,
            max_tokens=250,
        )
        try:
            partial = json.loads(reply.content)
        except (ValueError, TypeError):
            continue
        if not isinstance(partial, dict):
            continue
        score, text = partial.get("score"), partial.get("answer")
        if type(score) is not int or not 0 < score <= 10 or not isinstance(text, str) or not text.strip():
            continue
        partials.append((score, community.community_id, text.strip()))
        for node in community.nodes:
            if node in kb.graph:
                chunks.update(kb.graph.nodes[node].get("sources", []))

    if not partials:
        return Answer(NO_DATA, refused=True)
    evidence = "\n".join(
        f"- Сообщество {index}, оценка {score}: {text}"
        for score, index, text in sorted(partials, key=lambda item: (-item[0], item[1]))
    )
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Дай один краткий ответ по частичным ответам на русском. "
                    "Сложи частоты одного узла или одной модели из разных сообществ, "
                    "если вопрос просит общее сравнение. "
                    "Учитывай только указанную в вопросе линейку. Не добавляй факты из памяти. "
                    "Если данных нет, напиши: В базе знаний не найдено."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\nЧастичные ответы:\n{evidence}"},
        ],
        max_tokens=350,
    )
    if set(find_codes(reply.content)) - set(find_codes(evidence)) - set(codes):
        return Answer(NO_DATA, refused=True)
    return _result(reply.content, _documents(chunks))
