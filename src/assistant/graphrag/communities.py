"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter, defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

SEED = 7


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает взвешенную неориентированную проекцию алгоритмом Лувена."""
    projection = nx.Graph()
    projection.add_nodes_from(sorted(graph))
    for source, target, edge in sorted(graph.edges(data=True)):
        previous = projection.get_edge_data(source, target, {}).get("weight", 0)
        projection.add_edge(source, target, weight=previous + edge.get("weight", 1))
    if projection.size(weight="weight"):
        partitions = nx.community.louvain_communities(projection, weight="weight", seed=SEED)
    else:
        partitions = [{node} for node in projection]
    return [Community(index, nodes) for index, nodes in enumerate(sorted(map(sorted, partitions)))]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Формулирует сводку из фактов и заранее посчитанных частот отказов."""
    nodes = set(community.nodes)
    failures: dict[str, Counter] = defaultdict(Counter)
    model_failures: dict[str, Counter] = defaultdict(Counter)
    discontinued: dict[str, set[str]] = defaultdict(set)
    facts = []
    for source in community.nodes:
        outgoing = sorted(graph.out_edges(source, data=True))
        source_name = graph.nodes[source]["name"]
        lines = [graph.nodes[target]["name"] for _, target, edge in outgoing if edge["type"] == "BELONGS_TO"]
        for _, target, edge in outgoing:
            kind, weight = edge["type"], edge.get("weight", 1)
            target_name = graph.nodes[target]["name"]
            if target in nodes or kind in {"REPLACED_BY", "HAS_PART", "BELONGS_TO", "FAILED"}:
                facts.append(f"{source_name} -{kind}-> {target_name} (вес {weight})")
            # Граничное ребро отказа учитывается только там, где находится модель.
            if kind == "FAILED":
                for name in lines or [source_name]:
                    failures[name][target_name] += weight
                    model_failures[name][source_name] += weight
            if kind == "HAS_PART" and any(link["type"] == "REPLACED_BY" for link in graph[target].values()):
                for name in lines:
                    discontinued[name].add(target_name)
    counts = [
        f"{name}: " + ", ".join(f"{component} = {qty}" for component, qty in counter.most_common())
        for name, counter in sorted(failures.items())
    ]
    models = [
        f"{name}: " + ", ".join(f"{model} = {qty}" for model, qty in counter.most_common())
        for name, counter in sorted(model_failures.items())
    ]
    parts = [f"{name}: {', '.join(sorted(codes))}" for name, codes in sorted(discontinued.items())]
    stats = [
        f"{label}: {'; '.join(values)}."
        for label, values in (
            ("Частоты отказов по узлам из рёбер FAILED", counts),
            ("Частоты отказов по моделям", models),
            ("Снятые детали из руководств по линейкам", parts),
        )
        if values
    ]
    statistics = "\n".join(stats)
    members = ", ".join(graph.nodes[node]["name"] for node in community.nodes)
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Напиши сводку сообщества графа на русском, до 150 слов. Используй только данные ниже. "
                    "Сохрани точные коды и направления замен. Опиши наиболее важные связи. "
                    "Готовые частоты и списки снятых деталей уже приложены, их повторять не нужно."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Узлы: {members}\n{statistics}\nФакты сообщества:\n" + "\n".join(facts)
                ),
            },
        ],
        max_tokens=360,
    )
    return " ".join([*statistics.split(), *reply.content.split()][:150])
