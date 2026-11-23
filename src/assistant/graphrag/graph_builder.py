"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

from collections import defaultdict

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult, Relation


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет факты и считает вес по числу различных чанков."""
    node_sources: dict[Entity, set[str]] = defaultdict(set)
    edge_sources: dict[Relation, set[str]] = defaultdict(set)
    for result in results:
        for entity in result.entities:
            node_sources[entity].add(result.chunk_id)
        for relation in result.relations:
            if relation.matches_schema() and relation.subject != relation.object:
                edge_sources[relation].add(result.chunk_id)
                node_sources[relation.subject].add(result.chunk_id)
                node_sources[relation.object].add(result.chunk_id)

    graph = nx.DiGraph(conflicts=0)
    for entity, chunks in sorted(node_sources.items(), key=lambda item: item[0].node_id):
        graph.add_node(entity.node_id, name=entity.name, type=entity.type, sources=sorted(chunks))
    for relation, chunks in sorted(edge_sources.items(), key=lambda item: (len(item[1]), item[0].type)):
        graph.add_edge(
            relation.subject.node_id,
            relation.object.node_id,
            type=relation.type,
            weight=len(chunks),
            sources=sorted(chunks),
        )
    for source, target, edge in list(graph.edges(data=True)):
        if edge["type"] != "REPLACED_BY" or source >= target:
            continue
        reverse = graph.get_edge_data(target, source, {})
        if reverse.get("type") != "REPLACED_BY":
            continue
        if edge["weight"] <= reverse["weight"]:
            graph.remove_edge(source, target)
        if reverse["weight"] <= edge["weight"]:
            graph.remove_edge(target, source)
        graph.graph["conflicts"] += 1
    return graph
