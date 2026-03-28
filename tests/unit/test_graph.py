"""Tests for knowledge graph store."""

import json
import pytest

from airrag.graph.store import Entity, GraphStore, Relationship


@pytest.fixture
def store(tmp_path):
    path = str(tmp_path / "graph.json")
    return GraphStore(persist_path=path)


@pytest.fixture
def populated_store(store):
    store.add_entity(Entity(name="Bandra West", entity_type="location"))
    store.add_entity(Entity(name="Property A", entity_type="property", properties={"price": "2.5 Cr"}))
    store.add_entity(Entity(name="Property B", entity_type="property", properties={"price": "1.8 Cr"}))
    store.add_entity(Entity(name="Linking Road", entity_type="location"))
    store.add_relationship(Relationship(source="Property A", target="Bandra West", relation="located_in"))
    store.add_relationship(Relationship(source="Property B", target="Bandra West", relation="located_in"))
    store.add_relationship(Relationship(source="Bandra West", target="Linking Road", relation="nearby"))
    return store


class TestEntityCRUD:
    def test_add_entity(self, store):
        store.add_entity(Entity(name="Test", entity_type="location"))
        assert store.node_count == 1

    def test_add_duplicate_merges(self, store):
        store.add_entity(Entity(name="Test", entity_type="location", source_chunk_ids=[1]))
        store.add_entity(Entity(name="Test", entity_type="location", source_chunk_ids=[2]))
        assert store.node_count == 1
        entity = store.get_entity("test")
        assert sorted(entity.source_chunk_ids) == [1, 2]

    def test_get_entity_case_insensitive(self, store):
        store.add_entity(Entity(name="Bandra West", entity_type="location"))
        assert store.get_entity("bandra west") is not None
        assert store.get_entity("BANDRA WEST") is not None

    def test_get_nonexistent_entity(self, store):
        assert store.get_entity("nope") is None

    def test_search_entities(self, populated_store):
        results = populated_store.search_entities("property")
        assert len(results) == 2

    def test_search_entities_no_match(self, populated_store):
        results = populated_store.search_entities("nonexistent")
        assert len(results) == 0


class TestRelationships:
    def test_add_relationship(self, store):
        store.add_entity(Entity(name="A"))
        store.add_entity(Entity(name="B"))
        store.add_relationship(Relationship(source="A", target="B", relation="related_to"))
        assert store.edge_count == 1

    def test_get_neighbors(self, populated_store):
        neighbors = populated_store.get_neighbors("bandra west", max_hops=1)
        names = {n["name"] for n in neighbors}
        assert "property a" in names
        assert "property b" in names
        assert "linking road" in names

    def test_get_neighbors_2_hops(self, populated_store):
        neighbors = populated_store.get_neighbors("property a", max_hops=2)
        names = {n["name"] for n in neighbors}
        # property a -> bandra west -> linking road (2 hops)
        assert "bandra west" in names
        assert "linking road" in names

    def test_get_neighbors_nonexistent(self, populated_store):
        neighbors = populated_store.get_neighbors("nonexistent")
        assert neighbors == []


class TestPersistence:
    def test_save_and_load(self, tmp_path):
        path = str(tmp_path / "graph.json")
        store1 = GraphStore(persist_path=path)
        store1.add_entity(Entity(name="Test", entity_type="location"))
        store1.add_relationship(Relationship(source="A", target="B", relation="rel"))
        store1.save()

        store2 = GraphStore(persist_path=path)
        loaded = store2.load()
        assert loaded is True
        assert store2.node_count == 1
        assert store2.edge_count == 1
        assert store2.get_entity("test") is not None

    def test_load_nonexistent(self, tmp_path):
        store = GraphStore(persist_path=str(tmp_path / "nope.json"))
        assert store.load() is False

    def test_clear(self, populated_store):
        populated_store.clear()
        assert populated_store.node_count == 0
        assert populated_store.edge_count == 0


class TestSourceChunks:
    def test_get_source_chunks(self, store):
        store.add_entity(Entity(name="Test", source_chunk_ids=[1, 5, 10]))
        assert store.get_source_chunks("test") == [1, 5, 10]

    def test_get_source_chunks_nonexistent(self, store):
        assert store.get_source_chunks("nope") == []
