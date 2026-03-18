from __future__ import annotations

import logging
import sqlite3
from datetime import datetime

from memory.node import Entity, MemoryLink, MemoryNode
from memory.schema import ALL_STATEMENTS

logger = logging.getLogger("llm_memory.store")


class MemoryStore:
    """Raw SQLite CRUD. Only module that imports sqlite3."""

    def __init__(self, db_path: str) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        for stmt in ALL_STATEMENTS:
            self._conn.execute(stmt)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- Nodes ----------------------------------------------------------------

    def insert_node(self, node: MemoryNode) -> None:
        sql = "INSERT INTO nodes (id, content, bucket, entity, confidence, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
        values = (
            node.id,
            node.content,
            node.bucket,
            node.entity.value,   # entity is an Enum (need the string "player"/"character)"
            node.confidence,
            node.created_at.isoformat(),   # SQLite stores dates as text
            node.updated_at.isoformat(),
        )
        self._conn.execute(sql, values)
        self._conn.commit()

    def get_node(self, node_id: str) -> MemoryNode | None:
        get = "SELECT * FROM nodes WHERE id = ?"
        cursor = self._conn.execute(get, (node_id,))
        result = cursor.fetchone()
        if result:
            return MemoryNode(
                id=result[0],
                content=result[1],
                bucket=result[2],
                entity=Entity(result[3]),                    # string to Enum
                confidence=result[4],
                created_at=datetime.fromisoformat(result[5]), # string to datetime
                updated_at=datetime.fromisoformat(result[6]),
            )
        else:
            return None

    def query_nodes_by_bucket(
        self, bucket: str, entity: Entity
    ) -> list[MemoryNode]:
        get = "SELECT * FROM nodes WHERE bucket = ? AND entity = ?"
        cursor = self._conn.execute(get, (bucket, entity.value,))
        result = cursor.fetchall()
        node_list: list[MemoryNode] = []
        for i in result:
            node_list.append(MemoryNode(id=i[0], content=i[1], bucket=i[2], entity=Entity(i[3]),
                                   confidence=i[4], created_at=datetime.fromisoformat(i[5]),
                                   updated_at=datetime.fromisoformat(i[6]),))
        return node_list
        

    def update_node(self, node_id: str, **kwargs: str | float) -> None:
        set_clause = ", ".join(f"{key} = ?" for key in kwargs)
        values = (*kwargs.values(), node_id)
        sql = f"UPDATE nodes SET {set_clause} WHERE id = ?"
        self._conn.execute(sql, values)
        self._conn.commit()
        if not kwargs:
            return

    def find_node_by_content(self, content: str) -> MemoryNode | None:
        cursor = self._conn.execute("SELECT * FROM nodes WHERE content = ?", (content,))
        result = cursor.fetchone()
        if result is None:
            return None
        return MemoryNode(
            id=result[0],
            content=result[1],
            bucket=result[2],
            entity=Entity(result[3]),
            confidence=result[4],
            created_at=datetime.fromisoformat(result[5]),
            updated_at=datetime.fromisoformat(result[6]),
        )

    def list_buckets(self, entity: Entity | None = None) -> dict[str, int]:
        #gets entity, return dict of bucket, node count
        if entity is not None:
            sql = "SELECT bucket, COUNT(*) FROM nodes WHERE entity = ? GROUP BY bucket"
            cursor = self._conn.execute(sql, (entity.value,))
        else:
            sql = "SELECT bucket, COUNT(*) FROM nodes GROUP BY bucket"
            cursor = self._conn.execute(sql)
        return dict(cursor.fetchall())



    # -- Links ----------------------------------------------------------------

    def insert_link(self, link: MemoryLink) -> None:
        sql = "INSERT INTO links (id, source_id, target_id, relation, created_at) VALUES (?, ?, ?, ?, ?)"
        values = (
            link.id,
            link.source_id,
            link.target_id,
            link.relation,
            link.created_at.isoformat()
        )
        self._conn.execute(sql, values)
        self._conn.commit()

    def get_links_from(self, source_id: str) -> list[MemoryLink]:
        get = "SELECT * FROM links WHERE source_id = ?"
        cursor = self._conn.execute(get, (source_id,))
        result = cursor.fetchall()
        link_list: list[MemoryLink] = []
        for i in result:
            link_list.append(MemoryLink(id=i[0], source_id=i[1], target_id=i[2], relation=i[3],
                                   created_at=datetime.fromisoformat(i[4]),))
        return link_list
