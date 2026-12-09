"""
Vector memory module using ChromaDB for long-term recall (RAG).
"""

import logging
import time
import threading
from typing import List, Dict, Any, Optional
import os

try:
    import chromadb
    from chromadb.config import Settings
    from chromadb.utils import embedding_functions
except ImportError:
    chromadb = None

from ..utils.config import config
from .crypto import crypto_available, load_or_create_key

logger = logging.getLogger(__name__)

try:
    from cryptography.fernet import Fernet, InvalidToken
except ImportError:
    Fernet = None  # type: ignore
    InvalidToken = Exception  # type: ignore


class VectorMemory:
    """Manages long-term memory using vector embeddings with optional at-rest encryption."""

    def __init__(
        self,
        persistence_path: str = "data/memory_db",
        encrypt: Optional[bool] = None,
        memory_key: Optional[bytes] = None,
    ):
        self.enabled = config.memory.enabled
        self.persistence_path = persistence_path
        self.collection = None
        self.client = None
        self.embedding_fn = None
        self.pending = []
        self.pending_lock = threading.Lock()
        self.batch_embeddings = config.memory.batch_embeddings
        self.batch_size = config.memory.batch_size
        self.batch_flush_seconds = config.memory.batch_flush_seconds
        self.max_items = config.memory.max_items
        self.prune_to = config.memory.prune_to
        self.prune_strategy = config.memory.prune_strategy
        self.importance_threshold = config.memory.importance_threshold
        self.encrypt_enabled = bool(getattr(config.memory, "encrypt", True)) if encrypt is None else bool(encrypt)
        self._fernet = None
        self._locked = False
        if self.encrypt_enabled and crypto_available() and Fernet is not None:
            key_file = getattr(config.memory, "key_file", "data/.memory_key")
            key = memory_key or load_or_create_key(key_file)
            self._fernet = Fernet(key)

    def set_key(self, key: bytes) -> None:
        if Fernet is not None:
            self._fernet = Fernet(key)
        self._locked = False

    def lock(self) -> None:
        with self.pending_lock:
            self.pending = []
        self._fernet = None
        if self.encrypt_enabled:
            self._locked = True

    def is_locked(self) -> bool:
        return bool(
            getattr(self, "_locked", False)
            or (getattr(self, "encrypt_enabled", False) and getattr(self, "_fernet", None) is None)
        )

        if not self.enabled:
            logger.info("Vector memory disabled in config")
            return

        if chromadb is None:
            logger.warning("ChromaDB not installed. Vector memory disabled.")
            self.enabled = False
            return

        try:
            self.client = chromadb.PersistentClient(
                path=persistence_path,
                settings=Settings(anonymized_telemetry=False),
            )
            self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
            self.collection = self.client.get_or_create_collection(
                name="conversation_history",
                embedding_function=self.embedding_fn,
            )
            logger.info(f"Vector memory initialized at {persistence_path}")
            if self.batch_embeddings:
                self._start_flush_thread()

        except Exception as e:
            logger.error(f"Failed to initialize vector memory: {e}")
            self.enabled = False
    
    def _start_flush_thread(self):
        thread = threading.Thread(target=self._flush_loop, daemon=True)
        thread.start()

    def _flush_loop(self):
        while True:
            time.sleep(self.batch_flush_seconds)
            self.flush_pending()

    def add_memory(self, text: str, metadata: Dict[str, Any] = None):
        """Add a memory to the vector database."""
        if not self.enabled or not self.collection or self.is_locked():
            return
            
        try:
            # Ensure metadata values are strings, ints, floats, or bools
            clean_metadata = {}
            if metadata:
                for k, v in metadata.items():
                    if isinstance(v, (str, int, float, bool)):
                        clean_metadata[k] = v
                    else:
                        clean_metadata[k] = str(v)
            
            # Add timestamp
            clean_metadata["timestamp"] = time.time()
            importance = self._score_memory(text, clean_metadata)
            if importance < self.importance_threshold:
                return
            clean_metadata["importance"] = importance
            clean_metadata["topic"] = self._extract_topic(text)
            
            if self.batch_embeddings:
                with self.pending_lock:
                    self.pending.append((text, clean_metadata, f"mem_{time.time_ns()}"))
                    if len(self.pending) >= self.batch_size:
                        self.flush_pending()
            else:
                self._add_batch([text], [clean_metadata], [f"mem_{time.time_ns()}"])
                logger.debug(f"Added memory: {text[:50]}...")
                self._prune_if_needed()
            
        except Exception as e:
            logger.error(f"Failed to add memory: {e}")

    def _add_batch(self, docs: List[str], metas: List[Dict[str, Any]], ids: List[str]) -> None:
        fernet = getattr(self, "_fernet", None)
        embedding_fn = getattr(self, "embedding_fn", None)
        if fernet is not None and callable(embedding_fn):
            embeddings = embedding_fn(docs)
            stored_docs = ["[encrypted]" for _ in docs]
            stored_metas = []
            for doc, meta in zip(docs, metas):
                m = dict(meta)
                m["enc_text"] = fernet.encrypt(doc.encode("utf-8")).decode("ascii")
                stored_metas.append(m)
            self.collection.add(
                documents=stored_docs,
                embeddings=embeddings,
                metadatas=stored_metas,
                ids=ids,
            )
            return
        if fernet is not None:
            stored_docs = ["[encrypted]" for _ in docs]
            stored_metas = []
            for doc, meta in zip(docs, metas):
                m = dict(meta)
                m["enc_text"] = fernet.encrypt(doc.encode("utf-8")).decode("ascii")
                stored_metas.append(m)
            self.collection.add(documents=stored_docs, metadatas=stored_metas, ids=ids)
            return
        self.collection.add(documents=docs, metadatas=metas, ids=ids)

    def flush_pending(self):
        if not self.pending:
            return
        with self.pending_lock:
            batch = self.pending[:]
            self.pending = []
        try:
            docs = [item[0] for item in batch]
            metas = [item[1] for item in batch]
            ids = [item[2] for item in batch]
            self._add_batch(docs, metas, ids)
            logger.debug(f"Added {len(docs)} memories in batch")
            self._prune_if_needed()
        except Exception as e:
            logger.error(f"Failed to flush memory batch: {e}")

    def retrieve_relevant(
        self,
        query: str,
        limit: int = 3,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant memories for a query, optionally scoped by metadata filter."""
        if not self.enabled or not self.collection or not query or self.is_locked():
            return []

        try:
            if getattr(self, "pending", None):
                self.flush_pending()
            embedding_fn = getattr(self, "embedding_fn", None)
            query_kwargs: Dict[str, Any] = {"n_results": limit}
            if where:
                query_kwargs["where"] = where
            if callable(embedding_fn):
                query_kwargs["query_embeddings"] = embedding_fn([query])
            else:
                query_kwargs["query_texts"] = [query]

            try:
                results = self.collection.query(**query_kwargs)
            except TypeError:
                query_kwargs.pop("where", None)
                results = self.collection.query(**query_kwargs)

            memories = []
            documents = results.get("documents") or []
            metadatas = results.get("metadatas") or []
            distances = results.get("distances") or []
            fernet = getattr(self, "_fernet", None)
            if documents and documents[0]:
                for i, doc in enumerate(documents[0]):
                    meta = dict(metadatas[0][i]) if metadatas and metadatas[0] else {}
                    if where and any(meta.get(k) != v for k, v in where.items()):
                        continue
                    enc = meta.pop("enc_text", None)
                    if enc:
                        if fernet is None:
                            continue
                        try:
                            doc = fernet.decrypt(enc.encode("ascii")).decode("utf-8")
                        except InvalidToken:
                            continue
                    dist = distances[0][i] if distances and distances[0] else 0.0
                    memories.append({
                        "text": doc,
                        "metadata": meta,
                        "distance": dist,
                    })

            return memories

        except Exception as e:
            logger.error(f"Failed to retrieve memories: {e}")
            return []
    
    def _extract_topic(self, text: str) -> str:
        tokens = [t.strip(".,!?;:").lower() for t in text.split()]
        stopwords = {
            "the", "and", "a", "to", "of", "in", "is", "it", "for", "on", "with", "that",
            "this", "i", "you", "we", "they", "me", "my", "your", "our", "at"
        }
        keywords = [t for t in tokens if t and t not in stopwords]
        return keywords[0] if keywords else "general"

    def _score_memory(self, text: str, metadata: Dict[str, Any]) -> float:
        score = 0.1
        if metadata.get("emotion") in {"sad", "angry", "anxious"}:
            score += 0.3
        elif metadata.get("emotion") in {"happy", "calm"}:
            score += 0.15
        if "name" in text.lower():
            score += 0.2
        score += min(0.4, len(text) / 400.0)
        return min(1.0, score)

    def _prune_if_needed(self):
        if self.max_items <= 0:
            return
        try:
            count = self.collection.count()
            if count <= self.max_items:
                return
            target = max(0, self.prune_to)
            results = self.collection.get(include=["metadatas", "documents"])
            ids = results.get("ids", [])
            metas = results.get("metadatas", [])
            if not ids:
                return
            scored = []
            for mem_id, meta in zip(ids, metas):
                importance = 0.0
                if isinstance(meta, dict):
                    importance = float(meta.get("importance", 0.0))
                scored.append((importance, mem_id, meta))
            scored.sort(key=lambda x: x[0], reverse=True)

            if self.prune_strategy == "per_topic":
                keep_ids = []
                topic_counts = {}
                per_topic_limit = max(1, target // max(1, len(scored)))
                for importance, mem_id, meta in scored:
                    topic = (meta or {}).get("topic", "general")
                    if topic_counts.get(topic, 0) < per_topic_limit:
                        keep_ids.append(mem_id)
                        topic_counts[topic] = topic_counts.get(topic, 0) + 1
            else:
                keep_ids = [mem_id for _, mem_id, _ in scored[:target]]

            delete_ids = [mem_id for mem_id in ids if mem_id not in set(keep_ids)]
            if delete_ids:
                self.collection.delete(ids=delete_ids)
                logger.info(f"Pruned {len(delete_ids)} memories")
        except Exception as e:
            logger.error(f"Memory pruning failed: {e}")

    def clear(self):
        """Clear all memories and reset an empty collection."""
        with self.pending_lock:
            self.pending = []
        if self.client is not None:
            try:
                self.client.delete_collection("conversation_history")
            except Exception:
                pass
            try:
                self.collection = self.client.get_or_create_collection(
                    name="conversation_history",
                    embedding_function=self.embedding_fn,
                )
            except Exception as e:
                logger.error(f"Failed to recreate vector collection after clear: {e}")
                self.collection = None
        elif self.collection is not None and hasattr(self.collection, "items"):
            self.collection.items.clear()
