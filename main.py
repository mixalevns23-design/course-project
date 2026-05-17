import os
import json
import time
import numpy as np
import tkinter as tk
from sklearn.feature_extraction.text import TfidfVectorizer
from tkinter import ttk, messagebox, filedialog, scrolledtext
from typing import List, Dict
from abc import ABC, abstractmethod
import math


# ==================== 1. МОДЕЛИ ЭМБЕДДИНГОВ ====================
class EmbeddingBackend(ABC):
    @abstractmethod
    def get_vector(self, text: str) -> np.ndarray:
        pass

    @abstractmethod
    def compute_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass


class TFIDFBackend(EmbeddingBackend):
    def __init__(self):
        # Инициализация векторайзера
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self._name = "TF-IDF (Классический)"
        self._is_fitted = False  # Флаг состояния обучения

    def fit(self, texts: List[str]):
        """Обучает векторайзер на переданном корпусе заметок"""
        self.vectorizer.fit_transform(texts)
        self._is_fitted = True

    def get_vector(self, text: str) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("TF-IDF векторайзер не обучен. Сначала вызовите fit().")
        return self.vectorizer.transform([text]).toarray().flatten()

    def compute_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-9))

    @property
    def name(self) -> str:
        return self._name


class SentenceBERTBackend(EmbeddingBackend):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self._name = f"Sentence-BERT ({model_name})"  # Используем приватную переменную
        except ImportError:
            raise ImportError("Установите библиотеку: pip install sentence-transformers")

    def get_vector(self, text: str) -> np.ndarray:
        return self.model.encode([text], normalize_embeddings=True).flatten()

    def compute_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2))

    @property
    def name(self) -> str:
        return self._name


# ==================== 2. ЯДРО РЕКОМЕНДАЦИЙ ====================
class RecommenderEngine:
    def __init__(self, backend: EmbeddingBackend):
        self.backend = backend
        self.note_vectors = {}

    def index_notes(self, notes: Dict[str, str]):
        if hasattr(self.backend, 'fit') and not getattr(self.backend, '_is_fitted', True):
            self.backend.fit(list(notes.values()))

        self.note_vectors = {}
        for nid, text in notes.items():
            self.note_vectors[nid] = self.backend.get_vector(text)

    def recommend(self, target_id: str, k: int = 5, notes: Dict[str, str] = None) -> List[Dict]:
        if notes is None: return []
        if target_id not in self.note_vectors:
            # Переиндексация при первом запуске или изменении
            self.index_notes(notes)

        target_vec = self.note_vectors[target_id]
        similarities = []
        for nid, vec in self.note_vectors.items():
            if nid == target_id: continue
            sim = self.backend.compute_similarity(target_vec, vec)
            similarities.append((nid, sim, notes[nid]))

        # Сортировка по убыванию сходства
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Формирование результатов
        results = []
        for nid, sim, text in similarities[:k]:
            confidence = "Высокая" if sim > 0.75 else "Средняя" if sim > 0.5 else "Низкая"
            rationale = self._generate_rationale(text, notes[target_id], sim)
            results.append({
                "id": nid,
                "title": text[:50] + ("..." if len(text) > 50 else ""),
                "similarity": round(sim, 3),
                "confidence": confidence,
                "rationale": rationale,
                "full_text": text
            })
        return results

    def _generate_rationale(self, rec_text: str, target_text: str, sim: float) -> str:
        """Генерация объяснения на основе пересечения ключевых слов и сходства"""
        words_target = set(target_text.lower().split())
        words_rec = set(rec_text.lower().split())
        common = words_target.intersection(words_rec)
        if not common:
            return f"Система выявила семантическую близость в скрытых признаках текста (косинусное сходство: {sim:.3f})."
        sample_terms = ", ".join(list(common)[:3])
        return f"Обнаружены общие концепции: {sample_terms}. Векторная близость подтверждает смысловую связь."


# ==================== 3. УПРАВЛЕНИЕ ДАННЫМИ ====================
class NoteManager:
    def __init__(self, filepath="notes_data.json"):
        self.filepath = filepath
        self.notes = self._load()

    def _load(self) -> Dict[str, str]:
        if os.path.exists(self.filepath):
            with open(self.filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.notes, f, ensure_ascii=False, indent=2)

    def add(self, title: str, content: str) -> str:
        nid = f"note_{len(self.notes) + 1:03d}"
        self.notes[nid] = content
        self.save()
        return nid

    def update(self, nid: str, content: str):
        if nid in self.notes:
            self.notes[nid] = content
            self.save()

    def delete(self, nid: str):
        self.notes.pop(nid, None)
        self.save()


# ==================== 4. ДЕСКТОПНЫЙ ИНТЕРФЕЙС ====================
class NoteRecommenderApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Семантические рекомендации заметок (Курсовая)")
        self.root.geometry("1000x700")

        self.note_mgr = NoteManager()
        self.model_var = tk.StringVar(value="sbert")
        self.backends = {
            "tfidf": TFIDFBackend(),
            "sbert": SentenceBERTBackend()
        }
        self.current_engine = RecommenderEngine(self.backends["sbert"])
        self.selected_note_id = None

        self._build_ui()
        self._refresh_notes_list()

    def _build_ui(self):
        # Верхняя панель
        top_frame = ttk.Frame(self.root, padding="10")
        top_frame.pack(fill=tk.X)
        ttk.Label(top_frame, text="Модель эмбеддинга:").pack(side=tk.LEFT, padx=5)
        model_combo = ttk.Combobox(top_frame, textvariable=self.model_var, values=["sbert", "tfidf"], state="readonly")
        model_combo.pack(side=tk.LEFT, padx=5)
        model_combo.bind("<<ComboboxSelected>>", self._switch_model)
        ttk.Button(top_frame, text="Пересчитать индекс", command=self._reindex).pack(side=tk.LEFT, padx=5)

        # Основной разделитель
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Левая панель: список заметок + редактор
        left_frame = ttk.Frame(paned)
        paned.add(left_frame, weight=1)

        ttk.Label(left_frame, text="Ваши заметки").pack(anchor=tk.W, padx=5)
        self.notes_listbox = tk.Listbox(left_frame, height=10)
        self.notes_listbox.pack(fill=tk.X, padx=5)
        self.notes_listbox.bind("<<ListboxSelect>>", self._on_note_select)

        ttk.Button(left_frame, text="+ Добавить заметку", command=self._add_note_dialog).pack(pady=5)

        ttk.Label(left_frame, text="Редактор:").pack(anchor=tk.W, padx=5)
        self.text_editor = scrolledtext.ScrolledText(left_frame, height=10)
        self.text_editor.pack(fill=tk.BOTH, expand=True, padx=5)
        ttk.Button(left_frame, text="💾 Сохранить", command=self._save_note).pack(pady=5)

        # Правая панель: рекомендации
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=1)

        ttk.Label(right_frame, text="Рекомендуемые заметки").pack(anchor=tk.W, padx=5)
        self.rec_text = scrolledtext.ScrolledText(right_frame, state=tk.DISABLED)
        self.rec_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        ttk.Button(right_frame, text="🔍 Найти связанные заметки", command=self._run_recommendation).pack(pady=5)

        # Нижняя панель: метрики
        metrics_frame = ttk.LabelFrame(self.root, text="Оценка качества (Offline Metrics)", padding="10")
        metrics_frame.pack(fill=tk.X, padx=10, pady=5)
        self.metrics_label = ttk.Label(metrics_frame,
                                       text="Выберите модель и запустите рекомендации для сбора статистики.")
        self.metrics_label.pack()
        ttk.Button(metrics_frame, text="📊 Запустить демо-оценку (Precision@k, NDCG@k)",
                   command=self._run_metrics_demo).pack(pady=5)

    def _switch_model(self, event=None):
        model_key = self.model_var.get()
        self.current_engine = RecommenderEngine(self.backends[model_key])
        self._reindex()

    def _reindex(self):
        self.current_engine.index_notes(self.note_mgr.notes)
        self.metrics_label.config(text=f"✅ Индекс перестроен. Готово к поиску через {self.current_engine.backend.name}")

    def _refresh_notes_list(self):
        self.notes_listbox.delete(0, tk.END)
        for nid, text in self.note_mgr.notes.items():
            self.notes_listbox.insert(tk.END, f"{nid}: {text[:40]}...")

    def _on_note_select(self, event=None):
        try:
            idx = self.notes_listbox.curselection()[0]
            nid = list(self.note_mgr.notes.keys())[idx]
            self.selected_note_id = nid
            self.text_editor.delete(1.0, tk.END)
            self.text_editor.insert(tk.END, self.note_mgr.notes[nid])
        except IndexError:
            pass

    def _add_note_dialog(self):
        title = tk.simpledialog.askstring("Добавить заметку", "Название/тема:")
        if not title: return
        content = tk.simpledialog.askstring("Текст заметки", "Содержание:", parent=self.root)
        if content:
            nid = self.note_mgr.add(title, content)
            self._refresh_notes_list()
            messagebox.showinfo("Успех", f"Заметка {nid} сохранена.")

    def _save_note(self):
        if not self.selected_note_id:
            messagebox.showwarning("Внимание", "Сначала выберите заметку из списка.")
            return
        self.note_mgr.update(self.selected_note_id, self.text_editor.get(1.0, tk.END).strip())
        self._refresh_notes_list()
        self._reindex()

    def _run_recommendation(self):
        if not self.selected_note_id:
            messagebox.showwarning("Внимание", "Выберите заметку для анализа.")
            return
        start = time.time()
        recs = self.current_engine.recommend(self.selected_note_id, k=5, notes=self.note_mgr.notes)
        elapsed = round(time.time() - start, 3)

        self.rec_text.config(state=tk.NORMAL)
        self.rec_text.delete(1.0, tk.END)
        self.rec_text.insert(tk.END, f"⏱️ Время обработки: {elapsed}с | Модель: {self.current_engine.backend.name}\n\n")
        if not recs:
            self.rec_text.insert(tk.END, "Нет достаточного количества заметок для поиска связей.")
        else:
            for i, r in enumerate(recs, 1):
                self.rec_text.insert(tk.END, f"{i}. 📄 {r['title']}\n")
                self.rec_text.insert(tk.END, f"   🔹 Сходство: {r['similarity']} | Уверенность: {r['confidence']}\n")
                self.rec_text.insert(tk.END, f"   💡 Объяснение: {r['rationale']}\n\n")
        self.rec_text.config(state=tk.DISABLED)

    def _run_metrics_demo(self):
        """Демонстрация метрик из курсовой работы"""
        if len(self.note_mgr.notes) < 5:
            messagebox.showwarning("Недостаточно данных", "Для оценки нужно минимум 5 заметок.")
            return
        # Имитация ground-truth для демо
        k = 3
        true_pos = set(list(self.note_mgr.notes.keys())[:2])
        pred = self.current_engine.recommend(self.selected_note_id or list(self.note_mgr.notes.keys())[0], k=k,
                                             notes=self.note_mgr.notes)
        pred_ids = set(p["id"] for p in pred)

        prec = len(pred_ids.intersection(true_pos)) / k
        rec = len(pred_ids.intersection(true_pos)) / len(true_pos) if true_pos else 0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        # Упрощённый NDCG
        dcg = sum((2 ** int(p["id"] in true_pos) - 1) / math.log2(i + 2) for i, p in enumerate(pred))
        ideal_dcg = sum((2 ** 1 - 1) / math.log2(i + 2) for i in range(min(k, len(true_pos))))
        ndcg = dcg / ideal_dcg if ideal_dcg > 0 else 0

        self.metrics_label.config(
            text=f"Precision@{k}: {prec:.2f} | Recall@{k}: {rec:.2f} | F1@{k}: {f1:.2f} | NDCG@{k}: {ndcg:.2f} | Методы согласуются с §5 курсовой"
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = NoteRecommenderApp(root)
    root.mainloop()