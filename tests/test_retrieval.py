"""Small labelled retrieval check against the seeded Qdrant instance."""

import unittest

from lab.knowledge import search

QUERIES = {
    "Свободное время мастера, рабочие смены и длительность услуги": "appointment_slots",
    "Напомнить клиенту по SMS до приёма": "appointment_reminder",
    "Остаток товара и резерв при отмене заказа": "stock",
    "Подставить реквизиты и таблицы в Word": "docx",
    "Учитывать рабочие часы и просрочки по SLA": "sla",
    "Сравнить выручку в разрезе филиалов за период": "dashboard",
    "Создать XLSX с выбранными колонками": "xlsx",
    "Локальные изменения офлайн при восстановлении сети": "offline_sync",
}


class Retrieval(unittest.TestCase):
    def test_control_queries(self):
        top1 = top3 = 0
        for query, expected in QUERIES.items():
            hits = search(query)
            ids = [hit["id"] for hit in hits]
            top1 += int(ids[0] == expected)
            top3 += int(expected in ids)
            with self.subTest(query=query):
                self.assertIn(expected, ids)
                self.assertTrue(all(hit["synthetic"] for hit in hits))
        print(f"Top-1: {top1}/{len(QUERIES)}, top-3: {top3}/{len(QUERIES)}")
