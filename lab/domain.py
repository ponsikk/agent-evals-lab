from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["demo", "live"]
Policy = Literal["baseline", "final", "staged"]
BASE = "Нужен сервис бронирования переговорок. Сотрудник выбирает слот. Одновременные запросы разных сотрудников не должны создавать две брони. Повтор запроса после потери ответа возвращает прежнюю бронь."
CHANGE = (
    BASE
    + " Добавить еженедельные серии и перенос одной встречи без изменения остальных."
)


RECOVERY = "Нужен сервис для брони переговорок. Один слот может занять только один сотрудник. При повторном нажатии после потери ответа покажите ту же бронь."


class Requirement(BaseModel):
    key: str = Field(min_length=1)
    title: str = Field(min_length=1)
    acceptance: str = Field(min_length=1)


class Specification(BaseModel):
    title: str
    requirements: list[Requirement] = Field(min_length=1, max_length=35)
    questions: list[str]


class Work(BaseModel):
    key: str
    title: str
    manual: int = Field(ge=1, le=10000)
    assisted: int = Field(ge=1, le=10000)
    basis: str = Field(min_length=1)


class Budget(BaseModel):
    rows: list[Work] = Field(min_length=1, max_length=100)


# Hand-authored teaching data in person-hours. Includes design and acceptance work.
CATALOG = {
    "contract": (
        "Согласовать правила и контракт API",
        2,
        2,
        "Определены участники и результат бронирования.",
    ),
    "booking": (
        "Создать бронь переговорки",
        8,
        2,
        "Сотрудник получает идентификатор созданной брони.",
    ),
    "conflict": (
        "Конкурентное бронирование одного слота",
        4,
        3,
        "Два сотрудника одновременно получают одну бронь и один отказ.",
    ),
    "retry": (
        "Повтор после потери ответа",
        4,
        2,
        "Повтор с тем же ключом возвращает исходный идентификатор.",
    ),
    "qa": (
        "Приёмка основного сценария",
        4,
        3,
        "Проверены успех, конфликт и повтор операции.",
    ),
    "series": (
        "Еженедельная серия и исключения",
        8,
        5,
        "Перенос отдельной встречи сохраняет остальные даты.",
    ),
    "series_qa": (
        "Приёмка конфликтов при переносе",
        4,
        3,
        "Занятый слот отклонён, серия сохранена.",
    ),
}


def demo_keys(brief: str) -> list[str]:
    if brief not in (BASE, CHANGE, RECOVERY):
        raise ValueError(
            "Демо поддерживает учебные брифы из списка. Для своего текста выберите Live."
        )
    return list(CATALOG) if brief == CHANGE else list(CATALOG)[:5]
