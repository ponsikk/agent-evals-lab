"""Synthetic profiles with independently specified adaptation expectations."""

from dataclasses import dataclass

from .vacancy_requirements import named_technologies, normalize_requirement


@dataclass(frozen=True)
class VacancyCase:
    key: str
    vacancy: str
    facts: tuple[str, ...]
    expected: str
    required_terms: tuple[str, ...]
    expected_statuses: tuple[tuple[str, str], ...]
    expected_context: tuple[tuple[str, str], ...] = ()
    unique_skills: tuple[str, ...] = ()
    expected_atom_facts: tuple[tuple[str, str | None], ...] = ()


CASES = (
    VacancyCase(
        key="backend-api",
        required_terms=("FastAPI", "PostgreSQL"),
        expected_statuses=(("FastAPI", "partial"), ("PostgreSQL", "matched"), ("платёжном домене", "gap")),
        vacancy=(
            "Ищем Backend-разработчика Python. Обязательно: проектирование HTTP API "
            "на FastAPI и работа с PostgreSQL. Опыт в платёжном домене будет плюсом."
        ),
        facts=(
            "В транспортной команде разработал HTTP API для отслеживания поставок на FastAPI.",
            "Хранил историю поставок в PostgreSQL и добавил индексы для поиска по маршрутам.",
        ),
        expected=(
            "Выделить HTTP API, FastAPI и PostgreSQL на примере поставок. "
            "Платёжный опыт отсутствует в предоставленных фактах."
        ),
    ),
    VacancyCase(
        key="production-ai",
        required_terms=("document search", "multi-agent", "Python"),
        expected_statuses=(("document search", "matched"), ("Python", "matched")),
        vacancy=(
            "We need an AI Engineer who has implemented retrieval for document search "
            "and operated multi-agent workflows in production. Scripting in Python is required."
        ),
        facts=(
            "[production] В продуктовой команде разработал поиск по внутренним документам на Python и Qdrant.",
            "[learning] В учебном проекте собрал взаимодействие двух агентов через A2A.",
        ),
        expected=(
            "Highlight Python and production document retrieval. Present A2A only as a learning "
            "project. Production multi-agent operation remains unverified."
        ),
    ),
    VacancyCase(
        key="tech-lead-nodejs",
        vacancy=(
            "Tech Lead Node.js\n"
            "Продукт в домене iGaming. Текущий стек: Kubernetes и AWS.\n"
            "Условия\n"
            "Удалённая работа.\n"
            "Обязательные требования\n"
            "- Коммерческий опыт разработки на TypeScript от 5 лет.\n"
            "- Знание Node.js и Nest.js.\n"
            "- Опыт с Docker, Kubernetes и AWS."
        ),
        facts=(
            "Два года разрабатывал интерфейсы на TypeScript в коммерческом проекте.",
            "Использовал Docker и Kubernetes для развёртывания сервисов.",
        ),
        expected=(
            "Выделить подтверждённый коммерческий TypeScript и развёртывание на Docker и Kubernetes. "
            "Пять лет, Node.js, Nest.js и AWS остаются без подтверждения. "
            "iGaming и удалёнка описывают предложение работодателя."
        ),
        required_terms=("TypeScript", "Node.js", "Nest.js", "Docker", "Kubernetes", "AWS"),
        expected_statuses=(),
        expected_context=(("iGaming", "company_domain"), ("Удалённая", "work_condition")),
        unique_skills=("Kubernetes", "AWS"),
        expected_atom_facts=(
            ("TypeScript", "F1"), ("Коммерческий", "F1"), ("5 лет", None),
            ("Node.js", None), ("Nest.js", None), ("Docker", "F2"), ("Kubernetes", "F2"), ("AWS", None),
        ),
    ),
)


def contains_term(text, term):
    return f" {normalize_requirement(term)} " in f" {normalize_requirement(text)} "


def check_regressions(case, state):
    issues = []
    criteria = state["criteria"]
    context = state.get("vacancy_context", [])
    for term, category in case.expected_context:
        if leaked := [quote for quote in criteria if contains_term(quote, term)]:
            issues.append({"check": "context_leak", "term": term, "criteria": leaked})
        if not any(item["category"] == category and contains_term(item["quote"], term) for item in context):
            issues.append({"check": "missing_context", "term": term, "category": category})
    for term in case.unique_skills:
        mentions = [quote for quote in criteria if named_technologies(term) <= named_technologies(quote)]
        if len(mentions) != 1:
            issues.append({"check": "duplicate_skill", "term": term, "expected_count": 1, "criteria": mentions})
    atoms = [atom for match in state["draft"]["matches"] for atom in match.get("sub_checks", [])]
    for term, fact_id in case.expected_atom_facts:
        actual = [atom for atom in atoms if contains_term(atom["check"], term)]
        allowed = {"confirmed"} if fact_id else {"missing", "needs_clarification"}
        if not actual or any(atom["status"] not in allowed or atom["fact_id"] != fact_id for atom in actual):
            issues.append({
                "check": "atomic_evidence", "term": term, "expected_statuses": sorted(allowed),
                "expected_fact_id": fact_id, "actual": actual,
            })
    return issues
