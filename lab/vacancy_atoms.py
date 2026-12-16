"""Atomic evidence checks and deterministic aggregate statuses."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from .vacancy_requirements import (
    API_DESIGN, API_DESIGN_ACTION, STACK_WORDS, TECHNOLOGY, named_technologies,
    normalize_requirement, technology_list,
)

AtomicStatus = Literal["confirmed", "missing", "needs_clarification"]
ALTERNATIVE = re.compile(r"\b(?:или|or)\b", re.IGNORECASE)
ALTERNATIVE_FOLLOWUP = re.compile(
    r"\b(?:или\s+(?:их\s+)?аналогами|or\s+(?:equivalents?|(?:equivalent|similar)\s+tools?))"
    r"(?P<join>\s*,?\s+(?:и|and)\s+)(?=\w)",
    re.IGNORECASE,
)
CLOUD_PROVIDER = re.compile(r"\b(?:AWS|Azure|GCP)\b", re.IGNORECASE)
CLOUD_ALTERNATIVES = re.compile(
    rf"{CLOUD_PROVIDER.pattern}(?:\s*,\s*{CLOUD_PROVIDER.pattern})*"
    rf"\s*,?\s+(?:или|or)\s+{CLOUD_PROVIDER.pattern}",
    re.IGNORECASE,
)
CLOUD_STACK_END = re.compile(
    rf"\s*,?\s+\b(?:и|and)\s+(?P<choice>{CLOUD_ALTERNATIVES.pattern})[.!?]?\s*$",
    re.IGNORECASE,
)
STACK_SKILL = re.compile(
    rf"{TECHNOLOGY.pattern}|\b(?:реляционн\w*\s+баз\w*\s+данных|relational\s+databases?)\b",
    re.IGNORECASE,
)
STACK_QUALIFIERS = STACK_WORDS | {"работа", "уверенная", "уверенное", "уверенные", "strong", "proficiency", "in"}
CLOUD_EVIDENCE = {
    "aws": re.compile(r"\b(?:AWS|Amazon Web Services)\b", re.IGNORECASE),
    "azure": re.compile(r"\bAzure\b", re.IGNORECASE),
    "gcp": re.compile(r"\b(?:GCP|Google Cloud(?: Platform)?)\b", re.IGNORECASE),
}
DATA_LAYER_DESIGN = re.compile(
    r"\b(?:проектирова\w*|спроектирова\w*)\s+(?:\w+\s+){0,3}"
    r"(?:сло[ийяеё]\w*|модел\w*|схем\w*)\s+(?:данных|бд|баз[аы] данных)\b"
    r"|\bdesign(?:ed|ing)?\s+(?:(?:an?|the)\s+)?(?:data layers?|data models?|database schemas?)\b",
    re.IGNORECASE,
)
BACKEND_TERM = re.compile(r"\b(?:back[- ]?end|б[эе]к[эе]нд)\w*\b", re.IGNORECASE)
MOBILE_CONTEXT = re.compile(r"\b(?:мобильн\w*|mobile|android|ios)\b", re.IGNORECASE)
SERVER_TERM = re.compile(
    rf"{BACKEND_TERM.pattern}|\b(?:сервер\w*|server\w*|api)\b", re.IGNORECASE,
)
DURATION = re.compile(
    r"(?:от\s+|не менее\s+|минимум\s+|at least\s+)?\d+\s*\+?\s+(?:лет|год(?:а|ов)?|years?|месяц(?:а|ев)?|months?)\b",
    re.IGNORECASE,
)
CONTEXT = re.compile(r"\b(?:коммерческ\w+|промышленн\w+|commercial|production)\b", re.IGNORECASE)


DIRECT_USE = re.compile(
    r"^\s*(?:\[[^\]\n]+\]\s*)?(?:(?:я|i)\s+)?"
    r"(?:(?:\d+|один|два|три|четыре|пять|несколько)\s+(?:лет|год(?:а|ов)?|месяц(?:а|ев)?)\s+)?"
    r"(?:использовал[аи]?|работал[аи]?\s+с|used|worked with|"
    r"(?:разрабатывал[аи]?|разработал[аи]?|писал[аи]?)\s+[^.!?,;:\n]{1,90}?\s+на)\s+",
    re.IGNORECASE,
)
NON_AFFIRMATIVE = re.compile(
    r"\?|\b(?:не|нет|без|планировал[аи]?|возможно|not|never|without|would|could|might)\b",
    re.IGNORECASE,
)


# Reject a narrow class of inferences only when the cited line lacks even the
# subject of the requested action. A matching word never grants confirmation.
_ACTION_PATTERNS = (
    (r"\b(?:extend\w*|расшир\w*|доработ\w*)\b.{0,60}\b(?:endpoints?|[эе]ндпоинт\w*|ручк\w*)\b",
     r"\b(?:end[- ]?points?|[эе]ндпоинт\w*|ручк\w*|api|rest\w*|контроллер\w*|controllers?|routes?|маршрут\w*)\b"),
    (r"\b(?:design hand[- ]?(?:over|off)|передач\w* (?:дизайн\w*|макет\w*))\b",
     r"\b(?:design\w*|mockups?|layouts?|figma|макет\w*|дизайн\w*)\b"),
    (r"\b(?:work\w* with designers?|(?:работ\w*|взаимодейств\w*) с дизайнер\w*)\b",
     r"\b(?:designers?|design team|дизайнер\w*|команд\w* дизайна|ux|ui)\b"),
    (r"\b(?:client[- ]facing flows?|клиентск\w* сценари\w*)\b",
     r"\b(?:clients?|customers?|consumers?|клиент\w*|заказчик\w*|покупател\w*|b2[bc])\b"),
    (r"\b(?:проектирова\w*|спроектирова\w*|design(?:ed|ing)?)\b.{0,48}"
     r"\b(?:баз\w* данных|бд|схем\w*|databases?|schemas?)\b",
     r"\b(?:проектирова\w*|спроектирова\w*|моделирова\w*|схем\w*|design\w*|model(?:ed|led|ing)|schemas?)\b"),
    (r"\b(?:build\w*|built|maintain\w*|writ\w*|wrote|пиш\w*|писа\w*|поддерж\w*|собира\w*|собрал\w*)\b"
     r".{0,48}\bdocker[- ‑]?(?:images?|образ\w*|files?)\b",
     r"\b(?:dockerfile\w*|docker build|(?:docker|container)[- ‑]?(?:images?|образ\w*)|образ\w* контейнер\w*)\b"),
    (r"\b(?:support(?:ing|ed)? (?:a |the )?(?:live |production )?(?:product|service)|"
     r"поддержк\w* (?:готового )?(?:продукт\w*|сервис\w*))\b",
     r"\b(?:support\w*|maintain\w*|maintenance|поддерж\w*|сопровожд\w*)\b"),
    (r"\b(?:ai[- ‑](?:инструмент\w*|помощник\w*) (?:в|для) (?:разработк\w*|программировани\w*)|"
     r"ai[- ](?:assisted (?:development|coding)|coding (?:tools?|assistants?)))\b",
     r"\b(?:copilot|cursor|claude code|codex|ai[- ‑](?:coding|assisted|инструмент\w*|помощник\w*)|"
     r"(?:генерац\w*|генерир\w*) код\w*|code generation)\b"),
)
ACTION_ANCHORS = tuple((re.compile(check, re.I), re.compile(source, re.I)) for check, source in _ACTION_PATTERNS)


# In a language requirement, the activity following "for" is the setting, not
# an independent qualification. A code review alone does not establish fluency.
ENGLISH_USE = re.compile(r"\b(?:английск\w*\s+для|english\s+for)\b", re.I)
ENGLISH = re.compile(r"\b(?:английск\w*|english)\b", re.I)


# Splitting "Document X and Y" into atoms can leave Y without its governing
# verb. Only inherit the action for known objects in the same clause.
DOCUMENT = re.compile(r"^(?:document|record|документир\w*|фиксир\w*|записыва\w*)\s+", re.I)
EXPLAIN = re.compile(
    r"^(?:clearly |ясно )?(?:explain|narrate|communicate|объясн\w*|обоснов\w*)\s+", re.I,
)
DOCUMENTED = re.compile(
    r"\b(?:document(?:ed|ing|ation|s)?|record(?:ed|ing|s)?|logged|wrote|written|report(?:s|ed|ing)?|notes?|"
    r"документир\w*|задокументир\w*|фиксир\w*|зафиксир\w*|запис\w*|описал\w*|отч[её]т\w*|заметк\w*)\b", re.I,
)
EXPLAINED = re.compile(
    r"\b(?:explain\w*|narrat\w*|presented|communicat\w*|articulat\w*|justif\w*|"
    r"объясн\w*|обоснов\w*|рассказ\w*|рассказыв\w*|представил\w*|презентов\w*)\b", re.I,
)
OBSERVATIONS = re.compile(r"\b(?:observations?|findings?|наблюдени\w*|вывод\w*)\b", re.I)
REASONING = re.compile(r"\b(?:reasoning|rationale|обосновани\w*|аргументаци\w*|ход мысл\w*)\b", re.I)
CONTEXT_ACTIONS = (
    (DOCUMENT, OBSERVATIONS, DOCUMENTED, re.compile(r"\b(?:результат\w*|results?)\b", re.I)),
    (EXPLAIN, REASONING, EXPLAINED, re.compile(r"\b(?:trade[- ]?offs?|why|почему|выбор\w*|обоснова(?:л\w*|н\w*)|justified)\b", re.I)),
)


def missing_context_action(check, evidence, criterion):
    for verb, subject, action, equivalent in CONTEXT_ACTIONS:
        if not subject.search(check):
            continue
        clause = criterion.strip() or check.strip()
        if not verb.match(clause):
            continue
        governed = re.split(r"[.;!?]|\s+(?:to|для|чтобы)\s+", clause, maxsplit=1, flags=re.I)[0]
        if not subject.search(governed) or ALTERNATIVE.search(governed):
            continue
        # "I integrated a system" cannot establish that the author wrote
        # observations or explained a decision. Never grant a positive here.
        for part in re.split(r"(?<=[.!?;])\s+|\n", evidence):
            act = action.search(part)
            obj = subject.search(part) or equivalent.search(part)
            if act and obj and not NON_AFFIRMATIVE.search(part[:max(act.end(), obj.end())]):
                return False
        return True
    return False


# A named tool is evidence of a skill. A stack inventory cannot establish
# what was delivered with that tool. Preserve lines containing actual work.
STACK_PREFIX = re.compile(
    r"^(?:(?:tech(?:nology)?\s+)?stack|tools|technologies|backend|frontend|стек|инструменты|технологии)\s*:", re.I,
)
DELIVERY = re.compile(
    r"\b(?:build|building|built|develop(?:ed|ing)?|deploy(?:ed|ing)?|implement(?:ed|ing)?|"
    r"integrat(?:e|ed|ing)|creat(?:e|ed|ing)|design(?:ed|ing)|maintain(?:ed|ing)?|"
    r"generat(?:e|ed|ing)|automat(?:e|ed|ing)|deliver(?:ed|ing)?|migrat(?:e|ed|ing)|"
    r"разработ(?:ал[аи]?|ать)|разрабатыва\w*|внедр\w*|реализова\w*|созда\w*|"
    r"проектирова\w*|спроектирова\w*|интегрир\w*|разверну\w*|автоматизир\w*)\b", re.I,
)


def stack_only(evidence):
    body = re.sub(r"^[^\n]+ · [^\n]+ \([^)]+\) — ", "", evidence.strip(), count=1)
    if DELIVERY.search(body):
        return False
    if STACK_PREFIX.match(body):
        # A single imported line may contain several labelled inventories.
        sections = re.split(r"(?<=[.!?])\s+|\n+", body)
        return all(re.match(r"^[^:]{1,40}:", part) and "," in part
                   and all(len(item.split()) <= 5 for item in re.split(r"[,;:]", part))
                   for part in sections)
    # Avoid treating a practice such as "Code review" as a tools inventory.
    return "," in body and bool(technology_list(body))


def claims_delivery(text):
    """Avoid turning an expression of interest into a past accomplishment."""
    for verb in DELIVERY.finditer(text):
        if not re.search(r"(?:would (?:like|love) to|want to|hope to|eager to|готов[аы]?|хочу|хотел[аи]? бы)\s+$",
                         text[:verb.start()], re.I):
            return True
    return False


def missing_action_source(check, evidence, criterion=""):
    if claims_delivery(check) and stack_only(evidence):
        return True
    if missing_context_action(check, evidence, criterion):
        return True
    usage = ENGLISH_USE.search(criterion)
    if usage and check.casefold() in criterion[usage.end():].casefold() and not ENGLISH.search(evidence):
        return True
    return not ALTERNATIVE.search(check) and any(
        action.search(check) and not source.search(evidence) for action, source in ACTION_ANCHORS
    )


class SubCheck(BaseModel):
    check: str = Field(min_length=1, max_length=450)
    status: AtomicStatus
    fact_id: str | None = None
    reason: str = ""


class AtomicMatch(BaseModel):
    index: int
    sub_checks: list[SubCheck]
    explanation: str
    proposal: str = ""
    proposal_fact: str = ""


class AtomicDraft(BaseModel):
    matches: list[AtomicMatch]
    resume: str = Field(min_length=1)
    letter: str = Field(min_length=1)
    letter_fact: str = ""


def split_cloud_stack(quote):
    cloud = CLOUD_STACK_END.search(quote)
    if cloud is None:
        return None
    required = quote[:cloud.start()]
    if ALTERNATIVE.search(required) or CLOUD_PROVIDER.search(required):
        return None
    first, *rest = re.split(r"\s*,\s*|\s+(?:и|and)\s+", required.strip(), flags=re.IGNORECASE)
    skill = STACK_SKILL.search(first)
    if skill is None or skill.end() != len(first):
        return None
    if set(first[:skill.start()].casefold().split()) - STACK_QUALIFIERS:
        return None
    if any(not STACK_SKILL.fullmatch(item) for item in rest):
        return None
    skills = {normalize_requirement(item): item for item in (skill[0], *rest)}
    if len(skills) < 2:
        return None
    return list(skills.values()), cloud["choice"]


def planned_checks(quote, proposals):
    if ALTERNATIVE.search(quote):
        if split := split_cloud_stack(quote):
            skills, cloud = split
            return [*skills, cloud]
        followup = ALTERNATIVE_FOLLOWUP.search(quote)
        if followup:
            return [quote[:followup.start("join")], quote[followup.end():]]
        return [quote]
    parent = normalize_requirement(quote)
    original = f" {parent} "
    checks = {}
    for proposal in proposals:
        key = normalize_requirement(proposal)
        if key and f" {key} " in original:
            mentions = TECHNOLOGY.findall(proposal) if technology_list(proposal) else []
            for part in mentions or [proposal.strip()]:
                checks.setdefault(normalize_requirement(part), part)
    if technology_list(quote):
        for match in TECHNOLOGY.finditer(quote):
            checks.setdefault(normalize_requirement(match[0]), match[0])
    if not checks:
        checks[parent] = quote
    has_separate_checks = any(key != parent for key in checks)
    for pattern in (DURATION, CONTEXT):
        for match in pattern.finditer(quote):
            if not any(
                f" {normalize_requirement(match[0])} " in f" {key} " and key != parent
                for key in checks
            ):
                checks.setdefault(normalize_requirement(match[0]), match[0])

    if DATA_LAYER_DESIGN.search(quote):
        # Keep the action and its purpose alongside individual tools.
        checks.setdefault(parent, quote)
    elif has_separate_checks:
        checks.pop(parent, None)
    return list(checks.values()) or [quote]


def direct_usage_fact(check, facts):
    if not TECHNOLOGY.fullmatch(check):
        return None
    skill = normalize_requirement(check)
    for fact_id, fact in facts.items():
        for sentence in re.split(r"(?<=[.!?;])\s+|\n", fact):
            use = DIRECT_USE.match(sentence)
            if use is None or NON_AFFIRMATIVE.search(sentence) or ALTERNATIVE.search(sentence):
                continue
            mention = TECHNOLOGY.match(sentence, use.end())
            if mention and normalize_requirement(mention[0]) == skill:
                return fact_id
    return None


def normalize_checks(expected, reported, facts, criterion, language):
    by_check = {}
    for item in reported:
        key = normalize_requirement(item.check)
        if key in by_check and by_check[key] != item:
            by_check[key] = None
        else:
            by_check[key] = item
    resolved = []
    corrected = []
    mobile_backend_rejections = []
    for check in expected:
        atom = by_check.get(normalize_requirement(check))
        if atom is None:
            resolved.append(SubCheck(check=check, status="needs_clarification"))
            continue
        if atom.status != "confirmed" and (fact_id := direct_usage_fact(check, facts)):
            reason = (
                "Исходный факт прямо описывает применение технологии."
                if language == "ru" else "The cited fact directly describes use of this technology."
            )
            accepted = SubCheck(check=check, status="confirmed", fact_id=fact_id, reason=reason)
            resolved.append(accepted)
            corrected.append(accepted)
            continue
        if atom.status == "confirmed":
            evidence = facts.get(atom.fact_id)
            if not evidence:
                resolved.append(SubCheck(check=check, status="needs_clarification"))
                continue
            if BACKEND_TERM.search(check) and MOBILE_CONTEXT.search(criterion) and not SERVER_TERM.search(evidence):
                reason = (
                    "В указанном факте не описана серверная часть мобильного приложения."
                    if language == "ru" else "The cited fact does not describe the server side of a mobile app."
                )
                resolved.append(SubCheck(check=check, status="needs_clarification", reason=reason))
                mobile_backend_rejections.append(atom.fact_id)
                continue
            if CLOUD_ALTERNATIVES.fullmatch(check) and not any(
                CLOUD_EVIDENCE[provider.casefold()].search(evidence)
                for provider in CLOUD_PROVIDER.findall(check)
            ):
                reason = (
                    "В указанном факте нет ни одного из перечисленных облаков."
                    if language == "ru" else "The cited fact does not mention any of the listed clouds."
                )
                resolved.append(SubCheck(check=check, status="needs_clarification", reason=reason))
                continue
            if technology_list(check) - named_technologies(evidence):
                reason = (
                    "В указанном факте нет этой технологии."
                    if language == "ru" else "The cited fact does not mention this technology."
                )
                resolved.append(SubCheck(check=check, status="needs_clarification", reason=reason))
                continue
            if DATA_LAYER_DESIGN.search(check) and not DATA_LAYER_DESIGN.search(evidence):
                reason = (
                    "В указанном факте не описано проектирование слоя данных."
                    if language == "ru" else "The cited fact does not describe data layer design."
                )
                resolved.append(SubCheck(check=check, status="needs_clarification", reason=reason))
                continue
            design = API_DESIGN.search(check) or (
                API_DESIGN.search(criterion) and re.search(r"проектирован|design", check, re.IGNORECASE)
            )
            if design and not (API_DESIGN.search(evidence) or API_DESIGN_ACTION.search(evidence)):
                reason = (
                    "Проектирование API отдельно не подтверждено."
                    if language == "ru" else "API design is not explicitly documented."
                )
                resolved.append(SubCheck(check=check, status="needs_clarification", reason=reason))
                continue
        resolved.append(atom.model_copy(update={
            "check": check,
            "fact_id": atom.fact_id if atom.status == "confirmed" else None,
        }))
    return resolved, corrected, mobile_backend_rejections
