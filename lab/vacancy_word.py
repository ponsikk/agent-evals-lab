"""Apply reviewed, unambiguous single-source edits to an uploaded Word template."""

from io import BytesIO
from xml.dom import minidom
from xml.parsers.expat import ExpatError
from zipfile import BadZipFile, ZipFile

from .vacancy_facts import EXPERIENCE_TAG

DOCUMENT = "word/document.xml"
WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
LIMIT = 3_000_000


def open_document(template):
    try:
        with ZipFile(BytesIO(template)) as archive:
            if "[Content_Types].xml" not in archive.namelist():
                raise ValueError("Нужен шаблон в формате DOCX.")
            if sum(item.file_size for item in archive.infolist()) > 20_000_000:
                raise ValueError("Файл Word слишком велик.")
            source = archive.read(DOCUMENT)
        if b"<!DOCTYPE" in source.upper():
            raise ValueError("Недопустимая декларация XML в шаблоне.")
        return minidom.parseString(source)
    except (BadZipFile, KeyError, ExpatError, RuntimeError) as exc:
        raise ValueError("Не удалось прочитать шаблон DOCX.") from exc


def normalized(text):
    return " ".join(text.split()).lstrip("-–—• ")


def index_line(lines, nodes):
    key = normalized("".join(node.firstChild.data for node in nodes if node.firstChild))
    if key:
        lines.setdefault(key, []).append(nodes)


def proposal_source(match):
    facts = match["facts"]
    key = match.get("proposal_fact")
    if key:
        return key if key in facts else None
    return facts[0] if len(facts) == 1 else None


def apply_edits(template, report):
    document = open_document(template)
    paragraphs = {}
    for paragraph in document.getElementsByTagNameNS(WORD, "p"):
        line = []
        for child in paragraph.getElementsByTagNameNS(WORD, "*"):
            if child.localName in ("br", "cr"):
                index_line(paragraphs, line)
                line = []
            elif child.localName == "t":
                line.append(child)
        index_line(paragraphs, line)

    edits = {}
    for match in report["draft"]["matches"]:
        fact = proposal_source(match)
        proposal = match.get("proposal", "").strip()
        if not fact or not proposal or "\n" in proposal:
            continue
        source = EXPERIENCE_TAG.sub("", report["facts"].get(fact, ""), count=1)
        variants = {normalized(source)}
        separator = ") — "
        if separator in source:
            variants.add(normalized(source.split(separator, 1)[1]))
        candidates = [nodes for key in variants for nodes in paragraphs.get(key, [])]
        if len(candidates) == 1:
            nodes = candidates[0]
            edit = edits.setdefault(id(nodes[0]), (nodes, set()))
            edit[1].add(proposal)

    count = 0
    for nodes, proposals in edits.values():
        if len(proposals) != 1:
            continue
        formats = set()
        for node in nodes:
            run = node.parentNode
            formats.add(
                tuple(
                    child.toxml()
                    for child in run.childNodes
                    if child.namespaceURI == WORD and child.localName == "rPr"
                )
            )
        if len(formats) != 1:
            continue
        first = nodes[0]
        initial = first.firstChild.data if first.firstChild else ""
        prefix = initial[: len(initial) - len(initial.lstrip())]
        trimmed = initial.lstrip()
        if trimmed.startswith(("- ", "– ", "— ", "• ")):
            prefix += trimmed[:2]
        for node in nodes:
            while node.firstChild:
                node.removeChild(node.firstChild)
        first.appendChild(document.createTextNode(prefix + proposals.pop()))
        first.setAttribute("xml:space", "preserve")
        count += 1

    if not count:
        raise ValueError(
            "Ни одну правку не удалось однозначно привязать к абзацу шаблона."
        )
    result = BytesIO()
    with ZipFile(BytesIO(template)) as source, ZipFile(result, "w") as output:
        for entry in source.infolist():
            output.writestr(
                entry,
                document.toxml(encoding="utf-8")
                if entry.filename == DOCUMENT
                else source.read(entry),
            )
    return result.getvalue(), count
