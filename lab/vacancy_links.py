"""Resolve a single public vacancy link into the input of the vacancy workflow."""

import asyncio
import ipaddress
import json
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx


class PostingHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.schemas = []
        self.parts = []
        self.in_schema = False
        self.message_depth = 0
        self.telegram = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and attrs.get("type", "").lower() == "application/ld+json":
            self.in_schema = True
            self.schemas.append("")
        if tag == "div" and (
            self.message_depth
            or "tgme_widget_message_text" in (attrs.get("class") or "").split()
        ):
            self.message_depth += 1
        if tag in ("p", "div", "br", "li", "h2", "h3"):
            self.parts.append("\n")
            if self.message_depth:
                self.telegram.append("\n")

    def handle_endtag(self, tag):
        if tag == "div" and self.message_depth:
            self.message_depth -= 1
        if tag == "script":
            self.in_schema = False
        if tag in ("p", "div", "li"):
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_schema:
            self.schemas[-1] += data
        else:
            self.parts.append(data)
            if self.message_depth:
                self.telegram.append(data)


def plain(parts):
    return "\n".join(
        line.strip() for line in "".join(parts).splitlines() if line.strip()
    )


def strip_html(value):
    html = PostingHTML()
    html.feed(value)
    html.close()
    return plain(html.parts)


def parse_posting(body):
    html = PostingHTML()
    html.feed(body)
    html.close()
    jobs = []
    for raw in html.schemas:
        try:
            node = json.loads(raw)
        except ValueError:
            continue
        pending = [node]
        while pending:
            node = pending.pop()
            if isinstance(node, list):
                pending.extend(node)
            if isinstance(node, dict):
                types = node.get("@type", [])
                if isinstance(types, str):
                    types = [types]
                if isinstance(types, list) and "JobPosting" in types:
                    jobs.append(node)
                pending.extend(v for v in node.values() if isinstance(v, (list, dict)))
    if len(jobs) != 1:
        raise ValueError(
            "Ожидается страница одной вакансии с опубликованным описанием. Можно указать прямую ссылку работодателя."
        )
    job = jobs[0]
    return job.get("title") or "", strip_html(job.get("description") or "")


async def public_page(client, raw):
    # Connect to the exact public address checked here, including after redirects.
    for _ in range(5):
        url = httpx.URL(raw)
        if (
            url.scheme != "https"
            or not url.host
            or url.port not in (None, 443)
            or url.userinfo
        ):
            raise ValueError("Укажите публичную HTTPS-ссылку на вакансию.")
        host = url.raw_host.decode("ascii")
        addresses = await asyncio.get_running_loop().getaddrinfo(
            host, 443, type=socket.SOCK_STREAM
        )
        ips = [ipaddress.ip_address(a[4][0]) for a in addresses]
        if not ips or any(
            not ip.is_global or ip.is_multicast or ip.is_reserved for ip in ips
        ):
            raise ValueError("Поддерживаются только публичные адреса вакансий.")
        ip = next((ip for ip in ips if ip.version == 4), ips[0])
        async with client.stream(
            "GET",
            url.copy_with(host=str(ip)),
            headers={"Host": host, "Accept-Encoding": "identity"},
            extensions={"sni_hostname": host},
        ) as res:
            if res.is_redirect and res.headers.get("location"):
                raw = urljoin(str(url), res.headers["location"])
                continue
            if res.status_code != 200:
                raise ValueError(
                    f"Источник вернул HTTP {res.status_code}. Проверьте, открыта ли карточка для публичного просмотра."
                )
            chunks = bytearray()
            async for chunk in res.aiter_bytes(chunk_size=65536):
                chunks.extend(chunk)
                if len(chunks) > 4_000_000:
                    raise ValueError("Страница вакансии слишком велика.")
            return bytes(chunks).decode(
                res.charset_encoding or "utf-8", errors="replace"
            )
    raise ValueError("У ссылки слишком много перенаправлений.")


async def read_vacancy_link(raw):
    try:
        url = urlsplit(raw)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.port not in (None, 443)
        ):
            raise ValueError("Укажите публичную HTTPS-ссылку на конкретную вакансию.")
        host = url.hostname
        kind = "web"
        target = raw
        if host in ("t.me", "telegram.me"):
            match = re.fullmatch(
                r"/(?:s/)?([A-Za-z][A-Za-z0-9_]{2,})/(\d+)/?", url.path
            )
            if not match:
                raise ValueError(
                    "Нужна ссылка на конкретное сообщение публичного канала Telegram."
                )
            kind = "telegram"
            target = f"https://t.me/{match[1]}/{match[2]}?embed=1"
        elif host == "hh.ru" or host.endswith(".hh.ru"):
            match = re.fullmatch(r"/vacancy/(\d+)/?", url.path)
            if not match:
                raise ValueError("Нужна ссылка на карточку вакансии hh.ru.")
            kind = "hh"
            target = f"https://api.hh.ru/vacancies/{match[1]}"
        async with (
            asyncio.timeout(25),
            httpx.AsyncClient(
                trust_env=False,
                timeout=12,
                headers={
                    "User-Agent": "AgentEvalsLab/1.0 (+https://github.com/ponsikk/agent-evals-lab)"
                },
            ) as client,
        ):
            body = await public_page(client, target)
        if kind == "telegram":
            page = PostingHTML()
            page.feed(body)
            text = plain(page.telegram)
            title = text.split("\n", 1)[0][:150]
        elif kind == "hh":
            card = json.loads(body)
            title, text = (
                card.get("name", ""),
                strip_html(card.get("description") or ""),
            )
        else:
            title, text = parse_posting(body)
        if not text.strip():
            raise ValueError("Источник не вернул публичное описание вакансии.")
        if len(text) > 35000:
            raise ValueError(
                "Описание превышает поддерживаемый размер 35 000 символов."
            )
        return title[:200], text
    except (
        OSError,
        TimeoutError,
        httpx.HTTPError,
        httpx.InvalidURL,
        LookupError,
    ) as exc:
        raise ValueError(
            "Не удалось открыть ссылку. Проверьте адрес или повторите позже."
        ) from exc
