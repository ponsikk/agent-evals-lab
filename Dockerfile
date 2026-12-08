FROM ghcr.io/astral-sh/uv:0.11.0 AS uv
FROM python:3.12-slim AS dependencies
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENV PATH="/app/.venv/bin:$PATH" UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project && useradd --create-home lab && mkdir /data /activity /model-cache && chown lab:lab /data /activity /model-cache

FROM dependencies AS vacancy-evals
RUN uv sync --locked --no-default-groups --group evals --no-install-project
COPY lab ./lab
USER lab
CMD ["python", "-m", "lab.vacancy_deepeval"]

FROM dependencies AS runtime
COPY lab ./lab
COPY tests ./tests
USER lab
CMD ["uvicorn", "lab.web:app", "--host", "0.0.0.0", "--port", "8000"]
