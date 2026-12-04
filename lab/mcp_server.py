import json

from mcp.server.fastmcp import FastMCP

from .domain import Budget
from .knowledge import search

server = FastMCP("estimate-tools")


@server.tool()
def search_similar_work(query: str) -> str:
    """Find up to three synthetic work examples by Russian task description."""
    return json.dumps(search(query), ensure_ascii=False)


@server.tool()
def get_rate_card() -> str:
    """Return the versioned teaching rate in RUB per human hour."""
    return json.dumps({"currency": "RUB", "hourly_rate": 1500, "version": "edu-v1"})


@server.tool()
def calculate_estimate(budget: Budget) -> str:
    """Calculate exact totals for manual and assisted effort."""
    rate = json.loads(get_rate_card())["hourly_rate"]
    rows = [
        dict(w.model_dump(), manual_rub=w.manual * rate, assisted_rub=w.assisted * rate)
        for w in budget.rows
    ]
    return json.dumps(
        {
            "rows": rows,
            "rate": rate,
            "manual_rub": sum(r["manual_rub"] for r in rows),
            "assisted_rub": sum(r["assisted_rub"] for r in rows),
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    server.run(transport="stdio")
