## Decisions
Use a shared SQLite event journal on a dedicated Compose volume; store only stage and tool summaries. Submit the desktop form as a background run, then observe durable events via SSE with sequence IDs. Keep the synchronous JSON API and legacy form submission. On web restart explicitly resolve interrupted jobs. Respect reduced-motion settings.
