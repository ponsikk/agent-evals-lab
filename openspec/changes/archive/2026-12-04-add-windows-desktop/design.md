## Context
The existing FastAPI application serves reports and calls the estimator over A2A. Windows desktop users need the same data and experiments.

## Decisions
Use Python and pywebview (Edge WebView2). Launch Compose from the checkout, wait for health, discover the published loopback port. The GUI persists no credentials. Start from source with uv.lock or build an executable with PyInstaller. Docker volumes persist history. The desktop process leaves shared services available when closed.

## Risks
First launch downloads runtimes and images. Surface startup diagnostics in the window. Live model service may have account or geographic restrictions.
