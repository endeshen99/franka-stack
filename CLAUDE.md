# franka-stack notes for Claude Code

- The Anthropic API key lives in `.env` at the repo root (gitignored, never commit or print it).
  Load it from there instead of asking for it; the file is `ANTHROPIC_API_KEY=<key>` (dotenv format).
- Mac dev box: no FR3, no franky (Linux-only). `.venv` is Homebrew Python 3.10; sim backend in `sim/`.
- Tests: `.venv/bin/python -m pytest -q tests`. Viewer demo: `.venv/bin/mjpython examples/sim_demo.py`.
