# franka-stack notes for Claude Code

- The Anthropic API key lives in `.env` at the repo root (gitignored, never commit or print it).
  Load it from there instead of asking for it; the file is `ANTHROPIC_API_KEY=<key>` (dotenv format).
- Mac dev box: no FR3, no franky (Linux-only). `.venv` is Homebrew Python 3.10; sim backend in `sim/`.
- Tests: `.venv/bin/python -m pytest -q tests`. Viewer demo: `.venv/bin/mjpython examples/sim_demo.py`.
- Remote-session guard: `FrankaArm.connect()` refuses (RemoteSessionError, no network call) when `SSH_CONNECTION`'s
  source is in the remote-access network (`FRANKA_REMOTE_NET`, default 10.168.0.0/16) unless `FRANKA_AT_STATION=1`
  is set. Only the person physically at the E-stop sets that variable; never set it on their behalf, and never
  work around the guard.
