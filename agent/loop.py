"""LLM practice loop (RPG-style): write skill -> run randomized trials -> feed failures back.

    .venv/bin/python agent/loop.py --task cup_on_scale --model claude-sonnet-5-5 --trials 20 --target 0.9 --max-iters 8

Outputs: agent/generated/<timestamp>_<task>/iter_<k>/{prompt.md, response.md, skill.py, results.json}
and summary.json (+ best_skill.py).  The API key is read from the environment (ANTHROPIC_API_KEY /
GOOGLE_API_KEY), falling back to a `.env` file at the repo root.  It is never logged.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from agent.runner import run_trials, save_results  # noqa: E402
from agent.skills_api import api_docs  # noqa: E402
from sim.sim_robot import SimRobot  # noqa: E402
from tasks import make_task  # noqa: E402

PROMPT_DIR = os.path.join(_HERE, "prompts")
GENERATED_DIR = os.path.join(_HERE, "generated")
DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
N_EXAMPLES = 3


# --------------------------------------------------------------------------------------
# Secrets / providers
# --------------------------------------------------------------------------------------
def load_dotenv(path: str = os.path.join(REPO_ROOT, ".env")) -> None:
    """Export KEY=value lines from .env into os.environ (without overriding, without logging)."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def provider_for(model: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith("gemini"):
        return "google"
    raise ValueError(f"cannot infer provider from model {model!r}; pass --provider")


class LLM:
    """Minimal text-in / text-out wrapper over the official SDKs."""

    def __init__(self, provider: str, model: str) -> None:
        self.provider, self.model = provider, model
        if provider == "anthropic":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY not set (env or .env)")
            import anthropic
            self._client = anthropic.Anthropic()
        elif provider == "google":
            if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
                raise RuntimeError("GOOGLE_API_KEY not set (env or .env)")
            from google import genai
            self._client = genai.Client()
        else:
            raise ValueError(f"unknown provider {provider!r}")

    def complete(self, system: str, user: str) -> Dict[str, Any]:
        """Returns {'text': str, 'usage': {...}}."""
        if self.provider == "anthropic":
            resp = self._client.messages.create(
                model=self.model, max_tokens=MAX_TOKENS, system=system,
                messages=[{"role": "user", "content": user}],
            )
            if resp.stop_reason == "refusal":
                raise RuntimeError(f"model refused: {getattr(resp, 'stop_details', None)}")
            text = "".join(b.text for b in resp.content if b.type == "text")
            usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens,
                     "stop_reason": resp.stop_reason}
            return {"text": text, "usage": usage}
        from google.genai import types
        resp = self._client.models.generate_content(
            model=self.model, contents=user,
            config=types.GenerateContentConfig(system_instruction=system),
        )
        um = getattr(resp, "usage_metadata", None)
        usage = {"input_tokens": getattr(um, "prompt_token_count", None),
                 "output_tokens": getattr(um, "candidates_token_count", None)}
        return {"text": resp.text or "", "usage": usage}


# --------------------------------------------------------------------------------------
# Prompt building
# --------------------------------------------------------------------------------------
def read_prompt(name: str) -> str:
    with open(os.path.join(PROMPT_DIR, name)) as f:
        return f.read()


def fill(template: str, **kw: Any) -> str:
    for k, v in kw.items():
        template = template.replace("{" + k + "}", str(v))
    return template


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if not blocks:
        raise ValueError("no fenced code block in the model response")
    return max(blocks, key=len).strip() + "\n"


def format_examples(results: Dict[str, Any], n: int = N_EXAMPLES) -> str:
    failed = [t for t in results["trials"] if not t["success"]]
    # one example per failure mode first, then fill up
    seen, picked = set(), []
    for t in failed:
        mode = t["reason"].split("_")[0] if t["reason"] else ""
        if mode not in seen:
            seen.add(mode)
            picked.append(t)
    for t in failed:
        if len(picked) >= n:
            break
        if t not in picked:
            picked.append(t)
    out = []
    for t in picked[:n]:
        calls = "\n".join(f"    t={c['t']:5.1f}s {c['call']}({_fmt_args(c['args'])}) -> {c['result']}" for c in t["trace"])
        if t["n_calls"] > len(t["trace"]):
            calls = f"    ... ({t['n_calls'] - len(t['trace'])} earlier calls omitted)\n" + calls
        fin = t["final"]
        objs = "; ".join(f"{k}: pos={v['pos']}" for k, v in fin.items() if isinstance(v, dict))
        out.append(f"- seed {t['seed']}: **{t['reason']}** after {t['sim_time']} s\n{calls}\n"
                   f"    final: ee_pos={fin['ee_pos']} gripper_width={fin['gripper_width']}; {objs}")
    return "\n".join(out) if out else "(none)"


def _fmt_args(args: Dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in args.items())


def build_prompt(task, iteration: int, max_iters: int, trials: int, target: float,
                 prev_skill: Optional[str], prev_results: Optional[Dict[str, Any]], honest_grasp: bool = False) -> str:
    prev_section = fail_section = ""
    if prev_skill is not None and prev_results is not None:
        prev_section = fill(read_prompt("previous_skill.md"), prev_iteration=iteration - 1,
                            prev_successes=prev_results["successes"], prev_trials=prev_results["n"],
                            previous_skill=prev_skill.rstrip())
        counts = ", ".join(f"{k}: {v}" for k, v in prev_results["failure_modes"].items()) or "none"
        fail_section = fill(read_prompt("failures.md"), prev_successes=prev_results["successes"],
                            prev_trials=prev_results["n"], failure_counts=counts,
                            examples=format_examples(prev_results))
    grasp_note = read_prompt("honest_grasp.md") if honest_grasp else ""
    return fill(read_prompt("iteration.md"), task_name=task.name, description=task.description,
                scene_facts=task.scene_facts(), api_docs=api_docs(), grasp_note=grasp_note,
                previous_skill_section=prev_section,
                failure_section=fail_section, iteration=iteration, max_iters=max_iters,
                target_pct=int(round(target * 100)), trials=trials)


# --------------------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="cup_on_scale")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--provider", choices=["anthropic", "google"], default=None, help="inferred from --model")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--max-iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="first reset seed (the same seeds are used every iteration)")
    ap.add_argument("--out", default=None, help="run directory (default agent/generated/<timestamp>_<task>)")
    ap.add_argument("--init-skill", default=None, help="start from this skill file instead of a blank prompt")
    ap.add_argument("--honest-grasp", action="store_true",
                    help="object poses freeze between grasp() and release() (no privileged in-hand tracking)")
    args = ap.parse_args(argv)

    load_dotenv()
    provider = provider_for(args.model, args.provider)
    llm = LLM(provider, args.model)
    system = read_prompt("system.md")

    robot = SimRobot(verbose=False).connect(relative_dynamics_factor=1.0)   # dyn in the API is the full factor
    task = make_task(args.task, robot)
    run_dir = args.out or os.path.join(GENERATED_DIR, f"{dt.datetime.now():%Y%m%d_%H%M%S}_{args.task}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"[loop] task={args.task} model={args.model} trials={args.trials} target={args.target} "
          f"honest_grasp={args.honest_grasp} -> {run_dir}")

    prev_skill = open(args.init_skill).read() if args.init_skill else None
    prev_results = None
    if prev_skill is not None:
        print("[loop] scoring --init-skill first")
        prev_results = run_trials(task, prev_skill, args.trials, args.seed, verbose=False, honest_grasp=args.honest_grasp)
        print(f"[loop] init skill: {prev_results['successes']}/{args.trials}")
    history: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None
    for k in range(1, args.max_iters + 1):
        it_dir = os.path.join(run_dir, f"iter_{k}")
        os.makedirs(it_dir, exist_ok=True)
        prompt = build_prompt(task, k, args.max_iters, args.trials, args.target, prev_skill, prev_results,
                              honest_grasp=args.honest_grasp)
        with open(os.path.join(it_dir, "prompt.md"), "w") as f:
            f.write(prompt)
        reply = llm.complete(system, prompt)
        with open(os.path.join(it_dir, "response.md"), "w") as f:
            f.write(reply["text"])
        try:
            skill = extract_code(reply["text"])
        except ValueError as exc:
            skill = f"# {exc}\ndef run():\n    raise RuntimeError({str(exc)!r})\n"
        with open(os.path.join(it_dir, "skill.py"), "w") as f:
            f.write(skill)
        results = run_trials(task, skill, args.trials, args.seed, verbose=False, honest_grasp=args.honest_grasp)
        results["iteration"], results["model"], results["usage"] = k, args.model, reply["usage"]
        save_results(os.path.join(it_dir, "results.json"), results)
        modes = ", ".join(f"{m}={c}" for m, c in results["failure_modes"].items()) or "-"
        print(f"[iter {k}/{args.max_iters}] {results['successes']}/{args.trials} "
              f"({100 * results['success_rate']:.0f}%)  failures: {modes}  "
              f"tokens in/out: {reply['usage'].get('input_tokens')}/{reply['usage'].get('output_tokens')}")
        history.append({"iteration": k, "successes": results["successes"], "n": args.trials,
                        "success_rate": results["success_rate"], "failure_modes": results["failure_modes"],
                        "skill": os.path.relpath(os.path.join(it_dir, "skill.py"), REPO_ROOT)})
        if best is None or results["success_rate"] > best["success_rate"]:
            best = dict(history[-1])
            with open(os.path.join(run_dir, "best_skill.py"), "w") as f:
                f.write(skill)
        prev_skill, prev_results = skill, results
        if results["success_rate"] >= args.target:
            print(f"[loop] target reached at iteration {k}")
            break
    summary = {"task": args.task, "model": args.model, "trials": args.trials, "target": args.target,
               "seed": args.seed, "honest_grasp": args.honest_grasp, "iterations": history, "best": best,
               "reached_target": bool(best and best["success_rate"] >= args.target)}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[loop] best: {best['successes']}/{args.trials} at iteration {best['iteration']}; summary -> "
          f"{os.path.join(run_dir, 'summary.json')}")
    robot.close()
    return 0 if summary["reached_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
