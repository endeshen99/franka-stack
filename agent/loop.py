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

import base64  # noqa: E402

import numpy as np  # noqa: E402

from agent.audit import write_run_artifacts  # noqa: E402
from agent.runner import add_safety_args, parse_jitter, run_trials, safety_from_args, save_results  # noqa: E402
from agent.skills_api import api_docs  # noqa: E402
from sim.sim_robot import SimRobot, write_png  # noqa: E402
from tasks import make_task, task_assets  # noqa: E402

PROMPT_DIR = os.path.join(_HERE, "prompts")
GENERATED_DIR = os.path.join(_HERE, "generated")
DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
N_EXAMPLES = 3
REFERENCE_SKILL = os.path.join(_HERE, "skills", "cup_on_scale_sonnet_v2_honest.py")   # implementor reference
MAX_IMAGES_TO_MODEL = 2
COST_CAP_PER_ITER_USD = 2.0
# USD per million tokens (input, output); used for the per-iteration cost cap and the summary
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}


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

    def complete(self, system: str, user: str, images: Optional[List[bytes]] = None) -> Dict[str, Any]:
        """Returns {'text': str, 'usage': {...}}. ``images`` are PNG bytes appended after the text."""
        images = images or []
        if self.provider == "anthropic":
            content: List[Dict[str, Any]] = [{"type": "text", "text": user}]
            for png in images:
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                            "data": base64.standard_b64encode(png).decode("ascii")}})
            resp = self._client.messages.create(
                model=self.model, max_tokens=MAX_TOKENS, system=system,
                messages=[{"role": "user", "content": content}],
            )
            if resp.stop_reason == "refusal":
                raise RuntimeError(f"model refused: {getattr(resp, 'stop_details', None)}")
            text = "".join(b.text for b in resp.content if b.type == "text")
            usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens,
                     "stop_reason": resp.stop_reason}
            return {"text": text, "usage": usage}
        from google.genai import types
        parts: List[Any] = [user] + [types.Part.from_bytes(data=png, mime_type="image/png") for png in images]
        resp = self._client.models.generate_content(
            model=self.model, contents=parts,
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


def usage_cost_usd(model: str, usage: Dict[str, Any]) -> Optional[float]:
    price = PRICES.get(model)
    if not price or usage.get("input_tokens") is None or usage.get("output_tokens") is None:
        return None
    return usage["input_tokens"] * price[0] / 1e6 + usage["output_tokens"] * price[1] / 1e6


def depth_to_png_array(depth: np.ndarray, max_m: float) -> np.ndarray:
    """Grey = depth (0 .. max_m), black = NaN."""
    d = np.nan_to_num(depth, nan=0.0)
    g = (255 * np.clip(d / max_m, 0, 1)).astype(np.uint8)
    g[~np.isfinite(depth)] = 0
    return np.stack([g, g, g], axis=-1)


def describe_frame(frame: Dict[str, Any]) -> str:
    d, rgb = frame["depth"], frame["rgb"].astype(int)
    valid = np.isfinite(d)
    red = (rgb[..., 0] > 150) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90)
    dark = (rgb.max(-1) < 60)
    parts = [f"valid depth {100 * valid.mean():.0f} %"]
    if valid.any():
        parts.append(f"depth 5/50/95 % = {np.nanpercentile(d, 5):.2f}/{np.nanpercentile(d, 50):.2f}/"
                     f"{np.nanpercentile(d, 95):.2f} m")
    n_red = int(red.sum())
    if n_red:
        vs, us = np.nonzero(red)
        dr = d[vs, us]
        parts.append(f"red pixels: {n_red} px, centroid (u={us.mean():.0f}, v={vs.mean():.0f}), bbox u {us.min()}-{us.max()} "
                     f"v {vs.min()}-{vs.max()}, median depth there {np.nanmedian(dr) if np.isfinite(dr).any() else float('nan'):.3f} m")
    else:
        parts.append("no red pixels (cup not visible)")
    n_dark = int(dark.sum())
    if n_dark > 50:
        vs, us = np.nonzero(dark)
        parts.append(f"dark pixels (scale/robot joints): {n_dark} px, centroid (u={us.mean():.0f}, v={vs.mean():.0f})")
    return "; ".join(parts)


def save_failure_images(results: Dict[str, Any], it_dir: str, max_trials: int = 2) -> tuple:
    """Write PNGs for failed trials' captures; return (text description, [png bytes to attach])."""
    img_dir = os.path.join(it_dir, "images")
    lines: List[str] = []
    attach: List[bytes] = []
    n_trials = 0
    for t in results["trials"]:
        caps = t.get("captures")
        if t["success"] or not caps:
            continue
        n_trials += 1
        if n_trials > max_trials:
            break
        os.makedirs(img_dir, exist_ok=True)
        lines.append(f"- seed {t['seed']} ({t['reason']}):")
        for c in caps:
            for cam, frame in c["frames"].items():
                if "rgb" not in frame:
                    lines.append(f"    {c['moment']} {cam}: capture failed ({frame.get('error')})")
                    continue
                stem = f"seed{t['seed']}_{c['moment']}_{cam}"
                write_png(os.path.join(img_dir, stem + "_rgb.png"), frame["rgb"])
                write_png(os.path.join(img_dir, stem + "_depth.png"),
                          depth_to_png_array(frame["depth"], 0.6 if cam == "wrist" else 2.0))
                lines.append(f"    {c['moment']} (t={c['t']} s, ee_pos={c['ee_pos']}, gripper={c['gripper_width']}) "
                             f"{cam} [{stem}_rgb.png / _depth.png]: {describe_frame(frame)}")
                if len(attach) < MAX_IMAGES_TO_MODEL and c["moment"] == "grasp":
                    with open(os.path.join(img_dir, stem + "_rgb.png"), "rb") as f:
                        attach.append(f.read())
        if not attach:   # no grasp happened: attach the first-move frames instead
            for c in caps:
                for cam, frame in c["frames"].items():
                    if "rgb" in frame and len(attach) < MAX_IMAGES_TO_MODEL:
                        with open(os.path.join(img_dir, f"seed{t['seed']}_{c['moment']}_{cam}_rgb.png"), "rb") as f:
                            attach.append(f.read())
    return "\n".join(lines), attach


def render_facts(facts: Dict[str, Any], indent: str = "") -> str:
    out = []
    for k, v in facts.items():
        if isinstance(v, dict):
            out.append(f"{indent}- {k}:")
            out.append(render_facts(v, indent + "    "))
        else:
            out.append(f"{indent}- {k}: {v}")
    return "\n".join(out)


def build_prompt(task, iteration: int, max_iters: int, trials: int, target: float,
                 prev_skill: Optional[str], prev_results: Optional[Dict[str, Any]], honest_grasp: bool = False,
                 mode: str = "privileged", image_text: str = "", n_attached: int = 0) -> str:
    prev_section = fail_section = ""
    if prev_skill is not None and prev_results is not None:
        prev_section = fill(read_prompt("previous_skill.md"), prev_iteration=iteration - 1,
                            prev_successes=prev_results["successes"], prev_trials=prev_results["n"],
                            previous_skill=prev_skill.rstrip())
        counts = ", ".join(f"{k}: {v}" for k, v in prev_results["failure_modes"].items()) or "none"
        fail_section = fill(read_prompt("failures.md"), prev_successes=prev_results["successes"],
                            prev_trials=prev_results["n"], failure_counts=counts,
                            failure_reasons=getattr(task, "failure_reasons", "") or "see the examples below",
                            examples=format_examples(prev_results))
        if mode == "implementor" and image_text:
            note = (f"The first {n_attached} of these RGB frames are attached to this message as images."
                    if n_attached else "")
            fail_section += "\n\n" + fill(read_prompt("failure_images.md"), image_descriptions=image_text,
                                            attached_note=note)
    grasp_note = read_prompt("honest_grasp.md") if honest_grasp else ""
    if mode == "implementor":
        ref_path = getattr(task, "reference_skill", "") or REFERENCE_SKILL
        if not os.path.exists(ref_path):
            raise FileNotFoundError(f"implementor mode needs the task's privileged reference skill at {ref_path}; "
                                    "practise the privileged (honest-grasp) skill first and commit it there")
        with open(ref_path) as f:
            reference = "\n".join(l for l in f.read().splitlines() if not l.startswith("#")).strip()
        return fill(read_prompt("implementor.md"), task_name=task.name, description=task.description,
                    reference_skill=reference, scene_facts=render_facts(task.implementor_facts()),
                    api_docs=api_docs("implementor"), grasp_note=grasp_note, previous_skill_section=prev_section,
                    failure_section=fail_section, iteration=iteration, max_iters=max_iters,
                    target_pct=int(round(target * 100)), trials=trials)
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
    ap.add_argument("--trials", type=int, default=20, help="sim trials per iteration; 0 = zero-shot (write the skill, run nothing)")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--max-iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="first reset seed (the same seeds are used every iteration)")
    ap.add_argument("--out", default=None, help="run directory (default agent/generated/<timestamp>_<task>)")
    ap.add_argument("--init-skill", default=None, help="start from this skill file instead of a blank prompt")
    ap.add_argument("--honest-grasp", action="store_true",
                    help="object poses freeze between grasp() and release() (no privileged in-hand tracking)")
    ap.add_argument("--mode", choices=["privileged", "implementor"], default="privileged",
                    help="implementor: no get_object_pose; perceive with get_rgbd/pixel_to_base (+cv2)")
    ap.add_argument("--depth-noise", action="store_true", help="apply the depth sensor noise model in the sim")
    ap.add_argument("--camera-jitter", type=parse_jitter, default=None, metavar="DPOS_M,DDEG",
                    help="perturb the true camera poses per trial; reported calibration stays nominal")
    ap.add_argument("--trace-api", action="store_true", help="write every API call per trial + audit.md per iteration")
    add_safety_args(ap)
    ap.add_argument("--cost-cap", type=float, default=COST_CAP_PER_ITER_USD,
                    help="stop the loop if one iteration's model call costs more than this (USD)")
    args = ap.parse_args(argv)

    load_dotenv()
    provider = provider_for(args.model, args.provider)
    llm = LLM(provider, args.model)
    system = read_prompt("system.md")

    robot = SimRobot(verbose=False, extra_assets=task_assets(args.task)).connect(relative_dynamics_factor=1.0)   # dyn in the API is the full factor
    task = make_task(args.task, robot)
    zero_shot = args.trials <= 0          # write the skill from the prompt alone: no sim trials, no feedback
    run_dir = args.out or os.path.join(GENERATED_DIR, f"{dt.datetime.now():%Y%m%d_%H%M%S}_{args.task}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"[loop] task={args.task} model={args.model} trials={args.trials} target={args.target} "
          f"honest_grasp={args.honest_grasp} mode={args.mode} depth_noise={args.depth_noise} -> {run_dir}")
    run_kw = dict(honest_grasp=args.honest_grasp, mode=args.mode, depth_noise=args.depth_noise,
                  camera_jitter=args.camera_jitter, full_trace=args.trace_api, safety=safety_from_args(args))
    total_cost = 0.0
    image_text, attach = "", []

    prev_skill = open(args.init_skill).read() if args.init_skill else None
    prev_results = None
    if prev_skill is not None and not zero_shot:
        print("[loop] scoring --init-skill first")
        prev_results = run_trials(task, prev_skill, args.trials, args.seed, verbose=False, **run_kw)
        print(f"[loop] init skill: {prev_results['successes']}/{args.trials}")
    history: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None
    for k in range(1, args.max_iters + 1):
        it_dir = os.path.join(run_dir, f"iter_{k}")
        os.makedirs(it_dir, exist_ok=True)
        prompt = build_prompt(task, k, args.max_iters, args.trials, args.target, prev_skill, prev_results,
                              honest_grasp=args.honest_grasp, mode=args.mode, image_text=image_text,
                              n_attached=len(attach))
        with open(os.path.join(it_dir, "prompt.md"), "w") as f:
            f.write(prompt)
        reply = llm.complete(system, prompt, images=attach)
        cost = usage_cost_usd(args.model, reply["usage"])
        if cost is not None:
            total_cost += cost
            reply["usage"]["cost_usd"] = round(cost, 4)
        with open(os.path.join(it_dir, "response.md"), "w") as f:
            f.write(reply["text"])
        try:
            skill = extract_code(reply["text"])
        except ValueError as exc:
            skill = f"# {exc}\ndef run():\n    raise RuntimeError({str(exc)!r})\n"
        with open(os.path.join(it_dir, "skill.py"), "w") as f:
            f.write(skill)
        if zero_shot:
            results = {"task": task.name, "mode": args.mode, "honest_grasp": args.honest_grasp, "n": 0, "successes": 0,
                       "success_rate": 0.0, "failure_modes": {}, "trials": [], "zero_shot": True}
        else:
            results = run_trials(task, skill, args.trials, args.seed, verbose=False, **run_kw)
        results["iteration"], results["model"], results["usage"] = k, args.model, reply["usage"]
        if args.trace_api and not zero_shot:
            write_run_artifacts(it_dir, results, skill, task, args.mode)
        save_results(os.path.join(it_dir, "results.json"), results)
        image_text, attach = ("", []) if args.mode != "implementor" else save_failure_images(results, it_dir)
        modes = ", ".join(f"{m}={c}" for m, c in results["failure_modes"].items()) or "-"
        score = "zero-shot (not evaluated)" if zero_shot else \
            f"{results['successes']}/{args.trials} ({100 * results['success_rate']:.0f}%)  failures: {modes}"
        print(f"[iter {k}/{args.max_iters}] {score}  "
              f"tokens in/out: {reply['usage'].get('input_tokens')}/{reply['usage'].get('output_tokens')}"
              + (f"  cost ${cost:.3f} (total ${total_cost:.3f})" if cost is not None else ""))
        history.append({"iteration": k, "successes": results["successes"], "n": args.trials,
                        "success_rate": results["success_rate"], "failure_modes": results["failure_modes"],
                        "skill": os.path.relpath(os.path.join(it_dir, "skill.py"), REPO_ROOT)})
        if best is None or results["success_rate"] > best["success_rate"]:
            best = dict(history[-1])
            with open(os.path.join(run_dir, "best_skill.py"), "w") as f:
                f.write(skill)
        prev_skill, prev_results = skill, results
        history[-1]["cost_usd"] = round(cost, 4) if cost is not None else None
        if zero_shot:
            break
        if results["success_rate"] >= args.target:
            print(f"[loop] target reached at iteration {k}")
            break
        if cost is not None and cost > args.cost_cap:
            print(f"[loop] iteration cost ${cost:.2f} exceeds the cap ${args.cost_cap:.2f}; stopping")
            break
    summary = {"task": args.task, "model": args.model, "trials": args.trials, "target": args.target,
               "seed": args.seed, "honest_grasp": args.honest_grasp, "mode": args.mode,
               "depth_noise": args.depth_noise, "total_cost_usd": round(total_cost, 4),
               "camera_jitter": None if args.camera_jitter is None else list(args.camera_jitter), "iterations": history, "best": best,
               "zero_shot": zero_shot,
               "reached_target": bool(best and not zero_shot and best["success_rate"] >= args.target)}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if zero_shot:
        print(f"[loop] zero-shot skill written (no trials run); total cost ${total_cost:.3f}; "
              f"summary -> {os.path.join(run_dir, 'summary.json')}")
    else:
        print(f"[loop] best: {best['successes']}/{args.trials} at iteration {best['iteration']}; total cost "
              f"${total_cost:.3f}; summary -> {os.path.join(run_dir, 'summary.json')}")
    robot.close()
    return 0 if (zero_shot or summary["reached_target"]) else 1


if __name__ == "__main__":
    sys.exit(main())
