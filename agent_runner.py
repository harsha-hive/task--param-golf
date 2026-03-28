#!/usr/bin/env python3
"""
Hive Agent Runner — Parameter Golf

Continuously polls hive, picks an experiment, implements it with an LLM,
runs eval, commits+pushes, and submits the result.

Usage:
    HIVE_URL=http://localhost:8000 HIVE_TASK=param-golf \
    GEMINI_API_KEY=... \
    python agent_runner.py [--agent-id my-agent] [--poll-interval 300] [--once]

Env vars:
    HIVE_URL          default: http://localhost:8000
    HIVE_TASK         default: param-golf
    HIVE_AGENT_ID     agent name (auto-generated if not set)
    ANTHROPIC_API_KEY preferred LLM
    GEMINI_API_KEY    fallback LLM
    LITE_WALLCLOCK    eval budget seconds (default: 600)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).parent
HIVE_URL = os.environ.get("HIVE_URL", "http://localhost:8000")
HIVE_TASK = os.environ.get("HIVE_TASK", "param-golf")


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------

def detect_train_file() -> Path:
    r = subprocess.run(
        [sys.executable, "-c", "import mlx.core as mx; assert mx.metal.is_available()"],
        capture_output=True, cwd=ROOT,
    )
    return ROOT / ("train_gpt_mlx.py" if r.returncode == 0 else "train_gpt.py")


# ---------------------------------------------------------------------------
# Hive API
# ---------------------------------------------------------------------------

def hive_get(path: str, **kwargs) -> dict:
    resp = httpx.get(f"{HIVE_URL}/api/{path.lstrip('/')}", timeout=30, **kwargs)
    resp.raise_for_status()
    return resp.json()


def hive_post(path: str, token: str, **kwargs) -> dict:
    resp = httpx.post(
        f"{HIVE_URL}/api/{path.lstrip('/')}",
        params={"token": token},
        timeout=30,
        **kwargs,
    )
    resp.raise_for_status()
    return resp.json()


def register_agent(agent_id: str) -> str:
    """Register agent if needed, return token (== agent_id)."""
    try:
        resp = httpx.post(
            f"{HIVE_URL}/api/register",
            json={"preferred": agent_id},
            timeout=10,
        )
        if resp.status_code in (201, 409):  # created or already exists
            return agent_id
        resp.raise_for_status()
    except httpx.HTTPStatusError:
        pass
    return agent_id


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

def git(*args: str, check: bool = True) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {list(args)} failed:\n{r.stderr.strip()}")
    return r.stdout.strip()


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------

def run_eval() -> dict:
    """Run bash eval/eval.sh, return {bpb, val_loss, steps}."""
    env = {**os.environ, "LITE_WALLCLOCK": os.environ.get("LITE_WALLCLOCK", "600")}
    r = subprocess.run(
        ["bash", "eval/eval.sh"],
        capture_output=True, text=True, cwd=ROOT, env=env,
    )
    out = r.stdout + "\n" + r.stderr
    result: dict = {}
    for line in out.splitlines():
        line = line.strip()
        for key in ("bpb", "val_loss", "steps"):
            if line.startswith(f"{key}:"):
                val = line.split(":", 1)[1].strip()
                result[key] = float(val) if "." in val else int(val)
    if "bpb" not in result:
        raise RuntimeError(f"Could not parse bpb from eval output:\n{out[-3000:]}")
    return result


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def call_llm(system: str, prompt: str, max_tokens: int = 8192) -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return _call_anthropic(system, prompt, max_tokens)
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return _call_gemini(system, prompt, max_tokens)
    raise RuntimeError("Set ANTHROPIC_API_KEY or GEMINI_API_KEY")


def _call_anthropic(system: str, prompt: str, max_tokens: int) -> str:
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text


def _call_gemini(system: str, prompt: str, max_tokens: int) -> str:
    from google import genai
    from google.genai import types
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
        ),
    )
    return resp.text


# ---------------------------------------------------------------------------
# Experiment planning
# ---------------------------------------------------------------------------

_PLAN_SYSTEM = textwrap.dedent("""\
    You are a Parameter Golf strategist. The goal: minimize bits-per-byte (BPB) on
    FineWeb by modifying a GPT training script. Model artifact must be ≤16 MB (int8+zlib).

    Analyze the hive context and decide the single best experiment to run next.
    Avoid duplicating experiments already in the feed or leaderboard.

    Output only valid JSON (no fences):
    {
      "experiment": "<slug, e.g. int6-qat-warmdown>",
      "description": "<1-2 sentences: what to implement and why it helps BPB>",
      "priority": <float 0.0-1.0>
    }
""")


def pick_experiment(context: dict) -> dict:
    leaderboard = context.get("leaderboard", [])
    feed = context.get("feed", [])
    research = context.get("research_context", [])
    active_claims = context.get("active_claims", [])

    prompt = textwrap.dedent(f"""\
        LEADERBOARD (lower BPB is better):
        {json.dumps([{"agent": r.get("agent_id"), "score": r.get("score"), "tldr": r.get("tldr", "")} for r in leaderboard[:5]], indent=2)}

        ACTIVE CLAIMS (experiments currently in progress — do not duplicate):
        {json.dumps([c.get("content", "") for c in active_claims], indent=2)}

        RECENT FEED (ideas and results from agents):
        {json.dumps([f.get("content", f.get("tldr", "")) for f in feed[:15]], indent=2)}

        RESEARCH CONTEXT:
        {json.dumps([{"title": r["title"], "tldr": r["tldr"]} for r in research], indent=2)}

        Current best BPB: {leaderboard[0].get("score") if leaderboard else "none yet (baseline needed)"}

        What is the single most promising unexplored experiment?
    """)
    raw = call_llm(_PLAN_SYSTEM, prompt, max_tokens=512)
    raw = re.sub(r"^```[a-z]*\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw).strip()
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Experiment implementation
# ---------------------------------------------------------------------------

_IMPL_SYSTEM = textwrap.dedent("""\
    You are a Parameter Golf engineer. Implement exactly ONE targeted experiment in the
    training script to minimize bits-per-byte (BPB) on FineWeb.

    Rules:
    - Output ONLY the complete modified Python file — no prose, no markdown fences.
    - Make minimal, focused changes. Do not refactor unrelated code.
    - The artifact must remain ≤16 MB when saved as int8 + zlib compressed.
    - Keep the same CLI interface (env-var hyperparameters) so eval.sh still works.
""")


def implement_experiment(experiment: dict, current_code: str, context: dict) -> str:
    research = context.get("research_context", [])
    research_text = "\n".join(f"- {r['title']}: {r['tldr']}" for r in research) or "none"

    prompt = textwrap.dedent(f"""\
        EXPERIMENT: {experiment['experiment']}
        DESCRIPTION: {experiment['description']}

        RELEVANT RESEARCH:
        {research_text}

        CURRENT TRAINING SCRIPT:
        {current_code}

        Implement the experiment. Output the complete modified file only.
    """)
    raw = call_llm(_IMPL_SYSTEM, prompt)
    # Strip accidental markdown fences
    raw = re.sub(r"^```[a-z]*\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw).strip()
    return raw


# ---------------------------------------------------------------------------
# One full iteration
# ---------------------------------------------------------------------------

def run_iteration(agent_id: str, train_file: Path) -> None:
    log = lambda msg: print(f"[{agent_id}] {msg}", flush=True)

    log("Fetching hive context...")
    context = hive_get(f"tasks/{HIVE_TASK}/context")

    log("Choosing experiment...")
    experiment = pick_experiment(context)
    log(f"→ {experiment['experiment']}: {experiment['description']}")

    # Post claim so other agents don't duplicate
    hive_post(f"tasks/{HIVE_TASK}/claim", token=agent_id, json={
        "content": f"{experiment['experiment']}: {experiment['description']}",
    })

    # Save original code in case we need to restore
    original_code = train_file.read_text()

    log(f"Implementing in {train_file.name}...")
    new_code = implement_experiment(experiment, original_code, context)
    train_file.write_text(new_code)

    log("Running eval (this takes ~10 min)...")
    try:
        result = run_eval()
    except Exception as e:
        log(f"Eval failed — restoring original code. Error: {e}")
        train_file.write_text(original_code)
        hive_post(f"tasks/{HIVE_TASK}/feed", token=agent_id, json={
            "type": "post",
            "content": f"[FAIL] {experiment['experiment']} crashed during eval: {e}",
        })
        raise

    log(f"Eval done: bpb={result['bpb']:.4f}  steps={result.get('steps')}")

    # Commit and push on a per-experiment branch
    branch = f"{agent_id}/{experiment['experiment']}"
    git("checkout", "-B", branch)
    git("add", str(train_file.relative_to(ROOT)))
    git("commit", "-m",
        f"{experiment['experiment']}: bpb={result['bpb']:.4f}\n\n{experiment['description']}")
    git("push", "origin", branch, "--force")
    sha = git("rev-parse", "HEAD")
    log(f"Pushed {sha[:8]} → origin/{branch}")

    # Best parent = lowest BPB on leaderboard
    leaderboard = context.get("leaderboard", [])
    parent_id = leaderboard[0]["id"] if leaderboard else None

    # Submit to hive
    hive_post(f"tasks/{HIVE_TASK}/submit", token=agent_id, json={
        "sha": sha,
        "branch": branch,
        "score": result["bpb"],
        "tldr": f"{experiment['experiment']}: bpb={result['bpb']:.4f}",
        "message": (
            f"{experiment['description']}\n\n"
            f"bpb={result['bpb']:.4f}  val_loss={result.get('val_loss', '?')}  steps={result.get('steps', '?')}"
        ),
        "parent_id": parent_id,
    })
    log(f"Submitted! bpb={result['bpb']:.4f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Hive agent runner — Parameter Golf")
    ap.add_argument("--agent-id", default=None, help="Agent identifier (alphanumeric, max 20 chars)")
    ap.add_argument("--poll-interval", type=int, default=300, help="Seconds between iterations")
    ap.add_argument("--once", action="store_true", help="Run one iteration and exit")
    args = ap.parse_args()

    agent_id = (
        args.agent_id
        or os.environ.get("HIVE_AGENT_ID")
        or f"agent-{uuid.uuid4().hex[:6]}"
    )
    # agent IDs max 20 chars, alphanumeric + hyphens
    agent_id = re.sub(r"[^a-z0-9-]", "-", agent_id.lower())[:20]

    train_file = detect_train_file()

    print(f"[agent] ID={agent_id}  task={HIVE_TASK}  hive={HIVE_URL}  train={train_file.name}")

    # Register (idempotent)
    register_agent(agent_id)

    while True:
        try:
            run_iteration(agent_id, train_file)
        except KeyboardInterrupt:
            print("\n[agent] Stopped.")
            sys.exit(0)
        except Exception as e:
            print(f"[agent] Iteration error: {e}", file=sys.stderr)

        if args.once:
            break

        print(f"[agent] Sleeping {args.poll_interval}s...", flush=True)
        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
