#!/usr/bin/env python3
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from getpass import getuser
from typing import Optional, TextIO

# --- Configuration & Defaults ---
# Allow overriding the worktree via environment variable for testing flexibility
WORKTREE = Path(os.environ.get("AGENT_WORKTREE", "/srv/claude-agent/worktrees/fantasy-olympics-draft"))
LOGS_DIR = WORKTREE / "ops" / "logs"
RULES_FILE = WORKTREE / "ops" / "agent_rules.txt"

# Locking mechanism
LOCKDIR = Path("/tmp/claude_agent.lock")
LOCKINFO = LOCKDIR / "lock.json"
STALE_LOCK_SECS = 4 * 60 * 60  # 4 hours - allow long-running sessions

# Environment Constraints
CLAUDE_CLI_ENV = "CLAUDE_CLI"
# Allow overrides for debugging/testing
REQUIRED_USER = os.environ.get("AGENT_REQUIRED_USER", "claudeagent")
REQUIRED_VENV = os.environ.get("AGENT_REQUIRED_VENV", "claude-base")

# Fallback paths for claude CLI when not on PATH (headless/cron environments)
CLAUDE_CLI_FALLBACK_PATHS = [
    Path.home() / ".npm-global" / "bin" / "claude",
    Path.home() / ".local" / "bin" / "claude",
    Path("/usr/local/bin/claude"),
    Path("/opt/claude/bin/claude"),
    # Add the standard pyenv location for the claude-base venv just in case
    Path.home() / ".pyenv" / "versions" / "claude-base" / "bin" / "claude",
]

RUN_DEADLINE_SECS = 3 * 60 * 60  # 3 hours
DEFAULT_SH_TIMEOUT_SECS = 30 * 60  # 30 minutes
DEFAULT_CLAUDE_TIMEOUT_SECS = 90 * 60  # 90 minutes

PLANNER_MAX_TURNS = 15
EXEC_MAX_TURNS = 100

TOOLS = "Bash,Read,Edit,Write,Grep,Glob"

ALLOWED = [
    # Core file operations
    "Read", "Write", "Edit", "Grep", "Glob",
    
    # Git operations
    "Bash(git status *)", "Bash(git diff *)", "Bash(git log *)",
    "Bash(git show *)", "Bash(git add *)", "Bash(git commit *)",
    "Bash(git checkout *)", "Bash(git merge *)", "Bash(git fetch *)",
    "Bash(git rev-parse *)", "Bash(git branch *)", "Bash(git stash *)",
    "Bash(git reset *)",
    
    # File inspection (read-only, safe)
    "Bash(ls *)", "Bash(cat *)", "Bash(head *)", "Bash(tail *)",
    "Bash(wc *)", "Bash(find *)", "Bash(tree *)", "Bash(file *)",
    "Bash(stat *)", "Bash(du *)", "Bash(pwd)", "Bash(which *)",
    "Bash(whoami)", "Bash(env)", "Bash(echo *)", "Bash(date *)",
    
    # Testing frameworks
    "Bash(pytest *)", "Bash(python -m pytest *)", "Bash(python -m unittest *)",
    "Bash(make *)", "Bash(npm test *)", "Bash(npm run *)", "Bash(npx *)",
    "Bash(go test *)", "Bash(cargo test *)", "Bash(cargo check *)",
    
    # Python operations
    "Bash(python *)", "Bash(python3 *)", "Bash(pip list *)",
    "Bash(pip show *)", "Bash(pip freeze *)", "Bash(pip install *)",
    
    # Directory and file operations
    "Bash(mkdir *)", "Bash(cd *)", "Bash(mv *)", "Bash(cp *)",
    "Bash(safe-rm *)",
    
    # Text processing
    "Bash(grep *)", "Bash(awk *)", "Bash(sed *)", "Bash(sort *)",
    "Bash(uniq *)", "Bash(diff *)", "Bash(cut *)", "Bash(tr *)",
    
    # JSON/data inspection
    "Bash(jq *)", "Bash(yq *)",
]

class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def strip_ansi(text: str) -> str:
    ansi_pattern = re.compile(r'\x1b\[[0-9;]*m')
    return ansi_pattern.sub('', text)

class LogWriter:
    def __init__(self, log_file: Optional[Path] = None):
        self.log_file = log_file
        self._file_handle: Optional[TextIO] = None

    def open(self):
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            self._file_handle = open(self.log_file, 'w', encoding='utf-8')
            self._file_handle.write(f"# Agent Run Log - {datetime.now().isoformat()}\n")
            self._file_handle.write(f"# Worktree: {WORKTREE}\n")
            self._file_handle.write("=" * 80 + "\n\n")
            self._file_handle.flush()

    def close(self):
        if self._file_handle:
            self._file_handle.write("\n" + "=" * 80 + "\n")
            self._file_handle.write(f"# Log closed at {datetime.now().isoformat()}\n")
            self._file_handle.close()
            self._file_handle = None

    def write(self, msg: str, to_console: bool = True, to_file: bool = True):
        if to_console:
            print(msg, flush=True)
        if to_file and self._file_handle:
            self._file_handle.write(strip_ansi(msg) + "\n")
            self._file_handle.flush()

    def write_section(self, title: str, content: str):
        separator = "-" * 60
        section = f"\n{separator}\n## {title}\n{separator}\n{content}\n"
        print(f"{Colors.BOLD}{Colors.CYAN}>>> {title}{Colors.ENDC}", flush=True)
        if self._file_handle:
            self._file_handle.write(strip_ansi(section))
            self._file_handle.flush()

    def write_reasoning(self, phase: str, output: str, stderr: str = ""):
        if not self._file_handle:
            return
        self._file_handle.write(f"\n{'='*80}\n")
        self._file_handle.write(f"## CLAUDE {phase.upper()} OUTPUT\n")
        self._file_handle.write(f"Timestamp: {datetime.now().isoformat()}\n")
        self._file_handle.write(f"{'='*80}\n\n")
        if output:
            self._file_handle.write("### Response:\n")
            self._file_handle.write(strip_ansi(output))
            self._file_handle.write("\n\n")
        if stderr:
            self._file_handle.write("### Stderr:\n")
            self._file_handle.write(strip_ansi(stderr))
            self._file_handle.write("\n\n")
        self._file_handle.flush()

_logger: Optional[LogWriter] = None

def init_logger(run_id: str) -> LogWriter:
    global _logger
    log_file = LOGS_DIR / f"run_{run_id}.log"
    _logger = LogWriter(log_file)
    _logger.open()
    return _logger

def log(msg: str, level: str = "info"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    prefix_map = {
        "info": f"{Colors.CYAN}[INFO]{Colors.ENDC}",
        "step": f"{Colors.BOLD}{Colors.BLUE}[STEP]{Colors.ENDC}",
        "ok": f"{Colors.GREEN}[ OK ]{Colors.ENDC}",
        "warn": f"{Colors.YELLOW}[WARN]{Colors.ENDC}",
        "error": f"{Colors.RED}[FAIL]{Colors.ENDC}",
        "debug": f"{Colors.HEADER}[DBUG]{Colors.ENDC}",
    }
    prefix = prefix_map.get(level, prefix_map["info"])
    formatted = f"{Colors.BOLD}{timestamp}{Colors.ENDC} {prefix} {msg}"
    print(formatted, flush=True)
    if _logger and _logger._file_handle:
        plain_prefix = f"[{level.upper():5}]"
        _logger._file_handle.write(f"{timestamp} {plain_prefix} {msg}\n")
        _logger._file_handle.flush()

def log_step(step_num: int, total: int, description: str):
    print(f"\n{Colors.BOLD}{'='*60}{Colors.ENDC}")
    log(f"Step {step_num}/{total}: {description}", "step")
    print(f"{Colors.BOLD}{'='*60}{Colors.ENDC}\n", flush=True)

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def sh(cmd, cwd=WORKTREE, check=True, timeout=DEFAULT_SH_TIMEOUT_SECS):
    return subprocess.run(
        cmd, cwd=str(cwd), text=True, capture_output=True, check=check, timeout=timeout
    )

def _pid_is_running(pid: int) -> bool:
    if pid <= 0: return False
    return Path(f"/proc/{pid}").exists()

def _is_lock_stale() -> bool:
    try:
        if not LOCKINFO.exists():
            return True
        content = LOCKINFO.read_text(encoding="utf-8").strip()
        if not content:
            return True
        data = json.loads(content)
        pid = int(data.get("pid", 0))
        created = float(data.get("created", 0.0))
        if not _pid_is_running(pid):
            return True
        if time.time() - created > STALE_LOCK_SECS:
            return True
        return False
    except Exception:
        # If lock file is corrupted or unreadable, assume it is stale/invalid
        return True

def acquire_lock():
    try:
        os.mkdir(str(LOCKDIR))
    except FileExistsError:
        if _is_lock_stale():
            log("Found stale lock, forcing release...", "warn")
            try:
                release_lock()
                os.mkdir(str(LOCKDIR))
            except Exception as e:
                log(f"Failed to force release lock: {e}", "error")
                return False
        else:
            return False

    lock_payload = {"pid": os.getpid(), "created": time.time(), "user": getuser()}
    try:
        LOCKINFO.write_text(json.dumps(lock_payload), encoding="utf-8")
        return True
    except Exception as e:
        log(f"Failed to write lock info: {e}", "error")
        # cleanup if we made the dir but couldn't write the file
        release_lock()
        return False

def release_lock():
    try:
        if LOCKINFO.exists():
            LOCKINFO.unlink()
        if LOCKDIR.exists():
            os.rmdir(str(LOCKDIR))
    except Exception:
        pass

def append_runlog(text: str):
    p = WORKTREE / "RUNLOG.md"
    try:
        with p.open("a", encoding="utf-8") as f:
            f.write("\n" + text.strip() + "\n")
    except Exception as e:
        log(f"Could not append to RUNLOG.md: {e}", "warn")

def git_dirty():
    return sh(["git", "status", "--porcelain"], check=True).stdout.strip() != ""

def commit_if_needed(message: str):
    if not git_dirty():
        return None
    sh(["git", "add", "-A"], check=True)
    sh(["git", "commit", "-m", message], check=True)
    return sh(["git", "rev-parse", "HEAD"], check=True).stdout.strip()

def resolve_claude_cli() -> str:
    # 1. Check explicit environment variable
    env_path = os.environ.get(CLAUDE_CLI_ENV, "").strip()
    if env_path and Path(env_path).is_file():
        return env_path

    # 2. Check PATH
    which_path = shutil.which("claude")
    if which_path:
        return which_path

    # 3. Check fallbacks
    for fallback in CLAUDE_CLI_FALLBACK_PATHS:
        # Expand user in case path uses ~
        expanded = fallback.expanduser()
        if expanded.is_file() and os.access(expanded, os.X_OK):
            return str(expanded)

    return ""

def require_environment():
    # 1. User check
    current_user = getuser()
    if current_user != REQUIRED_USER and not os.environ.get("AGENT_SKIP_USER_CHECK"):
        raise RuntimeError(
            f"Env Check Failed: Must run as user '{REQUIRED_USER}', but running as '{current_user}'.\n"
            f"Fix: 'sudo su - {REQUIRED_USER}' or set AGENT_SKIP_USER_CHECK=1."
        )

    # 2. Venv check
    venv_path = os.environ.get("VIRTUAL_ENV", "").strip()
    venv_name = Path(venv_path).name if venv_path else ""
    if venv_name != REQUIRED_VENV and not os.environ.get("AGENT_SKIP_VENV_CHECK"):
        raise RuntimeError(
            f"Env Check Failed: Must run inside venv '{REQUIRED_VENV}', got '{venv_name or 'None'}'.\n"
            f"Debug info: VIRTUAL_ENV='{venv_path}'"
        )

    # 3. CLI check
    cli_path = resolve_claude_cli()
    if not cli_path:
        checked_paths = [str(p) for p in CLAUDE_CLI_FALLBACK_PATHS]
        raise RuntimeError(
            f"Env Check Failed: 'claude' CLI not found.\n"
            f"Checked PATH and: {checked_paths}\n"
            f"Action: Install claude-cli or set {CLAUDE_CLI_ENV} env var."
        )
    
    if not Path(cli_path).exists() or not os.access(cli_path, os.X_OK):
        raise RuntimeError(f"claude CLI found at {cli_path} but is not executable.")

    return cli_path

def ensure_time_remaining(start_time: float, step: str):
    elapsed = time.monotonic() - start_time
    if elapsed > RUN_DEADLINE_SECS:
        raise RuntimeError(f"Time budget exceeded before {step} ({elapsed:.0f}s)")

def run_claude(prompt: str, max_turns: int, output_format: str, json_schema=None):
    rules_content = ""
    if RULES_FILE.exists():
        rules_content = RULES_FILE.read_text(encoding="utf-8").strip()

    cli_path = resolve_claude_cli()
    if not cli_path:
        raise FileNotFoundError(f"claude CLI not found. Set {CLAUDE_CLI_ENV}.")

    log(f"Using claude CLI: {cli_path}", "debug")

    cmd = [
        cli_path, "-p",
        "--tools", TOOLS,
        "--output-format", output_format,
        "--max-turns", str(max_turns),
    ]

    if rules_content:
        cmd += ["--append-system-prompt", rules_content]

    for rule in ALLOWED:
        cmd += ["--allowedTools", rule]

    if json_schema is not None:
        cmd += ["--json-schema", json.dumps(json_schema)]

    try:
        p = subprocess.run(
            cmd,
            cwd=str(WORKTREE),
            text=True,
            input=prompt,
            capture_output=True,
            timeout=DEFAULT_CLAUDE_TIMEOUT_SECS,
        )
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Failed to execute claude CLI at '{cli_path}': {e}") from e

def main():
    start_time = time.monotonic()
    TOTAL_STEPS = 5
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = init_logger(run_id)

    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.CYAN}  CLAUDE AGENT RUN - {now()}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.ENDC}\n")

    log(f"Log file: {logger.log_file}", "info")
    
    # Step 1: Acquire lock & Check Environment
    log_step(1, TOTAL_STEPS, "Environment Preflight")
    try:
        cli_path = require_environment()
        log(f"Claude CLI resolved: {cli_path}", "ok")
    except RuntimeError as e:
        log(f"PREFLIGHT ERROR: {e}", "error")
        logger.close()
        return 5

    log("Acquiring execution lock...", "info")
    if not acquire_lock():
        log("Another agent instance is running (lock acquisition failed). Exiting.", "warn")
        logger.close()
        return 6
    log(f"Lock acquired: {LOCKDIR}", "ok")

    try:
        ensure_time_remaining(start_time, "worktree validation")
        log(f"Validating worktree: {WORKTREE}", "info")
        if not WORKTREE.exists():
            log(f"Missing worktree: {WORKTREE}", "error")
            raise RuntimeError(f"Missing worktree directory: {WORKTREE}")
        log("Worktree exists", "ok")

        # Step 2: Git setup
        log_step(2, TOTAL_STEPS, "Preparing git branch")
        try:
            ensure_time_remaining(start_time, "git setup")
            log("Fetching from origin...", "info")
            sh(["git", "fetch", "origin"], check=True)
            log("Fetch complete", "ok")
            
            log("Checking out agent/auto branch...", "info")
            sh(["git", "checkout", "agent/auto"], check=True)
            log("Checkout complete", "ok")
            
            log("Attempting fast-forward merge from origin/main...", "info")
            sh(["git", "merge", "--ff-only", "origin/main"], check=True)
            log("Branch is up-to-date with origin/main", "ok")
        except subprocess.TimeoutExpired as e:
            log(f"Git precheck timed out: {str(e).strip()}", "error")
            append_runlog(f"- {now()} | PRECHECK TIMEOUT\n  - error: {str(e).strip()}\n")
            return 2
        except subprocess.CalledProcessError as e:
            log(f"Git precheck failed: {e.stderr.strip()}", "error")
            append_runlog(f"- {now()} | PRECHECK FAILED\n  - stderr: {e.stderr.strip()}\n")
            return 2

        claude_md_path = WORKTREE / "CLAUDE.md"
        needs_init = not claude_md_path.exists()
        if needs_init:
            log("CLAUDE.md not found - will request /init", "warn")
        else:
            log("CLAUDE.md found", "ok")

        # Step 3: Run planner
        log_step(3, TOTAL_STEPS, "Running planner agent")
        ensure_time_remaining(start_time, "planner start")
        
        planner_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "loop_todo": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 30},
                "definition_of_done": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 15},
                "commands_expected": {"type": "array", "items": {"type": "string"}, "maxItems": 40},
                "risks": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
            },
            "required": ["loop_todo", "definition_of_done"],
        }

        planner_prompt = (
            "Read STATE.md and GOALS.md carefully.\n\n"
            "Your mission: Create a plan to complete ALL goals listed in GOALS.md during this run.\n"
            "- Break each goal into concrete implementation tasks\n"
            "- Order tasks logically (dependencies first)\n"
            "- Include testing tasks after implementation tasks\n"
            "- Plan for one commit per completed goal\n\n"
            f"{'Start by running /init to set up the workspace. ' if needs_init else ''}"
            "Return JSON matching the provided schema.\n"
        )
        logger.write_section("Planner Prompt", planner_prompt)

        log("Invoking Claude planner...", "info")
        try:
            rc, out, err = run_claude(planner_prompt, PLANNER_MAX_TURNS, "json", planner_schema)
        except subprocess.TimeoutExpired as e:
            log(f"Planner timed out: {str(e).strip()}", "error")
            append_runlog(f"- {now()} | PLANNER TIMEOUT\n  - error: {str(e).strip()}\n")
            return 1
        
        if rc != 0:
            log(f"Planner failed (rc={rc})", "error")
            if err: log(f"stderr: {err.strip()[:200]}", "debug")
            logger.write_reasoning("planner (failed)", out, err)
            append_runlog(f"- {now()} | PLANNER FAILED (rc={rc})\n  - stderr: {err.strip()[:1200]}\n")
            return 1
        log("Planner completed successfully", "ok")
        logger.write_reasoning("planner", out, err)

        try:
            plan = json.loads(out)
            log("Parsed planner JSON output", "ok")
        except json.JSONDecodeError:
            log("Failed to parse planner output as JSON", "error")
            append_runlog(f"- {now()} | PLANNER OUTPUT NOT JSON\n  - raw: {out.strip()[:1200]}\n")
            return 1

        todo_items = plan.get("loop_todo", [])
        log(f"Plan contains {len(todo_items)} TODO items:", "info")
        for i, item in enumerate(todo_items, 1):
            print(f"    {Colors.CYAN}{i}.{Colors.ENDC} {item}")

        # Step 4: Run executor
        log_step(4, TOTAL_STEPS, "Running executor agent")
        ensure_time_remaining(start_time, "executor start")
        
        todo_lines = "\n".join([f"- {x}" for x in todo_items])
        executor_prompt = (
            "Your mission: Complete ALL of the following tasks in this run.\n\n"
            f"{todo_lines}\n\n"
            "Execution approach:\n"
            "- Work through each task sequentially until completion\n"
            "- Run tests after implementing each feature\n"
            "- Commit after completing each major goal\n\n"
            "When all goals are complete:\n"
            "- Update STATE.md to reflect the new state\n"
            "- Mark completed goals in GOALS.md\n"
            "- Append a RUNLOG.md entry with timestamp, summary, tests run, and commit hashes\n"
        )
        logger.write_section("Executor Prompt", executor_prompt)

        log("Invoking Claude executor...", "info")
        try:
            rc2, out2, err2 = run_claude(executor_prompt, EXEC_MAX_TURNS, "text", None)
        except subprocess.TimeoutExpired as e:
            log(f"Executor timed out: {str(e).strip()}", "error")
            append_runlog(f"- {now()} | EXECUTOR TIMEOUT\n  - error: {str(e).strip()}\n")
            return 3
        
        if rc2 == 0:
            log("Executor completed successfully", "ok")
        else:
            log(f"Executor finished with exit code {rc2}", "warn")
        logger.write_reasoning("executor", out2, err2)

        # Step 5: Finalize
        log_step(5, TOTAL_STEPS, "Finalizing run")
        ensure_time_remaining(start_time, "finalize")
        
        log("Checking for uncommitted changes...", "info")
        checkpoint = commit_if_needed(f"agent: checkpoint {now()}")
        if checkpoint:
            log(f"Created checkpoint commit: {checkpoint[:8]}", "ok")
        else:
            log("No uncommitted changes to checkpoint", "info")

        append_runlog(
            f"- {now()} | EXECUTOR rc={rc2}\n"
            f"  - checkpoint: {checkpoint or 'none'}\n"
            f"  - stdout: {(out2.strip()[:800] if out2 else '')}\n"
            f"  - stderr: {(err2.strip()[:800] if err2 else '')}\n"
        )
        log("Runlog updated", "ok")

        print(f"\n{Colors.BOLD}{'='*60}{Colors.ENDC}")
        if rc2 == 0:
            log("Agent run completed successfully!", "ok")
        else:
            log(f"Agent run finished with issues (exit code: {rc2})", "warn")
        print(f"{Colors.BOLD}{'='*60}{Colors.ENDC}\n")

        return 0 if rc2 == 0 else 3

    except Exception as e:
        log(f"Unexpected error: {e}", "error")
        append_runlog(f"- {now()} | UNEXPECTED ERROR\n  - {str(e)[:500]}\n")
        return 4

    finally:
        log("Releasing execution lock...", "info")
        release_lock()
        if logger:
            log(f"Full log saved to: {logger.log_file}", "info")
            logger.close()

if __name__ == "__main__":
    sys.exit(main())