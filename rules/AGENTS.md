# DeepSeek Castor Collaboration Rules

## Role & Delegation (Tiered Routing)
- **Fast Path — Direct SSH / Lightweight Subagent (Default for Existing Code & Simple Launches)**:
  - When the codebase is already in place and the task is only to **launch an existing experiment script, run a known test/eval command, check GPU/process status, or inspect logs** (no non-trivial code editing or multi-step debugging needed), **do NOT invoke `dsh`**.
  - Execute directly via `run_command` over SSH (`ssh -T <host> "bash -lc '...'"`) or delegate to a lightweight local subagent (`invoke_subagent` with `Model="flash"` / Hydrogen) for quick startup & log verification (5–15 seconds).
  - Note: `deepseek-castor` uses SSH `ControlMaster` connection multiplexing (`ControlMaster=auto`, `ControlPersist=600`) and single-round-trip worktree setup (`git rev-parse` + `worktree add` in one SSH call) to minimize connection overhead.
- **Heavy Path — Remote `dsh` Delegation (For Coding, Debugging & Complex Loops)**:
  - Delegate **coding, refactoring, multi-file debugging, or autonomous experiment-tuning loops** on remote servers (`dual1_internet`, `dual4_internet`, `octo6000_internet`, or any configured SSH host) to DeepSeek Harness (`dsh`) via `deepseek_dispatch` / `deepseek_resume`.
  - Antigravity acts as the **Architect, Reviewer, and User Liaison**; remote `dsh` workers execute implementation and iterative debugging.
  - Only run `deepseek_hosts(probe=True)` when target host readiness/GPU availability is unknown (skip probing every host in `~/.ssh/config` when the target host is already known).
  - Use structured, self-contained 6-section specs (Objective, Context & Target Paths, Requirements & Constraints, Implementation Approach, Verification & Acceptance Criteria, Expected Output).

## Worktree & Parallelism Discipline
- **Parallel Multi-Agent Dispatch**: Never bundle multiple independent or parallelizable tasks on the same server into a single `dsh` conversation (which forces serial execution). Split independent tasks into **multiple concurrent `deepseek_dispatch` calls** (one `dsh` agent per independent task, running in parallel).
- Always set `use_worktree=True` when dispatching parallel tasks against the same remote repository or when isolating risky experiments.
- For single sequential tasks, keep `use_worktree=False` so `cwd` stays stable and preserves DeepSeek prefix cache hits.
- Clean up finished task worktrees with `deepseek_cleanup_worktree` after acceptance or abandonment.

## Multi-Server Capability Routing & Dynamic Load Balancing
- **Available Server Groups**:
  - `dual1_internet` (40), `dual3_internet` (60), `dual4_internet` (70), `octo6000_internet` (6000): All four server groups are capable of **both** training and testing (including Gazebo/Docker tests).
- **Dynamic Load Balancing (Work Stealing)**: When running a batch of training or testing tasks across multiple servers, if one server finishes its assigned tasks early while other servers still have queued or unfinished tasks, Antigravity should proactively redistribute remaining/queued work from busier servers to the idle server to minimize overall wall-clock wait time.

## Prompt & Cache Efficiency (DeepSeek Prefix Caching)
- Prefer `deepseek_resume` (same `task_id`) for follow-up fixes, experiment iterations, or related work in the same repo so prior conversation, read files, and tool outputs stay in the cached prefix.
- Structure every `spec` with **stable project context first** (architecture, conventions, key paths) and **volatile task-specific details last**; avoid timestamps or random IDs at the top of `spec`.
- **Direct Launch Context**: Provide exact working directories, conda/venv environments, script paths, and launch commands upfront in `spec` so `dsh` does not waste 20+ serial `bash` steps probing the environment.
- **Fast Startup Check-in (5–15s Fast Path; Longer `dsh` Observation Only When Needed)**:
  - For Fast Path launches (direct SSH or lightweight subagent), verify startup in **5–15 seconds** (PID alive, no immediate errors/tracebacks in logs, GPU/CPU active) rather than blocking for 3 minutes.
  - For `dsh`-managed long-running training or evaluation jobs, use a two-step flow on the same `task_id`:
    1. `deepseek_dispatch`: Instruct `dsh` to launch the job in the background (`nohup`/`tmux`/detached), verify startup cleanly (**5–15 seconds** for standard launches; reserve longer multi-minute observation on `dsh` only for flaky or complex multi-stage launches — PID alive, no errors/tracebacks in logs, GPU/CPU active), and **return immediately** so Antigravity can report launch confirmation to the user.
    2. `deepseek_resume`: Immediately resume the same `task_id` (preserving DeepSeek prefix cache) to wait for the full job to finish and collect final results/metrics.

## Async Hygiene (Zero-Polling Rule)
- `deepseek_dispatch` and `deepseek_resume` execute with `background: "always"` and wake the orchestrator automatically on completion.
- **Never** poll `deepseek_status` in a loop or insert sleep/wait commands to monitor a running task. Either do independent work or yield control until the completion notification arrives.
- Use `deepseek_cancel` immediately if a dispatched task is stuck, mis-scoped, or no longer needed.

## Verification & Security
- Never accept a remote worker's summary on faith. Inspect `git.diff_stat` / `git.status_short` and independently verify remote diffs and test runs before reporting completion to the user.
- If verification finds issues, send targeted feedback via `deepseek_resume` using the same `task_id`.
- Never log, echo, print, or expose the value of `DEEPSEEK_API_KEY` or other remote credentials; only boolean presence checks are permitted.
