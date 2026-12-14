# DeepSeek Castor

An Antigravity MCP plugin (modeled after `codex-castor`) for orchestrating remote **DeepSeek Harness (`dsh`)** coding and GPU experiment tasks over SSH on compute servers such as `dual1_internet`, `dual4_internet`, and `octo6000_internet`.

一个用于 Google Antigravity 的 MCP 插件（参考 `codex-castor` 架构），通过 SSH 调度远程 GPU/算力服务器上的 **DeepSeek Harness (`dsh`)** 执行编码实现与实验任务。

---

## Architecture / 架构说明

- **Antigravity (Architect & Reviewer / 架构师与验收者)**：负责拆解需求、选择服务器、编写结构化任务 Spec、并行调度与独立验收（查看远端 `git diff` 与验证测试）。
- **Remote `dsh` Worker (Executor / 远端执行器)**：在目标服务器的工作目录（或隔离 Git Worktree）中运行 `dsh headless --json`，实时流式回传 NDJSON 事件并支持多轮 `deepseek_resume`。
- **Stdio MCP Server (`mcp/server.py`)**：零第三方依赖（仅 Python 3.9+ 标准库），使用多线程并发处理 `tools/call`，不阻塞 `deepseek_status` / `deepseek_cancel` 等控制类调用。

### Directory Layout / 目录结构

```text
deepseek-castor/
├── plugin.json                          # Antigravity plugin manifest
├── mcp_config.json                      # Stdio MCP server & background tool config
├── mcp/
│   ├── server.py                        # Newline-delimited JSON-RPC 2.0 MCP server
│   ├── runner.py                        # Tool handlers & SSH process lifecycle
│   ├── ssh_utils.py                     # ~/.ssh/config parser, bash -lc wrapper, probe & git helpers
│   ├── ndjson.py                        # dsh headless --json event & token accumulator
│   └── state.py                         # Atomic task state & log artifact storage
├── skills/deepseek-orchestrator/SKILL.md # Orchestrator SOP & 6-section spec template
├── rules/AGENTS.md                      # Collaboration & zero-polling async rules
├── tests/test_server.py                 # Unit tests (stdlib unittest)
└── README.md
```

---

## MCP Tools / 工具列表

| Tool | Background Mode | Purpose / 用途 |
| :--- | :--- | :--- |
| `deepseek_hosts` | `off` | 解析 `~/.ssh/config`（优先高亮 `dual1_internet`, `dual4_internet`, `octo6000_internet`）；`probe=True` 时并行检测 `dsh`、`DEEPSEEK_API_KEY`（仅布尔状态，绝不打印密钥）和 `nvidia-smi` GPU 状态。 |
| `deepseek_dispatch` | `always` | 在指定远端 `host` 的 `workdir`（或隔离工作树 `<git_root>/.deepseek-worktrees/<task_id>`，分支 `dsh/<task_id>`）启动 `dsh` 任务，实时记录 `.jsonl` 事件并采集 `git status` / `git diff --stat`。 |
| `deepseek_resume` | `always` | 使用已保存的 `session_id` 恢复既有任务，传入审阅反馈进行多轮返工或追加任务。 |
| `deepseek_status` | `off` | 查询单个 `task_id` 详细状态，或列出近期/活跃任务摘要。 |
| `deepseek_cancel` | `off` | 终止正在运行的远端 SSH 子进程并标记任务为 `cancelled`。 |
| `deepseek_cleanup_worktree` | `off` | 清理 `use_worktree=True` 创建的远端 git worktree（可选删除 `dsh/<task_id>` 分支）。 |

---

## Remote Shell Compatibility / 远端环境适配

Non-interactive SSH shells often miss `~/.local/bin` and `~/.bashrc` exports (or print noisy banners such as `🚀 代理已开启`). Every remote SSH command automatically runs via:

```bash
bash -lc 'source ~/.bashrc </dev/null >/dev/null 2>&1 || true; export PATH="$HOME/.local/bin:$PATH"; ...'
```

- Prompts (`spec` / `feedback`) are piped over SSH `stdin` so special characters never break shell quoting.
- Non-JSON stdout noise lines are safely ignored during NDJSON parsing.

---

## Usage Examples / 使用示例

1. **Probe remote servers / 检查服务器与 GPU 状态**
   - `deepseek_hosts(probe=True)`
2. **Dispatch an isolated task / 在隔离工作树派发任务**
   - `deepseek_dispatch(host="dual1_internet", workdir="~/projects/my-model", use_worktree=True, spec="...")`
3. **Resume with review feedback / 验收后打回修改**
   - `deepseek_resume(task_id="dsh-20261203-...", feedback="Fix edge case in loader.py and re-run pytest.")`
4. **Clean up worktree / 清理工作树**
   - `deepseek_cleanup_worktree(task_id="dsh-20261203-...", delete_branch=True)`

---

## Running Tests / 运行测试

```bash
cd ~/.gemini/config/plugins/deepseek-castor
python3 -m unittest discover -s tests -v
```
