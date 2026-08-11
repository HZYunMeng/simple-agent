# Simple Agent

一个只依赖 Python 标准库的最小 Agent。项目有四个核心模块：

- `Conversation`：保存用户、模型和工具消息。
- `ModelClient`：隔离模型 API，并提供 OpenAI 兼容实现。
- `ToolRegistry`：注册工具、生成工具定义、校验参数和执行工具。
- `AgentLoop`：驱动“模型决策 -> 工具执行 -> 模型继续决策”的循环。

## 运行环境

- Python 3.11 或更高版本
- `tzdata`（Windows 上的 IANA 时区数据库，安装项目时会自动安装）
- 一个支持 Chat Completions 和 tool calling 的 OpenAI 兼容 API

先安装项目及其运行依赖：

```powershell
python -m pip install -e .
```

## 运行示例

PowerShell：

```powershell
$env:OPENAI_API_KEY = "你的 API Key"
$env:OPENAI_MODEL = "你的模型名称"
$env:OPENAI_BASE_URL = "https://api.openai.com/v1" # 可省略
$env:AGENT_WORKSPACE = "C:\Users\你的用户名\Documents\agent-output"
python examples/run_agent.py
```

`AGENT_WORKSPACE` 必须是已经存在的目录。没有设置时，默认使用启动命令所在的
当前目录。模型只能访问这个目录内部的相对路径，不能读取或写入其他位置。

示例 Agent 提供以下工具：

- `calculator`：安全计算基本数学表达式。
- `get_current_time`：查询 IANA 时区的当前时间。
- `list_directory`：列出工作区内的一个目录。
- `create_directory`：创建新目录。
- `create_file`：创建 UTF-8 文本文件，不覆盖已有文件。
- `read_file`：读取工作区内有大小限制的 UTF-8 文本文件。
- `apply_patch`：对刚读取过的已有文件执行精确文本替换并返回 diff。
- `replace_file`：读取后一次性替换已有文件的完整内容，不删除或重建文件。
- `check_syntax`：检查 `.py`、`.json` 和 `.toml` 文件语法，不执行代码。
- `delete_file`：删除刚读取且之后未变化的普通文本文件，不删除目录。
- `run_shell`：经过审批后运行受限的开发命令。

文件工具拒绝绝对路径、`..` 路径逃逸、`.git`、`.env`、私钥文件和超过
100 KB 的文件。输入 `exit` 退出。

`apply_patch`、`replace_file`、`delete_file` 和 `run_shell` 会在执行前显示
操作摘要并请求一次性审批。输入 `y` 或 `yes` 才会执行，直接回车或其他输入
会拒绝操作。当前示例配置允许 `create_directory` 和 `create_file` 自动执行；
如需审批，可将它们加入 `ApprovalPolicy.required_tools`。
读取、列目录和语法检查等无副作用工具不会打断操作。拒绝不会退出 Agent，
而是作为工具结果反馈给模型；同一用户请求内完全相同的被拒操作不会重复询问。

修改已有文件时，Agent 必须先调用 `read_file`，再通过 `apply_patch` 提供
`old_text`、`new_text` 和准确的匹配次数。若文件在读取后发生变化，或旧文本
匹配次数不符合预期，修改会被拒绝，防止覆盖较新的内容或误改多处代码。

删除文件也必须先调用 `read_file`。工具只删除普通文件；目录、敏感路径、符号
链接以及读取后发生变化的文件都会被拒绝。当前用户消息还必须明确包含删除意图
（如“删除”“移除”“delete”“remove”）；“修改”或“重写”文件不构成删除授权，
Agent 不允许通过“先删除、再创建同名文件”来代替 `apply_patch`。

`run_shell` 并不是任意 PowerShell。它通过参数数组和 `shell=False` 执行命令，
不会解析管道、重定向、`&&` 等 Shell 语法。默认允许：

```text
python   运行工作区中的 .py 文件，或 unittest/compileall/py_compile/pytest
git      只允许 status/diff/log/show
pytest   运行测试
ruff     代码检查
mypy     类型检查
```

`python -c`、交互式 Python、`python -m pip`、Git 写操作、绝对路径参数和工作区
路径逃逸均被拒绝。命令有最长 120 秒超时和 20,000 字符输出限制，子进程不会
继承常见的 API Key、Token、密码或 Python 路径注入环境变量。即使命令符合
白名单，每一次执行仍需要人工审批，因为测试或项目脚本本身可能产生副作用。

例如，先在 PowerShell 创建一个专用目录：

```powershell
New-Item -ItemType Directory -Force "$HOME\Documents\agent-output"
$env:AGENT_WORKSPACE = "$HOME\Documents\agent-output"
python examples/run_agent.py
```

然后可以对 Agent 说：

```text
创建 demo 文件夹，在里面创建 hello.py，程序运行时打印 Hello World。
```

## 执行测试

项目测试不访问网络，也不需要 API Key：

```powershell
python -m unittest discover -s tests -v
```

## Connect MCP servers

### Try the local time MCP Server

The repository includes a small MCP Server for learning. It exposes one MCP
tool named `get_current_time`; the Agent starts it automatically through the
local `stdio` transport:

```powershell
$env:MCP_CONFIG = "$PWD\mcp.local.json"
python examples\run_agent.py
```

After startup, the discovered tool is named `local_time__get_current_time`.
Ask the Agent, for example:

```text
请调用时间工具查询 Asia/Shanghai 的当前时间
```

MCP tools are approval-gated in this project, so the terminal asks for
confirmation before the local MCP Server executes the call.

The project supports trusted MCP servers over local `stdio` and remote
Streamable HTTP. The server command or URL, arguments, working directory,
headers, and environment must be written by a human in a JSON file. The Agent
does not install or discover arbitrary servers by itself.

Copy `mcp.example.json` and edit it for the MCP server you want to use:

```powershell
$env:MCP_CONFIG = "C:\path\to\mcp.json"
python examples/run_agent.py
```

At startup, the Agent calls `initialize` and `tools/list`, then registers each
tool with a name such as `my_server__search`. MCP tools are marked as requiring
approval, so the interactive example asks before every MCP call. Their JSON
results are returned to the model as ordinary tool results.

For a remote MCP service such as an Alibaba Cloud Model Studio service, use:

```json
{
  "servers": [
    {
      "name": "bailian",
      "transport": "streamable_http",
      "url": "https://dashscope.aliyuncs.com/api/v1/mcps/market-cmgjmcp00074909/mcp",
      "headers": {
        "Authorization": "Bearer ${DASHSCOPE_API_KEY}"
      }
    }
  ]
}
```

Set the secret in PowerShell before starting the Agent:

```powershell
$env:DASHSCOPE_API_KEY = "your-api-key"
$env:MCP_CONFIG = "C:\path\to\mcp.json"
python examples/run_agent.py
```

`${DASHSCOPE_API_KEY}` is expanded from the environment when the JSON is
loaded. Do not commit a real API key to `mcp.json`.

Resources, prompts, OAuth, and dynamic server installation are intentionally
outside the current scope. The remote transport currently expects the server's
authentication header format to be supplied by its provider documentation.

## 目录

```text
src/simple_agent/
  agent_loop.py       Agent 主循环
  conversation.py     对话和消息数据结构
  model_client.py     模型接口及 HTTP 实现
  tool_registry.py    工具注册、校验与执行
  workspace_tools.py  受限的目录、文件与语法工具
  shell_tools.py      受限的开发命令执行工具
examples/
  run_agent.py        交互式示例
tests/
  test_agent.py       核心闭环测试
```

这个版本刻意不包含长期记忆、RAG、多 Agent、并行调用和持久化。它的目标是用尽量少的机制清晰展示 Agent 的必要闭环。
