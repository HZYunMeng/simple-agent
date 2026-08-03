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
- `check_syntax`：检查 `.py`、`.json` 和 `.toml` 文件语法，不执行代码。

文件工具拒绝绝对路径、`..` 路径逃逸、`.git`、`.env`、私钥文件和超过
100 KB 的文件。输入 `exit` 退出。

`create_directory`、`create_file` 和 `apply_patch` 会在执行前显示操作摘要并
请求一次性审批。输入 `y` 或 `yes` 才会执行，直接回车或其他输入会拒绝操作。
读取、列目录和语法检查等无副作用工具不会打断操作。拒绝不会退出 Agent，
而是作为工具结果反馈给模型；同一用户请求内完全相同的被拒操作不会重复询问。

修改已有文件时，Agent 必须先调用 `read_file`，再通过 `apply_patch` 提供
`old_text`、`new_text` 和准确的匹配次数。若文件在读取后发生变化，或旧文本
匹配次数不符合预期，修改会被拒绝，防止覆盖较新的内容或误改多处代码。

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

## 目录

```text
src/simple_agent/
  agent_loop.py       Agent 主循环
  conversation.py     对话和消息数据结构
  model_client.py     模型接口及 HTTP 实现
  tool_registry.py    工具注册、校验与执行
  workspace_tools.py  受限的目录、文件与语法工具
examples/
  run_agent.py        交互式示例
tests/
  test_agent.py       核心闭环测试
```

这个版本刻意不包含长期记忆、RAG、多 Agent、并行调用和持久化。它的目标是用尽量少的机制清晰展示 Agent 的必要闭环。
