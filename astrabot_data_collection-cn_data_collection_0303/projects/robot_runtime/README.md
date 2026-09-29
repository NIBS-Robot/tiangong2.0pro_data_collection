# robot_runtime
## File Structure
.
├── dora_nodes/
│   └── robot_rpc_node.py
├── src/
│   ├── robot_runtime/ # the python files
│   ├── livekit-bridge/ # bridge in rust
│   └── robot_learning_rust/ # common rust package
├── test_graph/
│   └── test_robot_rpc_node.yaml
├── pyproject.toml
├── README.md

## 环境安装(重要)

`robot_runtime` 是 src 布局的包(`src/robot_runtime`):仅把 `projects/` 加进 `sys.path`
(例如 venv 里的 `_rnd_code.pth`)能让 `robot_common` 这类扁平布局的包被找到,
但 **不会** 让 `robot_runtime.dora` 可导入,节点启动时会报:

```
ModuleNotFoundError: No module named 'robot_runtime.dora'
```

因此必须把它安装进运行 dora 的虚拟环境。在 `astrabot_data_collection-cn_data_collection_0303` 目录下执行:

```bash
uv pip install --offline --no-deps -e projects/robot_runtime
```

验证:

```bash
.venv/bin/python -c "import robot_runtime.dora; print(robot_runtime.dora.__file__)"
```

`.venv` 若被重建,需要重新执行上面的安装命令(或按仓库 AGENTS.md 使用
`uv sync --extra robot_data_collection`),否则同样的 `ModuleNotFoundError` 会再次出现。
