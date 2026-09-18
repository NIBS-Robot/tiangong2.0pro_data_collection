#!/usr/bin/env python3
"""
YAML to Python Dora Graph Converter

Converts Dora graph YAML configurations to Python files using the DoraGraph/DoraNode classes.
Uses RawSource for all node sources with proper relative-to-absolute path conversion.
"""

import yaml
import typer
from pathlib import Path
from typing import Dict, List, Any, Annotated


class YamlParser:
    """Parser for Dora graph YAML files."""

    def __init__(self, yaml_path: Path):
        self.yaml_path = yaml_path
        self.yaml_dir = yaml_path.parent

    def parse(self) -> Dict[str, Any]:
        """Parse the YAML file and return the graph structure."""
        with open(self.yaml_path, "r") as f:
            data = yaml.safe_load(f)
        return data

    def resolve_path(self, relative_path: str) -> Path:
        """Convert relative path to absolute path based on YAML file location."""
        return (self.yaml_dir / relative_path).resolve()

    def detect_source_type(self, source_path: str) -> tuple[str, str]:
        """Detect source type and return (type, content) for code generation."""
        if source_path.endswith(".py"):
            # Try to detect if it's a Python module path
            abs_path = self.resolve_path(source_path)
            try:
                # Convert file path to module path
                # This is a simplified approach - assumes standard project structure
                parts = abs_path.parts
                if "src" in parts:
                    src_idx = parts.index("src")
                    module_parts = parts[src_idx + 1 :]
                    # Remove .py extension
                    if module_parts[-1].endswith(".py"):
                        module_parts = module_parts[:-1] + (module_parts[-1][:-3],)
                    module_path = ".".join(module_parts)
                    return ("python", module_path)
            except Exception:
                pass
            # Fallback to raw path
            return ("raw", str(abs_path))
        else:
            # Check if it's likely a Rust executable
            if "." not in Path(source_path).name or source_path in ["robotd"]:
                return ("rust", Path(source_path).name)
            else:
                # Default to raw source
                abs_path = self.resolve_path(source_path)
                return ("raw", str(abs_path))


class CodeGenerator:
    """Generates Python code for DoraGraph from parsed YAML data."""

    def __init__(self, yaml_data: Dict[str, Any], yaml_parser: YamlParser):
        self.yaml_data = yaml_data
        self.yaml_parser = yaml_parser
        self.imports = set()

    def generate(self) -> str:
        """Generate complete Python code."""
        self._add_imports()

        code_parts = [
            self._generate_imports(),
            "",
            "def main():",
            self._generate_nodes(),
            self._generate_graph_creation(),
            *self._generate_graph_run(),
            "",
            'if __name__ == "__main__":',
            "    main()",
        ]

        return "\n".join(code_parts)

    def _add_imports(self):
        """Add required imports."""
        self.imports.update(
            [
                "DoraGraph",
                "DoraNode",
                "Input",
                "NodeOutput",
                "TimerOutput",
                "RawSource",
                "PythonSource",
                "RustSource",
            ]
        )

    def _generate_imports(self) -> str:
        """Generate import statements."""
        imports = sorted(self.imports)
        import_line = f"from robot_runtime.dora import {', '.join(imports)}"
        return f"{import_line}\nfrom pathlib import Path\nimport yaml"

    def _generate_graph_creation(self) -> str:
        """Generate graph creation code."""
        nodes = self.yaml_data.get("nodes", [])
        global_envs = self.yaml_data.get("global_envs", {})
        node_vars = [f"node_{node_data['id']}" for node_data in nodes]
        graph_name = self.yaml_parser.yaml_path.stem

        graph_args = [f'name="{graph_name}"']

        if node_vars:
            node_list = f"[{', '.join(node_vars)}]"
            graph_args.append(f"nodes={node_list}")

        if global_envs:
            envs_str = self._generate_envs(global_envs)
            graph_args.append(f"global_envs={envs_str}")

        return f"    graph = DoraGraph({', '.join(graph_args)})"

    def _generate_nodes(self) -> str:
        """Generate code for all nodes."""
        nodes = self.yaml_data.get("nodes", [])
        code_parts = [""]

        # Reset output variables
        self.output_variables = []

        # First pass: generate output variables
        for node_data in nodes:
            node_id = node_data["id"]
            custom = node_data.get("custom", {})
            self._generate_outputs(custom.get("outputs", []), node_id)

        # Add output variable declarations
        if self.output_variables:
            code_parts.append("    # Output variables for cross-node connections")
            code_parts.extend(self.output_variables)
            code_parts.append("")

        # Second pass: generate nodes
        for node_data in nodes:
            code_parts.extend(self._generate_single_node(node_data))
            code_parts.append("")

        return "\n".join(code_parts)

    def _generate_single_node(self, node_data: Dict[str, Any]) -> List[str]:
        """Generate code for a single node."""
        node_id = node_data["id"]
        custom = node_data.get("custom", {})

        # Handle source path
        source_path = custom.get("source", "")
        source_type, source_content = self.yaml_parser.detect_source_type(source_path)
        source_code = self._generate_source_code(source_type, source_content)

        # Handle inputs
        inputs_code = self._generate_inputs(custom.get("inputs", {}))

        # Handle outputs
        outputs_code = self._generate_outputs(custom.get("outputs", []), node_id)

        # Handle environment variables
        envs_code = self._generate_envs(custom.get("envs", {}))

        # Generate node creation
        code_parts = [
            f"    node_{node_id} = DoraNode(",
            f'        id="{node_id}",',
            f"        source={source_code},",
            f"        envs={envs_code},",
            f"        inputs={inputs_code},",
            f"        outputs={outputs_code}",
            "    )",
        ]

        # Generate input mappings
        mapping_code = self._generate_input_mappings(custom.get("inputs", {}))
        if mapping_code:
            code_parts.append(f"    node_{node_id}.map_inputs({mapping_code})")

        return code_parts

    def _generate_source_code(self, source_type: str, source_content: str) -> str:
        """Generate source code based on type."""
        if source_type == "python":
            return f'PythonSource(module="{source_content}")'
        elif source_type == "rust":
            return f'RustSource(exe_name="{source_content}")'
        else:  # raw
            return f'RawSource(raw_path=Path("{source_content}"))'

    def _generate_inputs(self, inputs_data: Dict[str, str]) -> str:
        """Generate inputs list code."""
        if not inputs_data:
            return "[]"

        input_items = []
        for input_name, input_source in inputs_data.items():
            # Determine data type based on input source
            if input_source.startswith("dora/timer"):
                data_type = "timer"
            elif any(
                keyword in input_name.lower()
                for keyword in ["image", "stereo", "video", "camera"]
            ) or input_source.endswith("/image"):
                data_type = "image"
            else:
                data_type = "raw"

            input_items.append(f'Input(name="{input_name}", data_type="{data_type}")')

        return f"[{', '.join(input_items)}]"

    def _generate_outputs(self, outputs_data: List[str], node_id: str) -> str:
        """Generate outputs list code and create output variables."""
        if not outputs_data:
            return "[]"

        output_items = []
        for output_name in outputs_data:
            # Determine data type based on output name
            if any(
                keyword in output_name.lower()
                for keyword in ["image", "stereo", "video", "camera"]
            ):
                data_type = "image"
            else:
                data_type = "raw"

            var_name = f"{node_id}_{output_name}"
            output_items.append(var_name)
            # Store variable creation for later
            if not hasattr(self, "output_variables"):
                self.output_variables = []
            self.output_variables.append(
                f'    {var_name} = NodeOutput(name="{output_name}", data_type="{data_type}")'
            )

        return f"[{', '.join(output_items)}]"

    def _generate_envs(self, envs_data: Dict[str, str]) -> str:
        """Generate environment variables dict code."""
        if not envs_data:
            return "{}"

        env_items = []
        for key, value in envs_data.items():
            env_items.append(f'"{key}": "{value}"')

        return (
            "{\n"
            + ",\n".join(f"            {item}" for item in env_items)
            + "\n        }"
        )

    def _generate_input_mappings(self, inputs_data: Dict[str, str]) -> str:
        """Generate input mapping code."""
        if not inputs_data:
            return ""

        mappings = []
        for input_name, input_source in inputs_data.items():
            if input_source.startswith("dora/timer/"):
                # Extract timer interval (e.g., "dora/timer/millis/100" -> "millis/100")
                interval = input_source.replace("dora/timer/", "")
                mappings.append(f'"{input_name}": TimerOutput(interval="{interval}")')
            elif "/" in input_source:  # Node output format: "node_id/output_name"
                # Parse node output reference
                source_node, output_name = input_source.split("/", 1)
                var_name = f"{source_node}_{output_name}"
                mappings.append(f'"{input_name}": {var_name}')
            # Skip other input sources that we can't handle yet

        if not mappings:
            return ""

        return (
            "{\n" + ",\n".join(f"        {mapping}" for mapping in mappings) + "\n    }"
        )

    def _generate_graph_run(self) -> str:
        """Generate graph run code."""
        return [
            "    yaml_dict = graph.to_yaml()",
            "    yaml_str = yaml.dump(yaml_dict, sort_keys=False)",
            '    print("Generated YAML:")',
            "    print(yaml_str)",
            "    graph.build()",
            "    # graph.run()  # Uncomment to run the graph",
        ]


app = typer.Typer(
    name="yaml-to-python",
    help="Convert Dora graph YAML configurations to Python code using DoraGraph/DoraNode classes.",
    rich_markup_mode="rich",
)


@app.command()
def convert(
    input_yaml: Annotated[Path, typer.Argument(help="Input YAML file path")],
    output_python: Annotated[Path, typer.Argument(help="Output Python file path")],
    force: Annotated[
        bool, typer.Option("--force", "-f", help="Overwrite output file if it exists")
    ] = False,
) -> None:
    """
    Convert a Dora graph YAML file to Python code.

    The generated Python code will use RawSource with absolute paths converted
    from relative paths in the original YAML file.
    """
    # Validate input file
    if not input_yaml.exists():
        typer.echo(f"❌ Error: Input file {input_yaml} does not exist", err=True)
        raise typer.Exit(1)

    if input_yaml.suffix not in [".yaml", ".yml"]:
        typer.echo(
            f"⚠️  Warning: Input file {input_yaml} does not have .yaml or .yml extension"
        )

    # Check if output file exists
    if output_python.exists() and not force:
        typer.echo(
            f"❌ Error: Output file {output_python} already exists. Use --force to overwrite.",
            err=True,
        )
        raise typer.Exit(1)

    try:
        # Parse YAML
        with typer.progressbar([1, 2, 3], label="Converting...") as progress:
            # Step 1: Parse YAML
            yaml_parser = YamlParser(input_yaml)
            yaml_data = yaml_parser.parse()
            next(progress)

            # Step 2: Generate Python code
            generator = CodeGenerator(yaml_data, yaml_parser)
            python_code = generator.generate()
            next(progress)

            # Step 3: Write output file
            with open(output_python, "w") as f:
                f.write(python_code)
            next(progress)

        typer.echo(
            f"✅ Successfully converted [bold]{input_yaml}[/bold] to [bold]{output_python}[/bold]"
        )

    except Exception as e:
        typer.echo(f"❌ Error: {e}", err=True)
        raise typer.Exit(1)


def main():
    """Entry point for the CLI application."""
    app()


if __name__ == "__main__":
    main()
