from pathlib import Path
import yamale
from yamale import YamaleError
import yaml


def validate_bt(data: str | Path | dict, is_path: bool = True) -> dict:
    """Validate and optionally parse the behavior tree, throw error if invalid

    Args:
        data: the behavior tree data, can be a path to a yaml file, a yaml string, or a dict
        is_path: whether the data is a path (True) or raw data (False)

    Returns:
        the validated behavior tree data
    """
    schema = yamale.make_schema(Path(__file__).parent / "schema.yaml", parser="ruamel")

    if is_path:
        # data is a path to a file
        data = yamale.make_data(data, parser="ruamel")
    else:
        # data is either a string (YAML content) or a dict
        if isinstance(data, dict):
            # Convert dict to YAML string first
            yaml_content = yaml.dump(data, default_flow_style=False)
            data = yamale.make_data(content=yaml_content)
        else:
            # data is a string (YAML content)
            data = yamale.make_data(content=data)

    yamale.validate(schema, data)
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate_bt(args.data)
    except YamaleError as e:
        print(e)
        exit(1)

    print("bt is valid!")
