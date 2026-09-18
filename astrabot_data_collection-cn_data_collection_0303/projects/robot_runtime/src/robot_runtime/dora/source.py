from pydantic import BaseModel, Field, field_validator, ImportString, field_serializer
from pathlib import Path
from abc import abstractmethod
from typing import Union


class BaseSource(BaseModel):
    """Base abstract type for node sources (the 'executable' of the node)"""

    @property
    def path(self) -> Path:
        raise NotImplementedError("Subclass must implement this method")

    @abstractmethod
    def build(self):
        raise NotImplementedError("Subclass must implement this method")


class RawSource(BaseSource):
    """Raw source node"""

    raw_path: Path = Field(description="The path to the raw source")

    @field_validator("raw_path")
    def validate_absolute_path(cls, v: Path) -> Path:
        if not v.is_absolute():
            raise ValueError("Path must be absolute")
        return v

    @property
    def path(self) -> Path:
        return self.raw_path

    def build(self):
        """No build for raw sources"""
        pass


class PythonSource(BaseSource):
    """Python source node"""

    module: ImportString = Field(description="The module of the node")

    @field_serializer("module")
    def serialize_module(self, module, _info):
        """Serialize on the actual node types."""
        return module.__name__

    @property
    def path(self) -> Path:
        return Path(self.module.__file__)

    def build(self):
        """No build for python sources"""
        pass


class RustSource(BaseSource):
    """Rust source node"""

    exe_name: str = Field(description="The name of the executable")

    def build(self):
        """Build the rust source"""
        import subprocess

        subprocess.run(["cargo", "build", "--bin", self.exe_name, "-r"])

    @property
    def path(self) -> Path:
        """HACK: this is dirty method enforcing the path to the executable"""
        return (
            Path(__file__).parents[-5] / f"target/release/{self.exe_name}"
        ).absolute()


Source = Union[RawSource, PythonSource, RustSource]
