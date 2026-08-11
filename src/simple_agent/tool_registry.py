"""Safe registration, description, validation, and execution of Agent tools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping


ToolHandler = Callable[..., Any]
ToolPreflight = Callable[..., None]


class ToolArgumentError(ValueError):
    """Raised when model-generated tool arguments violate the declared schema."""


class UnknownToolError(LookupError):
    """Raised when the model requests a tool outside the explicit allow-list."""


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """A callable paired with the JSON Schema shown to the model."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: ToolHandler
    preflight: ToolPreflight | None = None
    approval_required: bool = False


class ToolRegistry:
    """Allow-list and execution boundary for model-accessible Python functions.

    Model output is untrusted input.  A request is executable only when its tool
    name was registered and its JSON arguments satisfy the tool schema.  The
    compact validator supports the subset most basic function tools need:
    object, string, number, integer, boolean, array, null, enum, required, and
    additionalProperties.
    """

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: Mapping[str, Any],
        handler: ToolHandler,
        preflight: ToolPreflight | None = None,
        approval_required: bool = False,
    ) -> None:
        """Register one explicitly described callable.

        Schemas are required instead of inferred from Python annotations.  This
        keeps the contract visible and permits descriptions, enums, and other
        constraints that annotations alone cannot express.
        """
        if not name or not name.replace("_", "").isalnum():
            raise ValueError("Tool name must contain letters, digits, or underscores.")
        if name in self._tools:
            raise ValueError(f"Tool {name!r} is already registered.")
        if parameters.get("type") != "object":
            raise ValueError("A tool parameter schema must have type 'object'.")
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            parameters=dict(parameters),
            handler=handler,
            preflight=preflight,
            approval_required=approval_required,
        )

    def definitions(self) -> list[dict[str, Any]]:
        """Return provider-ready function definitions sent with every model call."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": dict(tool.parameters),
                },
            }
            for tool in self._tools.values()
        ]

    def execute(self, name: str, arguments_json: str) -> Any:
        """Parse, validate, and invoke one registered tool.

        Importantly, this method never evaluates source code.  The model can only
        select an allow-listed Python callable and supply JSON data to it.
        """
        tool, arguments = self.prepare(name, arguments_json)
        return tool.handler(**arguments)

    def prepare(
        self,
        name: str,
        arguments_json: str,
    ) -> tuple[RegisteredTool, dict[str, Any]]:
        """Validate a call without executing it, suitable before approval."""
        tool = self._tools.get(name)
        if tool is None:
            raise UnknownToolError(f"Unknown tool: {name}")
        try:
            arguments = json.loads(arguments_json)
        except json.JSONDecodeError as exc:
            raise ToolArgumentError(f"Arguments are not valid JSON: {exc.msg}") from exc
        self._validate(arguments, tool.parameters, path="arguments")
        if not isinstance(arguments, dict):
            raise ToolArgumentError("Tool arguments must be a JSON object.")
        if tool.preflight is not None:
            tool.preflight(**arguments)
        return tool, arguments

    def _validate(
        self,
        value: Any,
        schema: Mapping[str, Any],
        *,
        path: str,
    ) -> None:
        """Validate the intentionally small JSON Schema subset used by tools."""
        expected = schema.get("type")
        type_checks: dict[str, Callable[[Any], bool]] = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            # bool subclasses int in Python, so numeric checks exclude it.
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }
        if expected in type_checks and not type_checks[expected](value):
            raise ToolArgumentError(f"{path} must be of type {expected}.")

        if "enum" in schema and value not in schema["enum"]:
            raise ToolArgumentError(f"{path} must be one of {schema['enum']!r}.")

        if "minimum" in schema and isinstance(value, (int, float)):
            if value < schema["minimum"]:
                raise ToolArgumentError(
                    f"{path} must be at least {schema['minimum']}."
                )

        if expected == "object" and isinstance(value, dict):
            properties = schema.get("properties", {})
            for required_name in schema.get("required", []):
                if required_name not in value:
                    raise ToolArgumentError(f"{path}.{required_name} is required.")
            if schema.get("additionalProperties") is False:
                unknown = set(value) - set(properties)
                if unknown:
                    names = ", ".join(sorted(unknown))
                    raise ToolArgumentError(f"{path} has unknown fields: {names}.")
            for key, item in value.items():
                if key in properties:
                    self._validate(item, properties[key], path=f"{path}.{key}")

        if expected == "array" and isinstance(value, list) and "items" in schema:
            for index, item in enumerate(value):
                self._validate(item, schema["items"], path=f"{path}[{index}]")
