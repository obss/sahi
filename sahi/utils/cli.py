"""A small command line runner that calls Python functions with flags, like ``sahi predict --source x``."""

import ast
import inspect
import json
import re
import sys
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any, NamedTuple, NoReturn

_FLAG = re.compile(r"^--?[a-zA-Z]")


class Command(NamedTuple):
    """A function that is imported when its command runs, so the other commands start faster."""

    module: str
    function: str


class _BareWords(ast.NodeTransformer):
    """Turn bare names into strings, so ``[person, car]`` reads as ``["person", "car"]``."""

    def visit_Name(self, node: ast.Name) -> ast.Constant:
        return ast.Constant(node.id)


def parse_value(text: str) -> Any:
    """Read a command line value as a Python literal, or keep it as text."""
    try:
        return ast.literal_eval(_BareWords().visit(ast.parse(text, mode="eval")))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return text


def _fail(message: str, usage: str) -> NoReturn:
    print(f"ERROR: {message}\n{usage}", file=sys.stderr)
    sys.exit(2)


def _usage(name: str, target: Any) -> str:
    if isinstance(target, Mapping):
        return f"Usage: {name} <{'|'.join(target)}>"
    params = []
    for param in inspect.signature(target).parameters.values():
        if param.kind is param.VAR_POSITIONAL:
            params.append(f"[{param.name.upper()} ...]")
        elif param.kind is not param.VAR_KEYWORD:
            required = param.default is param.empty
            params.append(f"--{param.name}" if required else f"[--{param.name}={param.default!r}]")
    summary = (inspect.getdoc(target) or "").split("\n\n")[0]
    return f"Usage: {name} {' '.join(params)}\n\n{summary}".rstrip()


def _read(text: str, param: inspect.Parameter | None) -> Any:
    """Read the value of a parameter: text as typed, a list also from a single item, the rest as a literal."""
    value = parse_value(text)
    if value is None or not param:
        return value
    if param.annotation in (str, str | None):  # a name can be 2024 or exp#2, only quotes change it
        return value if text[:1] in ("'", '"') else text
    # "false" as text would count as True
    if param.annotation in (bool, bool | None) and isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    kind = str(param.annotation)
    if "list" not in kind:
        return value
    if isinstance(value, str):  # also a list that is no Python literal, like ``person,traffic light``
        value = [item.strip() for item in value.strip("[]").split(",")]
    items = value if isinstance(value, (list, tuple, set)) else [value]
    # a class can have a number as its name
    return [str(item) if "list[str]" in kind else item for item in items]


def _call(name: str, func: Callable, args: list[str]) -> Any:
    signature = inspect.signature(func)
    names = {p.name for p in signature.parameters.values() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    takes_any = any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values())
    positional: list[str] = []
    keywords: dict[str, Any] = {}
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if not _FLAG.match(arg):
            positional.append(arg)
            continue
        key, has_value, value = arg.lstrip("-").partition("=")
        key = key.replace("-", "_")
        bare = not has_value and (index == len(args) or _FLAG.match(args[index]))
        if bare and key not in names and key.startswith("no") and (key[2:] in names or takes_any):
            keywords[key[2:]] = False
            continue
        if key not in names and not takes_any:
            _fail(f"unknown flag --{key}", _usage(name, func))
        if bare:
            keywords[key] = True
            continue
        if not has_value:
            value = args[index]
            index += 1
        keywords[key] = _read(value, signature.parameters.get(key))
    # flags set their parameters, words fill the others in order and the rest go to *args
    ordered = []
    for param in signature.parameters.values():
        if param.kind is param.VAR_POSITIONAL:
            ordered += [_read(text, param) for text in positional]
            positional = []
        elif param.kind is param.POSITIONAL_OR_KEYWORD and param.name in keywords:
            ordered.append(keywords.pop(param.name))
        elif param.kind is param.POSITIONAL_OR_KEYWORD and positional:
            ordered.append(_read(positional.pop(0), param))
        elif param.kind is param.POSITIONAL_OR_KEYWORD:
            break
    try:
        signature.bind(*ordered, *positional, **keywords)
    except TypeError as error:
        _fail(str(error), _usage(name, func))
    return func(*ordered, *positional, **keywords)


def _one_line(value: Any) -> str:
    if isinstance(value, str):
        return value.replace("\n", " ")
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value).replace("\n", " ")


def _print_result(result: Any) -> None:
    """Print a returned value the way fire did: a dict as aligned lines, a list one item per line."""
    if isinstance(result, Mapping):
        width = max((len(str(key)) for key in result), default=0) + 1
        print("\n".join(f"{f'{key}:':{width}s} {_one_line(value)}" for key, value in result.items()) or "{}")
    elif isinstance(result, (list, set, frozenset)):
        for item in result:
            print(_one_line(item))
    elif isinstance(result, tuple):
        print(_one_line(result))
    elif result is not None:
        print(result)


def run_cli(target: Callable | Mapping, args: list[str] | None = None, name: str = "sahi") -> None:
    """Pick a command from nested dicts by name, then call it with the rest of the arguments.

    Args:
        target: A function, or a dict of command names to functions, values or more dicts.
        args: The command line arguments, ``sys.argv[1:]`` when None.
        name: The program name shown in the usage text.
    """
    args = sys.argv[1:] if args is None else list(args)
    while isinstance(target, Mapping):
        if not args or args[0] in ("-h", "--help"):
            print(_usage(name, target))
            return
        command = args.pop(0)
        if command not in target:
            _fail(f"unknown command {command}", _usage(name, target))
        target, name = target[command], f"{name} {command}"
    if isinstance(target, Command):
        target = getattr(import_module(target.module), target.function)
    if not callable(target):
        print(target)
    elif "-h" in args or "--help" in args:
        print(_usage(name, target))
    else:
        _print_result(_call(name, target, args))
