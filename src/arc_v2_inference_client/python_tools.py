"""Validated Python tool-program protocol and restricted AST interpreter.

Generated programs are never passed to exec/eval/compile. Only registered Tool
objects and a fixed expression/statement subset are exposed to the interpreter.
"""
from __future__ import annotations

import ast
import asyncio
import json
import inspect
import math
import operator
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Mapping

from .errors import ToolExecutionError
from .tools import Tool


@dataclass(frozen=True, slots=True)
class PythonToolProgram:
    source: str

    @classmethod
    def from_text(cls, text: str) -> "PythonToolProgram":
        """Extract a complete Python code block from a completed model response."""
        value = text.strip()
        if value.startswith("```"):
            first_newline = value.find("\n")
            if first_newline < 0 or not value.endswith("```"):
                raise ValueError("incomplete Python tool-program fence")
            language = value[3:first_newline].strip().casefold()
            if language not in {"python", "py"}:
                raise ValueError("expected a python fenced program")
            value = value[first_newline + 1:-3].strip()
        if not value:
            raise ValueError("tool program is empty")
        return cls(value)


@dataclass(frozen=True, slots=True)
class ToolCallAudit:
    name: str
    arguments: dict[str, Any]
    result: str | None
    success: bool
    duration_ms: float
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PythonToolExecution:
    result: Any
    calls: tuple[ToolCallAudit, ...]
    validation: dict[str, Any]
    duration_ms: float


@dataclass(frozen=True, slots=True)
class PythonAgentRunResult:
    program: PythonToolProgram
    execution: PythonToolExecution
    answer: Any


_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
_COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_, ast.IsNot: operator.is_not,
}
_SAFE_BUILTINS = {
    "len": len, "range": range, "enumerate": enumerate, "min": min,
    "max": max, "sum": sum, "sorted": sorted, "reversed": reversed,
    "abs": abs, "round": round, "str": str, "int": int, "float": float,
    "bool": bool, "list": list, "tuple": tuple, "dict": dict, "set": set,
    "zip": zip, "all": all, "any": any, "isinstance": isinstance,
    "date": date, "timedelta": timedelta, "timezone": timezone,
}
_SAFE_MODULES = {
    "math": {name: getattr(math, name) for name in (
        "ceil","floor","sqrt","log","log10","exp","sin","cos","tan","fabs",
        "factorial","isfinite","isnan","isclose"
    )},
    "json": {"dumps": json.dumps, "loads": json.loads},
    "re": {name: getattr(re, name) for name in (
        "search","match","fullmatch","sub","split","findall","escape"
    )},
    "statistics": {name: getattr(statistics, name) for name in (
        "mean","median","median_low","median_high","mode","multimode",
        "stdev","pstdev","variance","pvariance","quantiles"
    )},
    "datetime": {"date": date, "timedelta": timedelta, "timezone": timezone},
}
class _BreakLoop(Exception):
    pass


class _ContinueLoop(Exception):
    pass


_ALLOWED_METHODS = {
    "get","keys","values","items","lower","upper","strip","lstrip","rstrip",
    "split","rsplit","join","replace","startswith","endswith","count","index",
    "append","extend","isoformat","strftime","total_seconds","fromisoformat",
    "today",
}


class _Interpreter:
    def __init__(self, tools: Mapping[str, Tool], *, max_steps: int = 200,
                 max_iterations: int = 20, timeout_s: float = 10.0):
        self.tools = dict(tools)
        self.max_steps = max_steps
        self.max_iterations = max_iterations
        self.timeout_s = timeout_s
        self.steps = 0
        self.calls: list[ToolCallAudit] = []
        self.env: dict[str, Any] = dict(_SAFE_BUILTINS)
        self.env.update(_SAFE_MODULES)
        self.started = time.monotonic()

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise ToolExecutionError("Python tool program exceeded its instruction limit")
        if time.monotonic() - self.started > self.timeout_s:
            raise ToolExecutionError("Python tool program timed out")

    @staticmethod
    def _check_value(value: Any) -> Any:
        if isinstance(value, (str, bytes, int, float, bool, type(None), list, tuple, dict, set)):
            if isinstance(value, (list, tuple, set)) and len(value) > 10000:
                raise ToolExecutionError("tool result collection exceeds 10000 items")
            if isinstance(value, dict) and len(value) > 10000:
                raise ToolExecutionError("tool result mapping exceeds 10000 items")
            return value
        raise ToolExecutionError(f"unsupported value type from tool: {type(value).__name__}")

    async def _expr(self, node: ast.AST) -> Any:
        self._tick()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id == "tools" or node.id == "tool":
                return _ToolNamespace(self)
            if node.id not in self.env:
                raise ToolExecutionError(f"unknown variable: {node.id}")
            return self.env[node.id]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            values = [await self._expr(item) for item in node.elts]
            return values if isinstance(node, ast.List) else tuple(values) if isinstance(node, ast.Tuple) else set(values)
        if isinstance(node, ast.Dict):
            return {await self._expr(k): await self._expr(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = await self._expr(node.left), await self._expr(node.right)
            if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
                raise ToolExecutionError("exponent exceeds execution limit")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](await self._expr(node.operand))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                result: Any = True
                for item in node.values:
                    result = await self._expr(item)
                    if not result:
                        return result
                return result
            result = False
            for item in node.values:
                result = await self._expr(item)
                if result:
                    return result
            return result
        if isinstance(node, ast.Compare):
            left = await self._expr(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                right = await self._expr(comparator)
                if type(op) not in _COMPARE or not _COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return await self._expr(node.body if await self._expr(node.test) else node.orelse)
        if isinstance(node, ast.Subscript):
            value, index = await self._expr(node.value), await self._expr(node.slice)
            return value[index]
        if isinstance(node, ast.Slice):
            return slice(
                await self._expr(node.lower) if node.lower else None,
                await self._expr(node.upper) if node.upper else None,
                await self._expr(node.step) if node.step else None,
            )
        if isinstance(node, ast.Attribute):
            value = await self._expr(node.value)
            if isinstance(value, dict) and any(value is module for module in _SAFE_MODULES.values()):
                if node.attr in value:
                    return value[node.attr]
                raise ToolExecutionError(f"module attribute is not allowlisted: {node.attr}")
            if node.attr.startswith("_") or node.attr not in _ALLOWED_METHODS:
                raise ToolExecutionError(f"attribute access is not allowed: {node.attr}")
            if isinstance(value, dict) and node.attr in {"get","keys","values","items"}:
                return getattr(value, node.attr)
            if isinstance(value, (str,list,tuple,set,dict)) and hasattr(value,node.attr):
                return getattr(value,node.attr)
            if isinstance(value, (date,datetime,timedelta,timezone)) and node.attr in _ALLOWED_METHODS:
                return getattr(value,node.attr)
            raise ToolExecutionError(f"attribute access is not allowed: {node.attr}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in {"tools","tool"}:
                name = node.func.attr
                if name not in self.tools:
                    raise ToolExecutionError(f"tool is not registered: {name}")
                if node.args or any(item.arg is None for item in node.keywords):
                    raise ToolExecutionError("tool calls require explicit keyword arguments")
                args = {item.arg: await self._expr(item.value) for item in node.keywords}
                return await self._call_tool(name, args)
            function = await self._expr(node.func)
            safe_module_call = (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in _SAFE_MODULES
                and node.func.attr in _SAFE_MODULES[node.func.value.id]
            )
            safe_method_call = isinstance(node.func, ast.Attribute) and getattr(node.func, "attr", None) in _ALLOWED_METHODS
            if (function not in _SAFE_BUILTINS.values()
                    and not safe_module_call and not safe_method_call):
                raise ToolExecutionError("call target is not allowlisted")
            args = [await self._expr(item) for item in node.args]
            kwargs = {item.arg: await self._expr(item.value) for item in node.keywords if item.arg}
            if any(item.arg is None for item in node.keywords):
                raise ToolExecutionError("dynamic keyword expansion is not allowed")
            return function(*args, **kwargs)
        if isinstance(node, ast.JoinedStr):
            return "".join(str(await self._expr(item)) for item in node.values)
        if isinstance(node, ast.FormattedValue):
            return format(await self._expr(node.value), node.format_spec and await self._expr(node.format_spec) or "")
        raise ToolExecutionError(f"unsupported expression: {type(node).__name__}")

    async def _call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self._tick()
        started = time.perf_counter()
        try:
            spec = self.tools[name]
            payload = json.dumps(arguments, ensure_ascii=False)
            remaining = max(0.001, self.timeout_s - (time.monotonic() - self.started))
            if inspect.iscoroutinefunction(spec.function):
                result = await asyncio.wait_for(spec.aexecute(payload), timeout=remaining)
            else:
                # A blocking synchronous tool must not freeze the interpreter's
                # event loop; timeouts bound the SDK wait, not arbitrary tool side effects.
                result = await asyncio.wait_for(
                    asyncio.to_thread(spec.execute, payload), timeout=remaining
                )
            self.calls.append(ToolCallAudit(name, arguments, result, True,
                (time.perf_counter()-started)*1000))
            try:
                return json.loads(result)
            except (ValueError, TypeError):
                return result
        except Exception as exc:
            self.calls.append(ToolCallAudit(name, arguments, None, False,
                (time.perf_counter()-started)*1000, str(exc)))
            raise

    async def _stmt(self, node: ast.stmt) -> Any:
        self._tick()
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _SAFE_MODULES:
                    raise ToolExecutionError(f"import is not allowed: {alias.name}")
                self.env[alias.asname or alias.name] = _SAFE_MODULES[alias.name]
            return None
        if isinstance(node, ast.ImportFrom):
            module = _SAFE_MODULES.get(node.module or "")
            if module is None:
                raise ToolExecutionError("import is not allowlisted")
            for alias in node.names:
                if alias.name not in module:
                    raise ToolExecutionError(f"imported name is not allowlisted: {alias.name}")
                self.env[alias.asname or alias.name] = module[alias.name]
            return None
        if isinstance(node, ast.Assign):
            value = await self._expr(node.value)
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    raise ToolExecutionError("only simple variable assignment is supported")
                self.env[target.id] = self._check_value(value)
            return value
        if isinstance(node, ast.AnnAssign):
            if node.value is None or not isinstance(node.target, ast.Name):
                raise ToolExecutionError("only initialized simple annotated assignments are supported")
            value = await self._expr(node.value)
            self.env[node.target.id] = self._check_value(value)
            return value
        if isinstance(node, ast.Expr):
            return await self._expr(node.value)
        if isinstance(node, ast.If):
            branch = node.body if await self._expr(node.test) else node.orelse
            for item in branch:
                await self._stmt(item)
            return None
        if isinstance(node, ast.For):
            values = await self._expr(node.iter)
            if not isinstance(values, (list, tuple, range, set, str)):
                raise ToolExecutionError("for-loop iterable must be a bounded sequence")
            if len(values) > self.max_iterations:
                raise ToolExecutionError("for loop exceeds its iteration limit")
            if not isinstance(node.target, ast.Name):
                raise ToolExecutionError("for-loop target must be a simple variable")
            for value in values:
                self.env[node.target.id] = value
                try:
                    for item in node.body:
                        await self._stmt(item)
                except _ContinueLoop:
                    continue
                except _BreakLoop:
                    break
            return None
        if isinstance(node, (ast.Pass,)):
            return None
        if isinstance(node, ast.Break):
            raise _BreakLoop()
        if isinstance(node, ast.Continue):
            raise _ContinueLoop()
        raise ToolExecutionError(f"unsupported statement: {type(node).__name__}")

    async def run(self, source: str) -> Any:
        tree = ast.parse(source)
        result: Any = None
        for statement in tree.body:
            result = await self._stmt(statement)
        return result


class _ToolNamespace:
    def __init__(self, interpreter: _Interpreter):
        self._interpreter = interpreter

    def __getattr__(self, name: str):
        raise ToolExecutionError("tool namespace only supports direct tool calls")


class PythonToolExecutor:
    def __init__(self, client: Any, tools: Mapping[str, Tool], *, max_steps: int = 200,
                 max_iterations: int = 20, timeout_s: float = 10.0):
        if max_steps < 1 or max_iterations < 1 or timeout_s <= 0:
            raise ValueError("execution limits must be positive")
        self.client = client
        self.tools = dict(tools)
        self.max_steps = max_steps
        self.max_iterations = max_iterations
        self.timeout_s = timeout_s
        self.last_calls: tuple[ToolCallAudit, ...] = ()
        self.last_validation: dict[str, Any] | None = None

    def validate(self, program: PythonToolProgram | str) -> dict[str, Any]:
        source = program.source if isinstance(program, PythonToolProgram) else str(program)
        schemas = {name: spec.parameters for name, spec in self.tools.items()}
        result = self.client.request(
            "POST", "runtime/tool-code/validate",
            json_body={"source": source, "tools": schemas,
                       "max_iterations": self.max_iterations, "repair_missing_imports": True},
        )
        self.last_validation = result
        self.last_calls = ()
        return result

    def execute(self, program: PythonToolProgram | str, *, cancellation: Any = None) -> PythonToolExecution:
        source = program.source if isinstance(program, PythonToolProgram) else str(program)
        validation = self.validate(source)
        self.last_validation = validation
        self.last_calls = ()
        if not validation.get("valid"):
            raise ToolExecutionError(f"Runtime rejected Python tool program: {validation.get('diagnostics', [])}")
        started = time.perf_counter()
        interpreter = _Interpreter(self.tools, max_steps=self.max_steps,
            max_iterations=self.max_iterations, timeout_s=self.timeout_s)
        async def run():
            task = asyncio.create_task(interpreter.run(validation.get("source", source)))
            if cancellation is None:
                result = await task
            else:
                cancel_task = asyncio.create_task(cancellation.wait())
                done, pending = await asyncio.wait(
                    {task, cancel_task}, timeout=self.timeout_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for item in pending:
                    item.cancel()
                if cancel_task in done and cancellation.is_set():
                    task.cancel()
                    raise ToolExecutionError("Python tool program was cancelled")
                if task not in done:
                    task.cancel()
                    raise ToolExecutionError("Python tool program timed out")
                result = task.result()
            return result, tuple(interpreter.calls)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise ToolExecutionError("execute() cannot run inside an event loop; use aexecute()")
        try:
            result, calls = asyncio.run(run())
        except Exception:
            self.last_calls = tuple(interpreter.calls)
            raise
        self.last_calls = calls
        return PythonToolExecution(result, calls, validation, (time.perf_counter()-started)*1000)

    async def aexecute(self, program: PythonToolProgram | str, *, cancellation: Any = None) -> PythonToolExecution:
        source = program.source if isinstance(program, PythonToolProgram) else str(program)
        validation = await self.client.request(
            "POST", "runtime/tool-code/validate",
            json_body={"source": source,
                       "tools": {name: spec.parameters for name, spec in self.tools.items()},
                       "max_iterations": self.max_iterations, "repair_missing_imports": True},
        )
        self.last_validation = validation
        self.last_calls = ()
        if not validation.get("valid"):
            raise ToolExecutionError(f"Runtime rejected Python tool program: {validation.get('diagnostics', [])}")
        started = time.perf_counter()
        interpreter = _Interpreter(self.tools, max_steps=self.max_steps,
            max_iterations=self.max_iterations, timeout_s=self.timeout_s)
        task = asyncio.create_task(interpreter.run(validation.get("source", source)))
        try:
            if cancellation is None:
                result = await asyncio.wait_for(task, timeout=self.timeout_s)
            else:
                cancel_task = asyncio.create_task(cancellation.wait())
                done, pending = await asyncio.wait(
                    {task, cancel_task}, timeout=self.timeout_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for item in pending:
                    item.cancel()
                if cancel_task in done and cancellation.is_set():
                    task.cancel()
                    raise ToolExecutionError("Python tool program was cancelled")
                if task not in done:
                    task.cancel()
                    raise ToolExecutionError("Python tool program timed out")
                result = task.result()
        except Exception:
            self.last_calls = tuple(interpreter.calls)
            raise
        finally:
            if not task.done():
                task.cancel()
        self.last_calls = tuple(interpreter.calls)
        return PythonToolExecution(result, self.last_calls, validation,
                                   (time.perf_counter()-started)*1000)
