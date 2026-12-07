"""Test generated functions in a bounded interpreter for a small subset of Python."""

import ast
from copy import deepcopy
import operator


class Unsupported(ValueError):
    pass


class Returned(Exception):
    def __init__(self, value):
        self.value = value


BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
}
COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}
BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "int": int,
    "len": len, "list": list, "max": max, "min": min, "reversed": reversed,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
}
METHODS = {
    str: {"upper", "lower", "strip", "split", "join", "replace", "count", "startswith", "endswith"},
    list: {"count"},
    dict: {"get", "values", "keys"},
}
MAX_SIZE = 2048
MAX_INT = 10 ** 12


def bounded(value, depth=0, budget=None):
    if budget is None:
        budget = [4096]
    budget[0] -= 1
    if budget[0] < 0:
        raise Unsupported("value size")
    if type(value) is int and abs(value) > MAX_INT:
        raise Unsupported("integer limit")
    if type(value) in (str, list, tuple, dict) and len(value) > MAX_SIZE:
        raise Unsupported("container limit")
    if type(value) in (list, tuple, dict):
        if depth >= 3:
            raise Unsupported("container depth")
        for item in (value.values() if type(value) is dict else value):
            bounded(item, depth + 1, budget)
    return value


def binary(op, a, b):
    numeric = type(a) in (int, float, bool) and type(b) in (int, float, bool)
    if not numeric and not isinstance(op, (ast.Add, ast.Mult)):
        raise Unsupported("non-numeric operation")
    if isinstance(op, ast.Pow) and (type(a) is not int or type(b) is not int or not 0 <= b <= 8):
        raise Unsupported("exponent limit")
    if isinstance(op, ast.Mult):
        for value, count in ((a, b), (b, a)):
            if type(value) in (str, list, tuple) and type(count) is int and len(value) * count > MAX_SIZE:
                raise Unsupported("repetition limit")
    operation = BINARY.get(type(op))
    if operation is None:
        raise Unsupported(type(op).__name__)
    return bounded(operation(a, b))


class Interpreter:
    def __init__(self):
        self.remaining = 4000

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise Unsupported("operation limit")

    def call(self, fn, args, env):
        if isinstance(fn, ast.Name):
            name = fn.id
            if name in env:
                raise Unsupported("shadowed built-in")
            if name == "range":
                items = range(*args)
                if len(items) > MAX_SIZE:
                    raise Unsupported("range limit")
                return list(items)
            operation = BUILTINS.get(name)
            if operation is not None:
                if name == "str" and any(type(arg) not in (int, float, bool, str, type(None))
                                         for arg in args):
                    raise Unsupported("str argument")
                return bounded(operation(*args))
        if isinstance(fn, ast.Attribute):
            name = fn.attr
            if (isinstance(fn.value, ast.Name) and fn.value.id == "dict"
                    and name == "fromkeys" and "dict" not in env):
                return bounded(dict.fromkeys(*args))
            value = self.expression(fn.value, env)
            if name in METHODS.get(type(value), ()):
                if type(value) is str and name == "join":
                    if len(args) != 1 or type(args[0]) not in (list, tuple, str):
                        raise Unsupported("join arguments")
                    if sum(len(item) + len(value) for item in args[0]) > MAX_SIZE:
                        raise Unsupported("join limit")
                if type(value) is str and name == "replace" and len(args) >= 2:
                    if (len(value) + 1) * (len(args[1]) + 1) > MAX_SIZE * 4:
                        raise Unsupported("replace limit")
                result = getattr(value, name)(*args)
                bounded(value)
                return bounded(result)
        raise Unsupported("call")

    def expression(self, node, env):
        self.tick()
        match node:
            case ast.Constant(value=value) if type(value) in (int, float, str, bool, type(None)):
                return bounded(value)
            case ast.Name(id=name):
                return env[name]
            case ast.BinOp(left=left, op=op, right=right):
                return binary(op, self.expression(left, env), self.expression(right, env))
            case ast.UnaryOp(op=op, operand=operand):
                unary = {ast.Not: operator.not_, ast.UAdd: operator.pos, ast.USub: operator.neg}
                if type(op) in unary:
                    return bounded(unary[type(op)](self.expression(operand, env)))
            case ast.BoolOp(op=op, values=values):
                for item in values:
                    value = self.expression(item, env)
                    if (isinstance(op, ast.And) and not value) or (isinstance(op, ast.Or) and value):
                        return value
                return value
            case ast.Compare(left=left, ops=ops, comparators=rights):
                value = self.expression(left, env)
                for op, right in zip(ops, rights):
                    other = self.expression(right, env)
                    if type(op) not in COMPARE:
                        raise Unsupported("comparison")
                    if not COMPARE[type(op)](value, other):
                        return False
                    value = other
                return True
            case ast.IfExp(test=test, body=body, orelse=otherwise):
                return self.expression(body if self.expression(test, env) else otherwise, env)
            case ast.List(elts=elts):
                return bounded([self.expression(item, env) for item in elts])
            case ast.Tuple(elts=elts):
                return bounded(tuple(self.expression(item, env) for item in elts))
            case ast.Dict(keys=keys, values=values):
                return bounded({self.expression(key, env): self.expression(value, env)
                                for key, value in zip(keys, values)})
            case ast.Subscript(value=value, slice=index):
                return self.expression(value, env)[self.expression(index, env)]
            case ast.Slice(lower=lower, upper=upper, step=step):
                return slice(*(self.expression(part, env) if part is not None else None
                               for part in (lower, upper, step)))
            case ast.Call(func=fn, args=args, keywords=[]):
                return self.call(fn, [self.expression(arg, env) for arg in args], env)
            case ast.ListComp(elt=elt, generators=[gen]) | ast.GeneratorExp(elt=elt, generators=[gen]):
                if gen.is_async or not isinstance(gen.target, ast.Name):
                    raise Unsupported("comprehension")
                source = iter(self.expression(gen.iter, env))

                def values():
                    for value in source:
                        self.tick()
                        scope = {**env, gen.target.id: value}
                        if all(self.expression(test, scope) for test in gen.ifs):
                            yield self.expression(elt, scope)

                return bounded(list(values())) if isinstance(node, ast.ListComp) else values()
        raise Unsupported(type(node).__name__)

    def statements(self, nodes, env):
        for node in nodes:
            self.tick()
            match node:
                case ast.Return(value=value):
                    raise Returned(self.expression(value, env) if value is not None else None)
                case ast.If(test=test, body=body, orelse=otherwise):
                    self.statements(body if self.expression(test, env) else otherwise, env)
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    env[name] = self.expression(value, env)
                case ast.AugAssign(target=ast.Name(id=name), op=op, value=value):
                    if type(env[name]) in (list, dict):
                        raise Unsupported("in-place mutation")
                    env[name] = binary(op, env[name], self.expression(value, env))
                case ast.For(target=ast.Name(id=name), iter=items, body=body, orelse=[]):
                    for value in self.expression(items, env):
                        self.tick()
                        env[name] = value
                        self.statements(body, env)
                case ast.Expr(value=value):
                    self.expression(value, env)
                case ast.Pass():
                    continue
                case _:
                    raise Unsupported(type(node).__name__)


def function_from(code, row):
    if not code or len(code) > 16000:
        raise Unsupported("empty or oversized answer")
    tree = ast.parse(code)
    compile(tree, "<candidate>", "exec")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise Unsupported("expected one function")
    fn = tree.body[0]
    if len(list(ast.walk(fn))) > 350:
        raise Unsupported("AST size")
    args = fn.args
    if (fn.decorator_list or args.vararg or args.kwarg or args.kwonlyargs or args.defaults
            or args.posonlyargs or fn.returns or any(arg.annotation for arg in args.args)):
        raise Unsupported("function signature")
    if row["signature"] and fn.name != row["signature"].partition("(")[0]:
        raise Unsupported("function name")
    return fn


def grade(code, row):
    try:
        fn = function_from(code, row)
        names = [arg.arg for arg in fn.args.args]
        for case in row["cases"]:
            inputs = deepcopy(case["args"])
            if len(inputs) != len(names):
                return False
            env = dict(zip(names, inputs))
            try:
                Interpreter().statements(fn.body, env)
            except Returned as signal:
                value = signal.value
            else:
                value = None
            expected = case["expected"]
            if type(value) is not type(expected) or value != expected:
                return False
        return bool(row["cases"])
    except (ValueError, SyntaxError, KeyError, TypeError, ArithmeticError, IndexError,
            AttributeError, RecursionError):
        return False
