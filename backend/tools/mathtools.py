import ast
import math
import operator

from langchain_core.tools import tool

# ---------- safe calculator ----------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords):
        return math.sqrt(_eval(node.args[0]))
    raise ValueError("unsupported")


def evaluate(expression: str):
    expression = expression.strip()
    if not expression or len(expression) > 100:
        raise ValueError("bad length")
    return _eval(ast.parse(expression, mode="eval"))


def fmt(x) -> str:
    """A number as it should be spoken."""
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    if isinstance(x, int):
        return f"{x:,}"
    if x != 0 and abs(x) < 0.01:
        return f"{x:.4g}"
    s = f"{x:,.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


@tool
async def calculate(expression: str, label: str = "") -> str:
    """Do arithmetic. expression uses + - * / % ** and sqrt(), for example
    '15/100*2400' or 'sqrt(144)'. label is the spoken form, for example
    '15 percent of 2400'."""
    try:
        result = evaluate(expression)
    except ZeroDivisionError:
        return "I can't divide by zero."
    except (ValueError, SyntaxError, OverflowError, TypeError):
        return "I couldn't work that out."
    if isinstance(result, complex) or result != result:
        return "I couldn't work that out."
    if label.strip():
        return f"{label.strip()} is {fmt(result)}."
    return f"The answer is {fmt(result)}."


# ---------- unit conversion ----------
_UNITS = {}    # alias -> (category, factor to the base unit, singular, plural)


def _add(category, factor, singular, plural, *aliases):
    for a in (singular, plural, *aliases):
        _UNITS[a] = (category, factor, singular, plural)


# length (base: metre)
_add("length", 0.001, "millimetre", "millimetres", "mm", "millimeter", "millimeters")
_add("length", 0.01, "centimetre", "centimetres", "cm", "centimeter", "centimeters")
_add("length", 1, "metre", "metres", "m", "meter", "meters")
_add("length", 1000, "kilometre", "kilometres", "km", "kilometer", "kilometers", "kms")
_add("length", 0.0254, "inch", "inches", "in")
_add("length", 0.3048, "foot", "feet", "ft")
_add("length", 0.9144, "yard", "yards", "yd")
_add("length", 1609.344, "mile", "miles", "mi")
# mass (base: kilogram)
_add("mass", 0.001, "gram", "grams", "g")
_add("mass", 1, "kilogram", "kilograms", "kg", "kilo", "kilos")
_add("mass", 1000, "tonne", "tonnes", "ton", "tons", "metric ton")
_add("mass", 0.028349523125, "ounce", "ounces", "oz")
_add("mass", 0.45359237, "pound", "pounds", "lb", "lbs")
# volume (base: litre)
_add("volume", 0.001, "millilitre", "millilitres", "ml", "milliliter", "milliliters")
_add("volume", 1, "litre", "litres", "l", "liter", "liters")
_add("volume", 3.785411784, "gallon", "gallons", "gal")
_add("volume", 0.4731764730, "pint", "pints")
_add("volume", 0.2365882365, "cup", "cups")
# speed (base: metre per second)
_add("speed", 1 / 3.6, "kilometre per hour", "kilometres per hour", "kmh", "kph", "kmph",
     "km per hour", "kilometer per hour", "kilometers per hour")
_add("speed", 0.44704, "mile per hour", "miles per hour", "mph")
_add("speed", 1, "metre per second", "metres per second", "mps",
     "meter per second", "meters per second")
_add("speed", 0.514444, "knot", "knots")
# time (base: second)
_add("time", 1, "second", "seconds", "sec", "secs")
_add("time", 60, "minute", "minutes", "min", "mins")
_add("time", 3600, "hour", "hours", "hr", "hrs")
_add("time", 86400, "day", "days")
_add("time", 604800, "week", "weeks")
# data (base: byte)
_add("data", 1, "byte", "bytes")
_add("data", 1024, "kilobyte", "kilobytes", "kb")
_add("data", 1024 ** 2, "megabyte", "megabytes", "mb")
_add("data", 1024 ** 3, "gigabyte", "gigabytes", "gb")
_add("data", 1024 ** 4, "terabyte", "terabytes", "tb")
# temperature is handled separately (it is not a simple factor)
_TEMPS = {}
for _names, _key in (
        (("c", "celsius", "centigrade"), "c"),
        (("f", "fahrenheit"), "f"),
        (("k", "kelvin"), "k")):
    for _n in _names:
        _TEMPS[_n] = _key
_TEMP_NAME = {"c": "degree Celsius", "f": "degree Fahrenheit", "k": "kelvin"}
_TEMP_PLURAL = {"c": "degrees Celsius", "f": "degrees Fahrenheit", "k": "kelvin"}


def _norm_unit(u: str) -> str:
    u = u.lower().strip().rstrip(".")
    u = u.replace("degrees ", "").replace("degree ", "").replace("°", "")
    return " ".join(u.split())


def _to_celsius(v, key):
    return v if key == "c" else (v - 32) * 5 / 9 if key == "f" else v - 273.15


def _from_celsius(v, key):
    return v if key == "c" else v * 9 / 5 + 32 if key == "f" else v + 273.15


def convert(value: float, from_unit: str, to_unit: str) -> str:
    a, b = _norm_unit(from_unit), _norm_unit(to_unit)
    if a in _TEMPS and b in _TEMPS:
        ka, kb = _TEMPS[a], _TEMPS[b]
        result = _from_celsius(_to_celsius(value, ka), kb)
        names_a = _TEMP_NAME[ka] if value == 1 else _TEMP_PLURAL[ka]
        names_b = _TEMP_NAME[kb] if round(result, 2) == 1 else _TEMP_PLURAL[kb]
        return f"{fmt(value)} {names_a} is {fmt(result)} {names_b}."
    ua, ub = _UNITS.get(a), _UNITS.get(b)
    if not ua:
        return f"I don't know the unit {from_unit}."
    if not ub:
        return f"I don't know the unit {to_unit}."
    if ua[0] != ub[0]:
        return f"I can't convert {ua[3]} to {ub[3]}."
    result = value * ua[1] / ub[1]
    name_a = ua[2] if value == 1 else ua[3]
    name_b = ub[2] if round(result, 2) == 1 else ub[3]
    return f"{fmt(value)} {name_a} is {fmt(result)} {name_b}."


@tool
async def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units of length, mass, volume, speed, time, data size
    or temperature, for example 5 kilometres to miles."""
    try:
        return convert(float(value), from_unit, to_unit)
    except (ValueError, OverflowError):
        return "I couldn't convert that."