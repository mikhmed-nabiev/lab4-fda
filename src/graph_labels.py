"""Render typed expression nodes as compact mathematical MathText labels."""

import re
from fractions import Fraction

from src.graph import Node

# Symbols used in the physical equations. These are display aliases only:
# the original variable names, shapes and graph indices are not changed.
_SYMBOL_ALIASES = {
    "charge": "q",
    "current": "i",
    "voltage": "V",
    "stretch": r"\lambda",
    "nominal_stress": r"\sigma_{\mathrm{nom}}",
    "frequency": "f",
    "phase": r"\phi",
    "Lf": r"L_f",
}
_GREEK = {
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
    "Gamma",
    "Delta",
    "Theta",
    "Lambda",
    "Xi",
    "Pi",
    "Sigma",
    "Upsilon",
    "Phi",
    "Psi",
    "Omega",
}
_OPERATORS = {
    "add": "+",
    "subtract": "-",
    "negate": r"-(\cdot)",
    "multiply": r"\times",
    "scale": r"\times",
    "matmul": r"\times",
    "divide": r"\div",
    "power": r"(\cdot)^{(\cdot)}",
    "dot": r"\cdot",
    "outer": r"\otimes",
    "transpose": r"(\cdot)^{\top}",
    "trace": r"\mathrm{tr}",
    "determinant": r"\det",
    "assemble": r"[\cdots]",
    "sin": r"\sin",
    "cos": r"\cos",
    "exp": r"\exp",
    "log": r"\log",
    "plane_strain": r"\mathrm{diag}(\cdot,1)",
    "constitutive_derivative": r"\frac{\partial(\cdot)}{\partial(\cdot)}",
}
_FRACTIONAL_FAMILIES = {
    "grunwald_letnikov": "GL",
    "caputo": "C",
    "riemann_liouville": "RL",
}


def _symbol(name: str, bold: bool = False) -> str:
    """Format one symbol, preserving letter case and meaningful indices."""
    if name in _SYMBOL_ALIASES:
        result = _SYMBOL_ALIASES[name]
        return rf"\boldsymbol{{{result}}}" if bold else result

    base, separator, subscript = name.partition("_")
    if not separator:
        numbered = re.fullmatch(r"([A-Za-z]+)(\d+)", base)
        if numbered:
            base, subscript = numbered.groups()
    if base in _GREEK:
        result = rf"\{base}"
    elif len(base) == 1:
        result = base
    else:
        result = rf"\mathrm{{{base}}}"
    if bold:
        command = "boldsymbol" if base in _GREEK else "mathbf"
        result = rf"\{command}{{{result}}}"
    if subscript:
        indices = r"\,".join(_symbol(part) for part in subscript.split("_"))
        result += rf"_{{{indices}}}"
    return result


def _number(value: int | float | str) -> str:
    """Format exact constants, including fractions and scientific notation."""
    if value == "pi":
        return r"\pi"
    if value == "i":
        return r"\mathrm{i}"
    if isinstance(value, str):
        fraction = Fraction(value)
        if fraction.denominator == 1:
            return str(fraction.numerator)
        sign = "-" if fraction < 0 else ""
        return rf"{sign}\frac{{{abs(fraction.numerator)}}}{{{fraction.denominator}}}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    mantissa, exponent, power = str(value).lower().partition("e")
    return rf"{mantissa}\times 10^{{{int(power)}}}" if exponent else mantissa


def _math(expression: str) -> str:
    return f"${expression}$"


def format_node_label(node: Node) -> str:
    """Return a MathText label for a constant, symbol or typed operator.

    Args:
        node: A node from a validated expression DAG.

    Returns:
        A compact mathematical label, with dollar-delimited math expressions.
        The dot in an operator is an operand placeholder, not an expanded
        expression. A fractional derivative's order is supplied by port 2.

    Raises:
        ValueError: If the operator has no mathematical display notation.
    """
    if node.kind == "constant":
        return _math(_number(node.value))
    if node.kind != "operation":
        return _math(_symbol(node.name, bold=bool(node.shape)))

    operator = node.op
    attrs = node.attrs or {}
    if operator in _OPERATORS:
        return _math(_OPERATORS[operator])
    if operator == "identity":
        return _math(rf"\mathbf{{I}}_{{{attrs['dimension']}}}")
    if operator == "matrix_block":
        rows, cols = attrs["rows"], attrs["cols"]
        return _math(rf"(\cdot)_{{1:{rows},1:{cols}}}")
    if operator == "differentiate":
        axis = _symbol(attrs["axis"])
        order = attrs["order"]
        exponent = "" if order == 1 else rf"^{{{order}}}"
        return _math(rf"\partial_{{{axis}}}{exponent}")
    if operator == "fractional_differentiate":
        axis = _symbol(attrs["axis"])
        lower = _number(attrs["lower_terminal"])
        family = _FRACTIONAL_FAMILIES[attrs["family"]]
        history = attrs["history"]
        history_value = "0" if history == "zero" else _symbol(history)
        derivative = (
            rf"{{}}_{{{lower}}}D_{{{axis},\mathrm{{{family}}}}}^{{(\cdot)}}"
        )
        return _math(derivative) + "\n" + _math(rf"H={history_value}")
    if operator in {"gradient", "laplacian", "divergence", "curl"}:
        axes = ",".join(_symbol(axis) for axis in attrs["axes"])
        symbol = r"\Delta" if operator == "laplacian" else r"\nabla"
        contraction = {"divergence": r"\!\cdot", "curl": r"\!\times"}
        return _math(rf"{symbol}_{{{axes}}}{contraction.get(operator, '')}")
    raise ValueError(f"No mathematical label for operator {operator!r}")
