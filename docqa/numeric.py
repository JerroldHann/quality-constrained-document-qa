import ast, re, operator, math


def safe_expression(
    expression: str, variables: dict[str, float] | None = None, bound: bool = False
) -> float:
    if not isinstance(expression, str) or len(expression) > 1000:
        raise ValueError("Invalid expression length")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 100:
        raise ValueError("Expression too complex")
    values = variables or {}
    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    constants = {
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        12,
        100,
        1000,
        1000000,
        1000000000,
        0.01,
    }
    used = set()

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if bound and node.value not in constants:
                raise ValueError("Unbound data literal; use an operand reference")
            answer = float(node.value)
        elif isinstance(node, ast.Name) and node.id in values:
            used.add(node.id)
            answer = float(values[node.id])
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            answer = binary[type(node.op)](visit(node.left), visit(node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.USub, ast.UAdd)
        ):
            answer = (-1 if isinstance(node.op, ast.USub) else 1) * visit(node.operand)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "abs"
            and len(node.args) == 1
            and not node.keywords
        ):
            answer = abs(visit(node.args[0]))
        else:
            raise ValueError("Disallowed expression operation")
        if not math.isfinite(answer) or abs(answer) > 1e20:
            raise ValueError("Non-finite or oversized result")
        return answer

    result = visit(tree.body)
    if bound and not used:
        raise ValueError("No document operand used")
    if bound and used != set(values):
        raise ValueError("Unused or disconnected operand")
    return result


STRUCTURAL = {
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    12,
    100,
    1000,
    1000000,
    1000000000,
    0.01,
}


def explicit_conversion(tree):
    return any(
        isinstance(n, ast.BinOp)
        and isinstance(n.op, (ast.Mult, ast.Div))
        and any(
            isinstance(x, ast.Constant)
            and type(x.value) in (int, float)
            and x.value in (100, 0.01)
            for x in (n.left, n.right)
        )
        for n in ast.walk(tree)
    )


def ratio_form(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if not (
                isinstance(node.right, ast.Constant) and node.right.value in STRUCTURAL
            ):
                return True
    return False


EXECUTOR_VERSION = "tatdqa-financial-program-executor-v1"


def normalize_financial_expression(value: str) -> tuple[str, bool]:
    """Normalize released TAT-style arithmetic syntax without answer access."""
    expression = value.strip().replace("−", "-").replace("[", "(").replace("]", ")")
    expression = re.sub(r"(?<=\d),(?=\d)", "", expression)
    expression = expression.replace("$", "").replace("£", "").replace("€", "")
    has_percent_literal = bool(re.search(r"\d(?:\.\d+)?%", expression))
    expression = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", expression)
    return expression, has_percent_literal


def execute_financial_program(program: str, scale: str) -> dict:
    """Execute a program and convert dimensionless ratios to percentage points.

    The frozen TAT-DQA derivations encode percent-valued operands with `%`, while
    ratio outputs commonly omit an explicit multiplication by 100 and carry
    `scale=percent`. Average divisors and other fixed structural constants are
    excluded by the existing `ratio_form` definition.
    """
    normalized, has_percent_literal = normalize_financial_expression(program)
    tree = ast.parse(normalized, mode="eval")
    answer = safe_expression(normalized)
    converted = False
    if scale == "percent" and (
        has_percent_literal or (ratio_form(tree) and not explicit_conversion(tree))
    ):
        answer *= 100
        converted = True
    return {
        "answer": answer,
        "normalized_program": normalized,
        "percent_conversion_applied": converted,
        "executor_version": EXECUTOR_VERSION,
    }
