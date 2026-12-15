import ast


def get_answer(document):
    return next(
        m["content"]
        for m in document["messages"]
        if m["role"] == "assistant"
    )


def gsm8k_difficulty(document):
    answer = get_answer(document)

    return sum(
        part["type"] == "python"
        for part in answer
    )


def get_ast(document):
    answer = get_answer(document)

    code = (
        answer.replace("```python", "")
        .replace("```", "")
        .strip()
    )

    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def mbpp_difficulty(document):
    tree = get_ast(document)

    if tree is None:
        return float("inf")

    return sum(
        isinstance(node, ast.stmt)
        and not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        )
        for node in ast.walk(tree)
    )


def tinygsm_difficulty(document):
    tree = get_ast(document)

    if tree is None:
        return float("inf")

    return sum(
        isinstance(node, (ast.BinOp, ast.AugAssign))
        for node in ast.walk(tree)
    )


# Easy datasets

def gsm8k_easy(document, record):
    return gsm8k_difficulty(document) <= 2


def mbpp_easy(document, record):
    return mbpp_difficulty(document) <= 3


def tinygsm_easy(document, record):
    return tinygsm_difficulty(document) <= 2


# Moderate datasets

def gsm8k_moderate(document, record):
    return gsm8k_difficulty(document) <= 3


def mbpp_moderate(document, record):
    return mbpp_difficulty(document) <= 5


def tinygsm_moderate(document, record):
    return tinygsm_difficulty(document) <= 4
