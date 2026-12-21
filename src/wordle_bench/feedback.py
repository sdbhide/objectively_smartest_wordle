"""Base three, leftmost tile most significant. Gray 0, yellow 1, green 2."""
WEIGHTS = (81, 27, 9, 3, 1)
WIN = 242


def score(guess, answer):
    """Inputs are validated five-letter corpus words."""
    code = 0
    remaining = answer
    for g, a, weight in zip(guess, answer, WEIGHTS):
        if g == a:
            code += 2 * weight
            remaining = remaining.replace(g, "", 1)
    for g, a, weight in zip(guess, answer, WEIGHTS):
        if g != a and g in remaining:
            code += weight
            remaining = remaining.replace(g, "", 1)
    return code


def decode(code):
    if not 0 <= code <= WIN:
        raise ValueError(code)
    return tuple(code // weight % 3 for weight in WEIGHTS)
