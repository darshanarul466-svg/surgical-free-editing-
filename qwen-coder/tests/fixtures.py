"""Small offline problem sets in the real MBPP and HumanEval formats, for tests with no download."""
from coderlab.data import HUMANEVAL_STOPS, MBPP_STOPS, Problem, humaneval_problem, mbpp_problem

REAL_MBPP = [
    {"task_id": 602, "text": "Write a python function to find the first repeated character in a given string.",
     "code": "def first_repeated_char(str1):\r\n  for index,c in enumerate(str1):\r\n    if str1[:index+1].count(c) > 1:\r\n      return c \r\n  return \"None\"",
     "test_list": ['assert first_repeated_char("abcabc") == "a"', 'assert first_repeated_char("abc") == "None"',
                   'assert first_repeated_char("123123") == "1"'], "test_setup_code": ""},
    {"task_id": 604, "text": "Write a function to reverse words in a given string.",
     "code": "def reverse_words(s):\r\n        return ' '.join(reversed(s.split()))",
     "test_list": ['assert reverse_words("python program")==("program python")',
                   'assert reverse_words("java language")==("language java")',
                   'assert reverse_words("indian man")==("man indian")'], "test_setup_code": ""},
    {"task_id": 606, "text": "Write a function to convert degrees to radians.",
     "code": "import math\r\ndef radian_degree(degree):\r\n radian = degree*(math.pi/180)\r\n return radian",
     "test_list": ["assert radian_degree(90)==1.5707963267948966", "assert radian_degree(60)==1.0471975511965976",
                   "assert radian_degree(120)==2.0943951023931953"], "test_setup_code": ""},
]

REAL_HUMANEVAL = [
    {"task_id": "HumanEval/2",
     "prompt": '\n\ndef truncate_number(number: float) -> float:\n    """ Given a positive floating point number, it can be decomposed into\n    and integer part (largest integer smaller than given number) and decimals\n    (leftover part always smaller than 1).\n\n    Return the decimal part of the number.\n    >>> truncate_number(3.5)\n    0.5\n    """\n',
     "canonical_solution": "    return number % 1.0\n",
     "test": "\n\nMETADATA = {\n    'author': 'jt',\n    'dataset': 'test'\n}\n\n\ndef check(candidate):\n    assert candidate(3.5) == 0.5\n    assert abs(candidate(1.33) - 0.33) < 1e-6\n    assert abs(candidate(123.456) - 0.456) < 1e-6\n",
     "entry_point": "truncate_number"},
]


def synthetic(start, n, kind="mbpp"):
    out = []
    for i in range(start, start + n):
        k = i % 17 + 1
        if kind == "mbpp":
            row = {"task_id": i, "text": f"Write a function to add {k} to a number{' in a string' if i % 3 == 0 else ''}.",
                   "code": f"def add_{i}(x):\n    return x + {k}",
                   "test_list": [f"assert add_{i}(1) == {1 + k}", f"assert add_{i}(-{k}) == 0"], "test_setup_code": ""}
            out.append(mbpp_problem(row))
        else:
            row = {"task_id": f"HumanEval/{i}", "prompt": f'def times_{i}(x: int) -> int:\n    """Return x times {k}."""\n',
                   "canonical_solution": f"    return x * {k}\n",
                   "test": f"def check(candidate):\n    assert candidate(2) == {2 * k}\n", "entry_point": f"times_{i}"}
            out.append(humaneval_problem(row))
    return out


def small_sets():
    return {
        "train": [mbpp_problem(r) for r in REAL_MBPP] + synthetic(1000, 57),
        "heldout": synthetic(2000, 30),
        "judge": synthetic(3000, 40),
        "humaneval": [humaneval_problem(r) for r in REAL_HUMANEVAL] + synthetic(3, 19, "humaneval"),
    }


def small_pool(n=60):
    """A stand-in for the KodCode pool: synthetic problems in both prompt shapes, never in a scored set."""
    out = []
    for i in range(n):
        k = i % 9 + 2
        if i % 2:
            out.append(Problem(pid=f"kodcode/s{i}", prompt=f'def mul_{i}(x):\n    """\n    Multiply x by {k}.\n    """\n',
                               tests=f"assert mul_{i}(3) == {3 * k}\n", stops=HUMANEVAL_STOPS,
                               reference=f"    return x * {k}\n", text=f"Multiply x by {k}."))
        else:
            out.append(Problem(pid=f"kodcode/s{i}", prompt=f'"""\nWrite a function sub_{i} that subtracts {k}.\n"""\n',
                               tests=f"assert sub_{i}(10) == {10 - k}\n", stops=MBPP_STOPS,
                               reference=f"def sub_{i}(x):\n    return x - {k}\n", text=f"subtract {k}"))
    return out
