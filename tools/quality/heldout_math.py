"""A fixed, paired math screen, separate from chat_screen's original six problems."""
import re
from math import comb
from pathlib import Path

import chat_screen
from check_serving import token_arrays
from math_diagnostic import EXTENDED, grade

INSTRUCTION = " Work step by step and be brief. End with a last line of the form ANSWER=<integer>."
# The answer keys are never included in the requests.
PROBLEMS = (
    ("bells", "Two bells ring together at noon. One rings every 18 minutes and the other every 24 minutes. "
     "How many minutes after noon will they next ring together?", 72),
    ("beads", "The ratio of red beads to blue beads in a jar is 3 to 5. Adding 16 red beads makes the two "
     "counts equal. How many blue beads are in the jar?", 40),
    ("tank", "A tank holds 11 liters at the start. Water enters at 7 liters per minute and leaves at "
     "3 liters per minute. After how many minutes will the tank contain 95 liters?", 21),
    ("tickets", "An event sold 36 tickets. Adult tickets cost 9 dollars each and child tickets cost 5 dollars "
     "each. The total revenue was 268 dollars. How many adult tickets were sold?", 22),
    ("pages", "Pages are numbered from 1 through 137 in decimal, without leading zeros. How many times "
     "is the digit 1 printed in the page numbers?", 72),
    ("digits", "How many three-digit even integers can you form using only the digits 1, 2, 3, 4, 5, 6 "
     "with no repeated digits?", 60),
    ("paths", "On a grid you move from (0,0) to (4,3), taking steps of one unit east or one unit north. "
     "How many paths avoid the point (2,1)?", 17),
    ("rectangles", "A grid consists of 3 rows and 5 columns of unit squares. How many rectangles with "
     "sides on the grid lines are not squares?", 64),
    ("paint", "A solid cube is painted on its entire outside surface and then cut into 6 by 6 by 6 identical "
     "small cubes. How many small cubes have exactly two painted faces?", 48),
    ("triangle", "A right triangle has legs of length 14 and 48. What is its perimeter?", 112),
    ("border", "A rectangular garden is 24 meters long and 17 meters wide. A path 2 meters wide runs along "
     "all four edges inside the garden. How many square meters does the path cover?", 148),
    ("train", "A train 180 meters long takes 12 seconds to pass a pole. At that constant speed, how many "
     "seconds pass from its front entering a 435 meter bridge until its rear leaves the bridge?", 41),
    ("mean", "Eight numbers have a mean of 23. Replacing one of the numbers with 49 raises the mean to 26. "
     "What number was replaced?", 25),
    ("temperature", "At sunrise the temperature was minus 6 degrees Celsius. It rose by 13 degrees, then "
     "fell by 16 degrees. What was the final temperature in degrees Celsius?", -9),
    ("multiples", "Among integers from 1 through 210 inclusive, how many are divisible by exactly one "
     "of 4 and 6?", 53),
    ("stairs", "A staircase has 9 steps. You climb either one or two steps at a time. Counting different "
     "orders separately, how many ways are there to reach the top exactly?", 55),
)


def cases():
    for name, question, want in PROBLEMS:
        yield chat_screen.case("holdout-" + name, question + INSTRUCTION, want, EXTENDED,
                               gaudium_return_tokens=True)


def run(base, alias, folder):
    chat_screen.run(base, alias, folder, requests=cases())


# Only an explicit terminal integer is eligible. Never search the work for the expected value.
INTEGER = r"(-?[0-9]+|-?[0-9]{1,3}(?:,[0-9]{3})+)"
UNITS = (r"(?:minutes?|seconds?|tickets?|adult tickets?|blue beads?|times?|numbers?|integers?|paths?|"
         r"rectangles?|cubes?|small cubes?|units?|square meters?|degrees?(?: Celsius)?|ways?)")
BOX = re.compile(r"\\boxed\{\s*" + INTEGER + r"\s*\}")
CONCLUSION = re.compile(r"(?:^|=|\b(?:is|are|equals|was|were|becomes|answer:|therefore,|thus,))\s*"
                        + INTEGER + r"(?:\s+" + UNITS + r")?$", re.I)


def conclusion(text):
    """A single final boxed integer, isolated integer, equality or explicit prose conclusion."""
    line = text.strip().removesuffix(r"\]").rstrip().split("\n")[-1]
    line = line.replace("**", "").strip().rstrip(".").rstrip()
    for marker in (r"\]", r"\)", "$$", "$"):
        line = line.removesuffix(marker).rstrip()
    if r"\boxed" in line:
        match = BOX.search(line)
        if line.count(r"\boxed") != 1 or not match or match.end() != len(line):
            return None
    else:
        match = CONCLUSION.search(line)
    return int(match[1].replace(",", "")) if match else None


def score(choice, want):
    result = grade(choice, want)
    if not result["truncated"] and result["value"] is None:
        value = conclusion(choice["message"]["content"])
        result.update(value=value, numeric=None if value is None else value == want)
    result["exact"] = result["literal_format"] and result["strict"]
    return result


def format_pairs(results):
    """Two-sided exact paired sign test on completed format-discordant pairs."""
    lost, gained, excluded = [], [], []
    for name, pair in results.items():
        a, b = pair["reference"], pair["candidate"]
        if a["truncated"] or b["truncated"]:
            excluded.append(name)
        elif a["literal_format"] != b["literal_format"]:
            (lost if a["literal_format"] else gained).append(name)
    n = len(lost) + len(gained)
    smaller = min(len(lost), len(gained))
    p = min(1., 2 * sum(comb(n, i) for i in range(smaller + 1)) / 2**n)
    return {"lost": lost, "gained": gained, "excluded": excluded, "two_sided_p": p}


def compare(alias, reference, candidate):
    if Path(reference).resolve() == Path(candidate).resolve():
        raise ValueError("use distinct reply directories")
    results = {}
    for name, fields, want in cases():
        pair = {"expected": want}
        for key, folder in (("reference", reference), ("candidate", candidate)):
            reply = chat_screen.read_reply(folder, name, fields, alias)
            ids, = token_arrays(reply)
            choice = reply["choices"][0]
            if choice["finish_reason"] == "length" and len(ids) != EXTENDED:
                raise ValueError(f"{name}: unexpected early cutoff")
            if pair.setdefault("prompt_tokens", reply["usage"]["prompt_tokens"]) != reply["usage"]["prompt_tokens"]:
                raise ValueError(f"{name}: different prompt lengths")
            pair[key] = dict(score(choice, want), tokens=len(ids))
        results[name] = pair
    return {"format_pairs": format_pairs(results), "cases": results}
