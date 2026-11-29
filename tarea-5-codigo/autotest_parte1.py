# Self-check for PART 1 of the SimCity skeleton.
#
# Run it from this folder:
#     python autotest_parte1.py                 (tests simcity_esqueleto.py)
#     python autotest_parte1.py otro_modulo     (tests another module name)
#
# It runs every check, tells you which ones fail and why, and never stops at
# the first failure, so you can run it while the skeleton is half finished.

import importlib
import sys

name = sys.argv[1] if len(sys.argv) > 1 else "simcity_esqueleto"
m = importlib.import_module(name)

results = []


def check(label, func):
    try:
        ok, detail = func()
    except Exception as exc:  # a "pass" skeleton returns None -> shows up here
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    results.append(ok)
    print(("  OK   " if ok else "  FAIL ") + label + ("" if ok else f"   -> {detail}"))


def expect_error(func):
    """True if `func` raises an exception whose message starts with 'Error'."""
    try:
        func()
    except Exception as exc:
        text = str(exc)
        return text.startswith("Error"), f"message was {text!r}"
    return False, "no error was raised"


def lines(city):
    return [l.rstrip() for l in city.render().split("\n")]


def row_text(label, cells_before, body):
    """Expected line: row label (2 chars) + blank cells + body."""
    return (f"{label:>2}" + " " * (3 * cells_before) + body).rstrip()


print("STEP 1 - column labels")
for idx, lab in ((0, "A"), (7, "H"), (25, "Z"), (26, "AA"), (27, "AB"), (28, "AC")):
    check(f"col_label({idx}) == {lab!r}", lambda i=idx, l=lab: (m.col_label(i) == l, m.col_label(i)))
for text, idx in (("a", 0), ("Z", 25), ("aa", 26), ("AC", 28), ("ac", 28)):
    check(f"parse_col({text!r}) == {idx}", lambda t=text, i=idx: (m.parse_col(t) == i, m.parse_col(t)))
for text in ("AD", "7", "", "ABC"):
    check(f"parse_col({text!r}) is None", lambda t=text: (m.parse_col(t) is None, m.parse_col(t)))

print("STEP 2 - parse_cell")
check("parse_cell(['c', '4']) == (3, 2, 2)", lambda: (m.parse_cell(["c", "4"]) == (3, 2, 2), m.parse_cell(["c", "4"])))
check("parse_cell(['C4', 'x']) == (3, 2, 1)", lambda: (m.parse_cell(["C4", "x"]) == (3, 2, 1), m.parse_cell(["C4", "x"])))
check("parse_cell(['ac', '15']) == (14, 28, 2)", lambda: (m.parse_cell(["ac", "15"]) == (14, 28, 2), m.parse_cell(["ac", "15"])))
check("parse_cell(['c', '16']) -> Error", lambda: expect_error(lambda: m.parse_cell(["c", "16"])))
check("parse_cell(['c', '0']) -> Error", lambda: expect_error(lambda: m.parse_cell(["c", "0"])))
check("parse_cell(['zz', '4']) -> Error", lambda: expect_error(lambda: m.parse_cell(["zz", "4"])))
check("parse_cell([]) -> Error", lambda: expect_error(lambda: m.parse_cell([])))
check("parse_cell(['hola']) -> Error", lambda: expect_error(lambda: m.parse_cell(["hola"])))

print("STEP 3/4 - blank grid")
def blank():
    out = lines(m.City())
    ok = len(out) == 16 and out[0].split()[0] == "A" and out[0].split()[-1] == "AC"
    return ok and out[15] == "15" and out[1] == " 1", f"{len(out)} lines; first = {out[0]!r}"
check("16 lines, header A..AC, rows 1..15", blank)

def header_columns():
    h = lines(m.City())[0]
    # the letter of column C must sit above the middle of the cell C (index 2 + 2*3 + 1)
    return h[LABEL + 2 * 3 + 1] == "C", repr(h[:14])
LABEL = 2
check("header: 'C' is centred over cell C", header_columns)

print("STEP 3/4 - zones")
def zone_c4():
    c = m.City(); c.add_zone("r", 3, 2); out = lines(c)
    want = row_text("4", 2, "rrrrrrrrr")
    return out[4] == want and out[5] == row_text("5", 2, "rrrrrrrrr") and out[6] == row_text("6", 2, "rrrrrrrrr") and out[7] == " 7", f"row 4 = {out[4]!r}"
check("zone r at C4 covers C4:E6 (3 rows of 'rrrrrrrrr')", zone_c4)

def zone_kinds():
    c = m.City(); c.add_zone("c", 0, 0); c.add_zone("i", 0, 3)
    out = lines(c)
    return out[1] == row_text("1", 0, "ccccccccciiiiiiiii"), f"row 1 = {out[1]!r}"
check("zones c at A1 and i at D1 side by side", zone_kinds)

def zone_occupied():
    c = m.City(); c.add_zone("r", 3, 2)
    before = c.render()
    ok, d = expect_error(lambda: c.add_zone("c", 4, 3))
    return ok and c.render() == before, d + ("" if c.render() == before else "; the grid changed!")
check("overlapping zone -> Error and the grid does not change", zone_occupied)

def zone_edges():
    c = m.City(); c.add_zone("r", 12, 26)          # AA13: fits exactly
    ok1 = lines(c)[15] == row_text("15", 26, "rrrrrrrrr")
    ok2 = expect_error(lambda: m.City().add_zone("r", 13, 0))[0]    # rows 14..16 -> no
    ok3 = expect_error(lambda: m.City().add_zone("r", 0, 27))[0]    # AB1 -> AB..AD no
    return ok1 and ok2 and ok3, f"fits AA13={ok1}, row14 error={ok2}, AB error={ok3}"
check("zone at AA13 fits; at A14 and AB1 it does not", zone_edges)

print("STEP 3/4 - arteries")
def art_h():
    c = m.City(); c.add_artery(6, 2, "p")
    return lines(c)[7] == row_text("7", 2, "=" * 42), f"row 7 = {lines(c)[7]!r}"
check("'a c 7 p' draws 14 cells of '===' from C7 to P7", art_h)

def art_v():
    c = m.City(); c.add_artery(3, 5, "9")
    out = lines(c)
    ok = all(out[r] == row_text(str(r), 5, "| |") for r in range(4, 10)) and out[3] == " 3" and out[10] == "10"
    return ok, f"row 4 = {out[4]!r}"
check("'a F 4 9' draws '| |' in F4..F9", art_v)

def art_cross():
    c = m.City(); c.add_artery(6, 2, "p"); c.add_artery(3, 5, "9")
    out = lines(c)
    want = row_text("7", 2, "===" * 3 + ":+:" + "===" * 10)
    return out[7] == want, f"row 7 = {out[7]!r}"
check("crossing: cell F7 is ':+:'", art_cross)

def art_overlap():
    c = m.City(); c.add_artery(6, 2, "p"); before = c.render()
    ok, d = expect_error(lambda: c.add_artery(6, 5, "h"))
    return ok and c.render() == before, d
check("second horizontal artery on the same cells -> Error", art_overlap)

def art_over_zone():
    c = m.City(); c.add_zone("r", 3, 2); before = c.render()
    ok, d = expect_error(lambda: c.add_artery(4, 0, "h"))
    return ok and c.render() == before, d
check("artery over a zone -> Error and no change", art_over_zone)

def zone_over_art():
    c = m.City(); c.add_artery(6, 2, "p"); before = c.render()
    ok, d = expect_error(lambda: c.add_zone("r", 5, 6))   # G6 covers G6:I8 -> touches G7
    return ok and c.render() == before, d
check("zone over an artery (G6 over G7) -> Error and no change", zone_over_art)

def art_outside():
    c = m.City(); before = c.render()
    ok, d = expect_error(lambda: c.add_artery(0, 0, "AD"))
    ok2, d2 = expect_error(lambda: c.add_artery(0, 0, "16"))
    return ok and ok2 and c.render() == before, d + " / " + d2
check("artery that leaves the grid ('a a 1 ad', 'a a 1 16') -> Error", art_outside)

print("STEP 5 - run_command")
def cmd_basic():
    c = m.City()
    r1 = m.run_command(c, "r c 4"); r2 = m.run_command(c, "A F 4 9")
    return bool(r1) and bool(r2) and len(c.zones) == 1 and (3, 5) in c.artery, "zone or artery missing"
check("run_command('r c 4') and run_command('A F 4 9') work", cmd_basic)
check("run_command('r c 4') twice -> Error", lambda: (lambda c: (m.run_command(c, "r c 4"), expect_error(lambda: m.run_command(c, "r c 4")))[1])(m.City()))
check("run_command('xyz') -> Error", lambda: expect_error(lambda: m.run_command(m.City(), "xyz")))
check("run_command('r') -> Error", lambda: expect_error(lambda: m.run_command(m.City(), "r")))
check("run_command('r c 4 5') -> Error", lambda: expect_error(lambda: m.run_command(m.City(), "r c 4 5")))

print()
print(f"{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
