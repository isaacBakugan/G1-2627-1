from types import SimpleNamespace
from simcity import *


def make_zone(kind, row, col, level=0, decreased=False):
    return SimpleNamespace(
        kind=kind,
        row=row,
        col=col,
        level=level,
        decreased=decreased
    )


r = make_zone("r", 0, 4, 16, True)
c = make_zone("c", 0, 0, 9)
i = make_zone("i", 5, 0, 16)

zones = [r, c, i]
artery = {(0, 3)}
traffic = compute_traffic(zones, artery)

assert commercial_votes(c, zones, artery, traffic, artery) == (3, 4)
assert industrial_votes(i, zones, artery) == (2, 2)

assert next_level(10, 3, 2) == 11
assert next_level(10, 2, 4) == 9
assert next_level(10, 2, 2) == 10
assert next_level(27, 3, 0) == 27
assert next_level(0, 0, 2) == 0

new_traffic, decreased = advance_tick(zones, artery, artery)

assert r.level == 17
assert c.level == 8
assert i.level == 16
assert c.decreased
assert (0, 3) in decreased

r = make_zone("r", 0, 0)
c = make_zone("c", 0, 4)

advance_tick([c, r], set(), set())

assert r.level == 0
assert c.level == 1

assert zone_cell_text(make_zone("r", 0, 0, 2), 0, 0) == "RRr"

assert artery_cell_text("h", 3.73) == "333"
assert artery_cell_text("v", 6.83) == "|6|"
assert artery_cell_text("hv", 3) == ":3:"
assert artery_cell_text("h", 10) == "###"
assert artery_cell_text("h", 1.73) == "==="

print("Todas las pruebas fueron superadas.")