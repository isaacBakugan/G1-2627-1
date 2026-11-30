# Part 3 (Giselle): artery traffic and residential zone votes.
#
# Local draft, NOT the deliverable: once simcity.py with parts 1 and 2 is in
# the repo, these functions get pasted into it and adapted to its City class.
#
# Data this code expects (adjust the names to the real City when merging):
#   zones  : iterable of objects with .kind ("r", "c", "i"), .row, .col
#            (top-left cell, 0-based), .level (0..27) and .decreased (bool,
#            True if the zone went down one level in the previous tick).
#   artery : any container of (row, col) cells that are artery cells
#            (set, or dict keyed by (row, col)).
#
# Decisions applied here (from plan.txt, section 3):
#   D1  "within 10 cells": Chebyshev distance max(|drow|, |dcol|) measured
#       between zone centres; exactly 10 counts. A zone never counts itself.
#   D3  Traffic of an artery cell = sum of sqrt(level) of the zones it touches
#       (up/down/left/right, each zone once). A cell that touches no zone takes
#       the average of the direct traffic of its neighbouring artery cells
#       (one pass, no chains): this reproduces Figure 5, F7 = (6+4+2+0)/4 = 3.
#       Example asked in the plan: a zone of level 16 on one side and a zone of
#       level 9 on the other -> 4 + 3 = 7.
#   Rules use the real traffic value (e.g. 5.2 > 5), never the truncated digit.

import math

ZONE_SIZE = 3
NEAR_DISTANCE = 10
HEAVY_TRAFFIC = 5
INDUSTRIAL_LIMIT = 18      # residential grows with industry below this level
INDUSTRIAL_CROWD = 10      # from the 11th nearby industrial zone, it shrinks
SHRINK_WEIGHT = 2          # every shrink vote counts double

NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def zone_cells(zone):
    """All (row, col) cells covered by a 3x3 zone."""
    return {(zone.row + dr, zone.col + dc)
            for dr in range(ZONE_SIZE) for dc in range(ZONE_SIZE)}


def zone_centre(zone):
    return zone.row + ZONE_SIZE // 2, zone.col + ZONE_SIZE // 2


def zone_distance(a, b):
    """Chebyshev distance between the centres of two zones (decision D1)."""
    (ra, ca), (rb, cb) = zone_centre(a), zone_centre(b)
    return max(abs(ra - rb), abs(ca - cb))


def nearby_zones(zone, zones, kind):
    """Other zones of `kind` at NEAR_DISTANCE cells or less."""
    return [z for z in zones
            if z is not zone and z.kind == kind
            and zone_distance(zone, z) <= NEAR_DISTANCE]


def adjacent_artery_cells(zone, artery):
    """Artery cells right next to the zone (no diagonals), each counted once."""
    cells = zone_cells(zone)
    found = set()
    for r, c in cells:
        for dr, dc in NEIGHBOURS:
            cell = (r + dr, c + dc)
            if cell not in cells and cell in artery:
                found.add(cell)
    return found


def compute_traffic(zones, artery):
    """Traffic of every artery cell -> {(row, col): float} (decision D3)."""
    owner = {}
    for zone in zones:
        for cell in zone_cells(zone):
            owner[cell] = zone

    direct = {}
    touches_zone = set()
    for r, c in artery:
        touched = []
        for dr, dc in NEIGHBOURS:
            zone = owner.get((r + dr, c + dc))
            if zone is not None and all(zone is not t for t in touched):
                touched.append(zone)
        direct[(r, c)] = sum(math.sqrt(z.level) for z in touched)
        if touched:
            touches_zone.add((r, c))

    traffic = {}
    for r, c in artery:
        if (r, c) in touches_zone:
            traffic[(r, c)] = direct[(r, c)]
            continue
        around = [direct[(r + dr, c + dc)] for dr, dc in NEIGHBOURS
                  if (r + dr, c + dc) in direct]
        traffic[(r, c)] = sum(around) / len(around) if around else 0.0
    return traffic


def residential_votes(zone, zones, artery, traffic):
    """(grow, shrink) votes of a residential zone; shrink already weighted x2.

    Grow (1 each):
      - each adjacent artery cell
      - each industrial zone within 10 cells below level 18
      - each commercial zone within 10 cells with level > sqrt(own level)
    Shrink (2 each):
      - each adjacent artery cell with traffic > 5
      - each industrial zone within 10 cells from the 11th on
      - each commercial zone within 10 cells that decreased last tick
    """
    roads = adjacent_artery_cells(zone, artery)
    industry = nearby_zones(zone, zones, "i")
    commerce = nearby_zones(zone, zones, "c")
    own_root = math.sqrt(zone.level)

    grow = len(roads)
    grow += sum(1 for z in industry if z.level < INDUSTRIAL_LIMIT)
    grow += sum(1 for z in commerce if z.level > own_root)

    shrink_items = sum(1 for cell in roads if traffic.get(cell, 0) > HEAVY_TRAFFIC)
    shrink_items += max(0, len(industry) - INDUSTRIAL_CROWD)
    shrink_items += sum(1 for z in commerce if z.decreased)

    return grow, shrink_items * SHRINK_WEIGHT
