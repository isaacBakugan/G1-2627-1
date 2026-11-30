import math

from parte3_giselle import (
    HEAVY_TRAFFIC,
    SHRINK_WEIGHT,
    nearby_zones,
    adjacent_artery_cells,
    compute_traffic,
    residential_votes
)

def commercial_votes(zone, zones, artery, traffic, traffic_decreased):

    roads = adjacent_artery_cells(zone, artery)
    residential = nearby_zones(zone, zones, "r")
    industry = nearby_zones(zone, zones, "i")
    own_root = math.sqrt(zone.level)

    grow = sum(1 for cell in roads if traffic.get(cell, 0) > HEAVY_TRAFFIC)
    grow += len(residential)
    grow += sum(1 for z in industry if z.level > own_root)

    shrink = sum(1 for cell in artery if cell in traffic_decreased)
    shrink += sum(1 for z in residential if z.decreased)
    shrink += sum(1 for z in industry if z.decreased)

    return grow, shrink * SHRINK_WEIGHT

def industrial_votes(zone, zones, artery):

    roads = adjacent_artery_cells(zone, artery)
    residential = nearby_zones(zone, zones, "r")
    commerce = nearby_zones(zone, zones, "c")
    industry = nearby_zones(zone, zones, "i")
    own_root = math.sqrt(zone.level)

    grow = len(roads)
    grow += len(residential)
    grow += sum(1 for z in commerce if z.level > own_root)

    shrink = sum(
        1 for z in residential + commerce + industry
        if z.decreased
    )

    return grow, shrink * SHRINK_WEIGHT

def next_level(level, grow, shrink):

    if grow > shrink:
        return min(27, level + 1)

    if shrink > grow:
        return max(0, level - 1)

    return level

def advance_tick(zones, artery, traffic_decreased):

    traffic = compute_traffic(zones, artery)
    new_levels = []

    for zone in zones:

        if zone.kind == "r":
            grow, shrink = residential_votes(
                zone, zones, artery, traffic
            )

        elif zone.kind == "c":
            grow, shrink = commercial_votes(
                zone, zones, artery, traffic,
                traffic_decreased
            )

        elif zone.kind == "i":
            grow, shrink = industrial_votes(
                zone, zones, artery
            )

        new_levels.append(
            next_level(zone.level, grow, shrink)
        )

    for zone, new_level in zip(zones, new_levels):
        zone.decreased = new_level < zone.level
        zone.level = new_level

    new_traffic = compute_traffic(zones, artery)

    new_traffic_decreased = {
        cell for cell in artery
        if new_traffic[cell] < traffic[cell]
    }

    return new_traffic, new_traffic_decreased


def zone_cell_text(zone, row, col):

    start = (row - zone.row) * 9 + (col - zone.col) * 3

    return "".join(
        zone.kind.upper() if start + i < zone.level
        else zone.kind.lower()
        for i in range(3)
    )
    
def artery_cell_text(directions, traffic):

    value = int(traffic)

    if value <= 1:
        symbol = None
    elif value >= 10:
        symbol = "#"
    else:
        symbol = str(value)

    if "h" in directions and "v" in directions:
        return ":" + (symbol or "+") + ":"

    if "h" in directions:
        return (symbol or "=") * 3

    return "|" + (symbol or " ") + "|"