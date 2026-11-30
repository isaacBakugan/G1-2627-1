# Equipo (nombre del grupo): G1
# Integrantes (nombre y cédula, uno por línea):
# - Daniela Zambrano 30956881
# - Giselle Esclasans 
# - Ares Ramirez 


from dataclasses import dataclass
import math
import re
from pathlib import Path

ROWS = 15
COLS = 29
HORIZONTAL = 1
VERTICAL = 2

ZONE_SIZE = 3
NEAR_DISTANCE = 10
HEAVY_TRAFFIC = 5
INDUSTRIAL_LIMIT = 18
INDUSTRIAL_CROWD = 10
SHRINK_WEIGHT = 2

NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def zone_cells(zone):
    return {(zone.row + dr, zone.col + dc)
            for dr in range(ZONE_SIZE) for dc in range(ZONE_SIZE)}


def zone_centre(zone):
    return zone.row + ZONE_SIZE // 2, zone.col + ZONE_SIZE // 2


def zone_distance(a, b):
    (ra, ca), (rb, cb) = zone_centre(a), zone_centre(b)
    return max(abs(ra - rb), abs(ca - cb))


def nearby_zones(zone, zones, kind):
    return [z for z in zones
            if z is not zone and z.kind == kind
            and zone_distance(zone, z) <= NEAR_DISTANCE]


def adjacent_artery_cells(zone, artery):
    cells = zone_cells(zone)
    found = set()
    for r, c in cells:
        for dr, dc in NEIGHBOURS:
            cell = (r + dr, c + dc)
            if cell not in cells and cell in artery:
                found.add(cell)
    return found


def compute_traffic(zones, artery):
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
            grow, shrink = residential_votes(zone, zones, artery, traffic)
        elif zone.kind == "c":
            grow, shrink = commercial_votes(
                zone, zones, artery, traffic, traffic_decreased
            )
        elif zone.kind == "i":
            grow, shrink = industrial_votes(zone, zones, artery)

        new_levels.append(next_level(zone.level, grow, shrink))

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


@dataclass
class Zone:
    kind: str
    row: int
    col: int
    level: int = 0
    decreased: bool = False


def col_label(index):
    if not 0 <= index < COLS:
        raise ValueError('Error: columna fuera de la cuadrícula')
    return chr(65 + index) if index < 26 else 'A' + chr(65 + index - 26)


def parse_col(text):
    text = text.upper()
    return next((i for i in range(COLS) if col_label(i) == text), None)


def parse_cell(tokens):
    if not tokens:
        raise ValueError('Error: falta la celda')
    match = re.fullmatch(r'([A-Za-z]+)([0-9]+)', tokens[0])
    if match:
        column, row = match.groups()
        consumed = 1
    elif len(tokens) >= 2:
        column, row = tokens[:2]
        consumed = 2
    else:
        raise ValueError('Error: celda inválida')
    col = parse_col(column)
    if col is None or not re.fullmatch(r'[0-9]+', row):
        raise ValueError('Error: celda inválida')
    row = int(row) - 1
    if not 0 <= row < ROWS:
        raise ValueError('Error: fila fuera de la cuadrícula')
    return row, col, consumed


class City:
    def __init__(self):
        self.zones = []
        self.artery = {}
        self.traffic_decreased = set()

    def occupied_zone_cells(self):
        return {cell for zone in self.zones for cell in zone_cells(zone)}

    def add_zone(self, kind, row, col):
        kind = kind.lower()
        if kind not in ('r', 'c', 'i'):
            raise ValueError('Error: tipo de zona inválido')
        if not (0 <= row <= ROWS - ZONE_SIZE and 0 <= col <= COLS - ZONE_SIZE):
            raise ValueError('Error: la zona no cabe en la cuadrícula')
        zone = Zone(kind, row, col)
        cells = zone_cells(zone)
        if cells & self.occupied_zone_cells() or cells & self.artery.keys():
            raise ValueError('Error: celda ocupada')
        self.zones.append(zone)
        return zone

    def add_artery(self, row, col, end):
        if not (0 <= row < ROWS and 0 <= col < COLS):
            raise ValueError('Error: celda fuera de la cuadrícula')
        end = str(end)
        if re.fullmatch(r'[0-9]+', end):
            last = int(end) - 1
            if not 0 <= last < ROWS:
                raise ValueError('Error: arteria fuera de la cuadrícula')
            direction = VERTICAL
            cells = [(r, col) for r in range(min(row, last), max(row, last) + 1)]
        else:
            last = parse_col(end)
            if last is None:
                raise ValueError('Error: arteria fuera de la cuadrícula')
            direction = HORIZONTAL
            cells = [(row, c) for c in range(min(col, last), max(col, last) + 1)]
        occupied = self.occupied_zone_cells()
        if any(cell in occupied or self.artery.get(cell, 0) & direction for cell in cells):
            raise ValueError('Error: celda ocupada o arterias solapadas')
        for cell in cells:
            self.artery[cell] = self.artery.get(cell, 0) | direction

    def tick(self):
        _, self.traffic_decreased = advance_tick(
            self.zones, self.artery, self.traffic_decreased
        )

    def render(self):
        grid = [['   ' for _ in range(COLS)] for _ in range(ROWS)]
        for zone in self.zones:
            for dr in range(ZONE_SIZE):
                for dc in range(ZONE_SIZE):
                    grid[zone.row + dr][zone.col + dc] = zone_cell_text(
                        zone, zone.row + dr, zone.col + dc
                    )
        traffic = compute_traffic(self.zones, self.artery)
        for (row, col), directions in self.artery.items():
            road_type = {HORIZONTAL: "h", VERTICAL: "v", HORIZONTAL | VERTICAL: "hv"}[directions]
            grid[row][col] = artery_cell_text(road_type, traffic[(row, col)])
        header = '  ' + ''.join(f'{col_label(c):^3}' for c in range(COLS))
        return '\n'.join([header] + [f'{r+1:>2}' + ''.join(cells)
                                    for r, cells in enumerate(grid)])

    def save(self, path):
        # One record per zone and per road cell. Direction flags preserve crossings.
        lines = ['SIMCITY 1']
        for zone in self.zones:
            lines.append(f'zona {zone.kind} {col_label(zone.col)} {zone.row + 1} '
                         f'{zone.level} {int(zone.decreased)}')
        for (row, col), directions in sorted(self.artery.items()):
            lines.append(f'arteria {col_label(col)} {row + 1} {directions}')
        for row, col in sorted(self.traffic_decreased):
            lines.append(f'trafico {col_label(col)} {row + 1} 1')
        try:
            Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        except OSError as exc:
            raise ValueError('Error: no se pudo guardar el archivo') from exc

    def load(self, path):
        # Parse into a temporary city so a malformed file cannot change this city.
        try:
            lines = Path(path).read_text(encoding='utf-8').splitlines()
            if not lines or lines[0].strip() != 'SIMCITY 1':
                raise ValueError('invalid header')
            temporary = City()
            flags = set()
            for line in lines[1:]:
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == 'zona' and len(fields) == 6:
                    _, kind, col, row, level, decreased = fields
                    r, c, _ = parse_cell([col, row])
                    level = int(level)
                    if not 0 <= level <= 27 or decreased not in ('0', '1'):
                        raise ValueError('invalid zone state')
                    zone = temporary.add_zone(kind, r, c)
                    zone.level = level
                    zone.decreased = decreased == '1'
                elif fields[0] == 'arteria' and len(fields) == 4:
                    _, col, row, directions = fields
                    r, c, _ = parse_cell([col, row])
                    if directions not in ('1', '2', '3') or (r, c) in temporary.artery:
                        raise ValueError('invalid road')
                    if int(directions) & HORIZONTAL:
                        temporary.add_artery(r, c, col_label(c))
                    if int(directions) & VERTICAL:
                        temporary.add_artery(r, c, str(r + 1))
                elif fields[0] == 'trafico' and len(fields) == 4:
                    _, col, row, decreased = fields
                    r, c, _ = parse_cell([col, row])
                    if decreased != '1' or (r, c) in flags:
                        raise ValueError('invalid traffic flag')
                    flags.add((r, c))
                else:
                    raise ValueError('invalid record')
            if not flags <= temporary.artery.keys():
                raise ValueError('traffic without artery')
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError('Error: no se pudo cargar el archivo o su formato es inválido') from exc
        self.zones = temporary.zones
        self.artery = temporary.artery
        self.traffic_decreased = flags


def run_command(city, command):
    tokens = command.split()
    if not tokens:
        city.tick()
        return True
    action = tokens[0].lower()
    args = tokens[1:]
    if action in ('r', 'c', 'i', 'a'):
        row, col, consumed = parse_cell(args)
        remaining = args[consumed:]
        if action == 'a' and len(remaining) == 1:
            city.add_artery(row, col, remaining[0])
        elif action != 'a' and not remaining:
            city.add_zone(action, row, col)
        else:
            raise ValueError('Error: argumentos inválidos')
    elif action in ('guardar', 'cargar') and args:
        path = ' '.join(args)
        if action == 'guardar':
            city.save(path)
            print('Ciudad guardada.')
        else:
            city.load(path)
    elif action == 'salir' and not args:
        return False
    else:
        raise ValueError('Error: comando inválido')
    return True


def main():
    city = City()
    print(city.render())
    while True:
        try:
            command = input('> ')
        except EOFError:
            break
        try:
            if not run_command(city, command):
                break
            print(city.render())
        except ValueError as exc:
            print(exc)


if __name__ == '__main__':
    main()

