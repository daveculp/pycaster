#!/usr/bin/env python3
"""
Fast textured raycaster (Wolfenstein-style) in Python 3.

Requires:  pip install pygame numpy
Faster:    pip install numba      (compiled CPU renderer, ~3-4x faster)
           pip install moderngl   (GPU renderer: native resolution)
           Both are optional; without them the game uses plain NumPy.
           Run with --cpu to force the CPU renderer.

Controls:
    Mouse          look around (turn, and look up / down)
    Left click     shoot a fireball (3 mana)
    Right click    jump
    W / S          move forward / back      (or Up / Down)
    A / D          strafe left / right
    Left / Right   turn
    J              jump
    E              open / close a door (doors close by themselves too)
    Space          shoot a fireball
    T              toggle free motion / step mode (Eye of the Beholder style;
                   the mouse looks up/down but doesn't turn in step mode)
    M              toggle minimap
    B              background music on / off
    F11            toggle fullscreen / window (Alt+Enter works too)
    Y / U          dim / brighten the torch you carry (Y down to 0 puts it out)
    L              difficulty: Easy / Medium / Hard / Impossible
                   (how often goblin arrows fly true)
    Q              toggle full / half resolution of the 3D view
    C              toggle textured / plain ceiling (plain is faster)
    N              toggle compiled (Numba) / NumPy raycasting
    R              new random map
    Esc            free the mouse (click the window to grab it again);
                   press Esc again to quit

The dungeon:
    Four monsters roam the dungeon. Each one slain comes back elsewhere,
    and may come back worse:
      Goblin    6 hits, arrows (5-20 damage), +1 score. 60% chance to
                return as an orc.
      Orc       9 hits, crossbow bolts (8-30 damage, faster), +2 score.
                60% chance to return as a minotaur.
      Minotaur  18 hits, hunts you down (even through doors) and swings
                a huge axe (16-60 damage) when it's close: you see it
                raise the axe, so back off. +5 score; returns a goblin.
    While invulnerable, just running into a goblin or orc kills it
    (minotaurs are too tough for that).
    Slay 5 minotaurs to WIN.
    Secret door: somewhere a wall hides a room full of red and purple
    potions (one-time treasure). One wall torch next to it is loose: look
    at it up close and click (or press E) to open the wall. SECRET_MARK
    (near the top) marks the door with a magenta X while testing.
    Raised blocks: jump onto them.  Pits: jump to climb out. Water slows
    you; green slime slows you AND burns.
    Pillars stop arrows and fireballs and block a monster's view.
    Potions: red +10 health, purple +10 mana, yellow = 20 s invulnerability.
    Used potions reappear elsewhere later.
    Lighting: flickering wall torches and steady lanterns light the
    dungeon (walls cast shadows); fireballs and explosions light up their
    surroundings as they fly and burst.

Speed comes from NumPy: all the rays are cast together with a vectorized
DDA, and the whole frame is built as one array and copied to the screen
in a single blit. Nothing loops over pixels in Python.
"""

import math
import sys
from collections import deque
from time import perf_counter

import numpy as np
import pygame

# ---------------------------------------------------------------- settings
SCREEN_W, SCREEN_H = 800, 600
BAR_H = 100                 # status bar at the bottom
VIEW_H = SCREEN_H - BAR_H   # 3D view height
MAP_W, MAP_H = 20, 20
TEX = 64                    # texture size (power of two)
FOV = 66                    # degrees
PITCH_MAX = 0.35            # how far you can look up/down (fraction of view)
MOUSE_SENS = 0.0025         # radians of turn per pixel of mouse movement
MOUSE_PITCH_SENS = 0.0011   # look up/down per pixel (fraction of view)
INVERT_MOUSE_Y = False
# pixels per world unit at distance 1 (same horizontally and vertically,
# so walls keep their proportions in the shorter view)
PROJ = SCREEN_W / (2 * math.tan(math.radians(FOV / 2)))
MOVE_SPEED = 3.0            # cells per second
ROT_SPEED = 2.2             # radians per second
WALL_MARGIN = 0.2           # collision radius
WALL_DENSITY = 0.22         # fraction of interior cells that are walls
MAX_DDA_STEPS = MAP_W + MAP_H + 4
EYE_HEIGHT = 0.5            # camera height when standing (walls are 1.0)
JUMP_HEIGHT = 0.35          # peak extra height of a jump
GRAVITY = 9.0               # cells per second^2
JUMP_VELOCITY = math.sqrt(2 * GRAVITY * JUMP_HEIGHT)
BLOCK_H = 0.25              # raised floor block height (1/4 of a wall)
STEP_TOL = 0.08             # feet this close below a block top still land
MAX_EYE = 0.95              # dungeon ceiling: the head bumps at this height
MAX_FACES = 12              # block side faces tracked per screen column
NUM_BLOCK_CLUSTERS = 7

# doors and windows in the wall that splits the map
NUM_WINDOWS = 3
THIN_DOOR, THIN_WINDOW = 1, 2   # 'thin' cells: panels across the cell centre
DOOR_TEX, JAMB_TEX, WINDOW_TEX = 6, 7, 8
DOOR_TIME = 0.6             # seconds to slide fully open / shut
DOOR_STAY = 4.0             # seconds an open door waits before closing
USE_RANGE = 1.6             # how far away you can open a door (cells)

# round pillars: full height, thinner than a cell
COLUMN_R = 0.22             # pillar radius (a cell is 1.0 wide)
COLUMN_TEX = 5              # texture id
SECRET_TEX = 9              # texture id of a marked secret door
SECRET_MARK = True          # mark the secret door (magenta X, and on the
                            # minimap) - set False to really hide it
SECRET_POTIONS = 12         # potions waiting in the secret room
SECRET_OPEN_TIME = 1.4      # seconds from pulling the torch to the wall
                            # giving way (it grinds on a little longer)
COLUMN_LIGHT = math.radians(225)   # direction the light comes from
NUM_COLUMNS = 10
PLAYER_R = 0.2              # player's body radius against pillars

# pits: floor tiles sunk below the regular floor
PIT_NONE, PIT_DRY, PIT_WATER, PIT_SLIME = 0, 1, 2, 3
PIT_DEPTH = 0.2             # pit floor sits this far below the floor
                            # (keeps the eye above block tops even in a pit)
LIQUID_Z = -0.07            # surface of water / slime
PIT_PLANE = {PIT_DRY: -PIT_DEPTH, PIT_WATER: LIQUID_Z, PIT_SLIME: LIQUID_Z}
NUM_PIT_CLUSTERS = 7
MAX_PIT_SEGS = 8            # pit spans tracked per screen column
WADE_SPEED = 0.55           # movement multiplier in water/slime
SLIME_SPLASH = 10           # damage on falling into slime
SLIME_TICK = (5, 0.5)       # then this much damage every this many seconds
LTEX = 64                   # liquid texture size
LIQUID_FRAMES = 8
START_FULLSCREEN = True     # start fullscreen (F11 / Alt+Enter toggles)
FPS_WINDOW = 5.0            # seconds of frame times for avg / low / high FPS
FPS_CAP = 0                 # frames per second limit (0 = unlimited)
STEP_TIME = 0.15           # seconds per cell step / 90-degree turn
                            # (set to 0 for instant, old-school snapping)

# step-mode actions -> (forward, strafe-right, turn quarters)
STEP_KEYS = {
    pygame.K_UP:    (1, 0, 0),
    pygame.K_DOWN:  (-1, 0, 0),
    pygame.K_w:     (1, 0, 0),
    pygame.K_s:     (-1, 0, 0),
    pygame.K_a:     (0, -1, 0),
    pygame.K_d:     (0, 1, 0),
    pygame.K_LEFT:  (0, 0, -1),
    pygame.K_RIGHT: (0, 0, 1),
}


# ---------------------------------------------------------------- map
def make_map(rng):
    """Random 20x20 map with a solid border, all open cells connected."""
    while True:
        grid = np.zeros((MAP_W, MAP_H), dtype=np.int8)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
        interior = rng.random((MAP_W - 2, MAP_H - 2)) < WALL_DENSITY
        grid[1:-1, 1:-1] = interior
        # wall texture ids 1..4
        walls = grid > 0
        grid[walls] = rng.integers(1, 5, size=walls.sum())

        # keep a clear spawn area in the middle of the left half
        cx, cy = MAP_W // 4, MAP_H // 2
        grid[cx - 1:cx + 2, cy - 1:cy + 2] = 0

        # flood fill from spawn; seal off unreachable pockets
        seen = np.zeros_like(grid, dtype=bool)
        stack = [(cx, cy)]
        seen[cx, cy] = True
        while stack:
            x, y = stack.pop()
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if grid[nx, ny] == 0 and not seen[nx, ny]:
                    seen[nx, ny] = True
                    stack.append((nx, ny))
        grid[(grid == 0) & ~seen] = rng.integers(1, 5)
        if seen.sum() > (MAP_W - 2) * (MAP_H - 2) * 0.5:
            return grid, cx + 0.5, cy + 0.5


# cells that must stay clear (doors, windows and the cells either side of
# them): fountains, blocks, pits, pillars, potions and goblins avoid them
RESERVED = set()


def make_divider(grid, rng, px, py):
    """Split the map with a wall down the middle holding 2 doors and 3
    windows. Returns (doors, windows) as lists of cells, or None if this map
    doesn't work out (the caller then makes a new map).

    Door and window cells stay 0 in the grid (the renderer draws them as
    thin panels); everything that walks or shoots treats them as solid
    unless a door is open."""
    X = MAP_W // 2
    grid[X, 1:-1] = rng.integers(1, 5, size=MAP_H - 2)
    doors = [(X, int(rng.integers(3, 8))), (X, int(rng.integers(12, 17)))]
    windows = []
    for _ in range(200):
        if len(windows) == NUM_WINDOWS:
            break
        y = int(rng.integers(2, MAP_H - 2))
        if all(abs(y - oy) >= 2 for _, oy in doors + windows):
            windows.append((X, y))
    for x, y in doors + windows:
        grid[x, y] = 0
        grid[x - 1, y] = grid[x + 1, y] = 0     # open floor on both sides
    # connectivity: walk from the spawn through doors (not windows) and
    # wall up anything unreachable
    passable = grid == 0
    for c in windows:
        passable[c] = False
    seen = np.zeros_like(passable)
    stack = [(int(px), int(py))]
    seen[stack[0]] = True
    while stack:
        x, y = stack.pop()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if passable[nx, ny] and not seen[nx, ny]:
                seen[nx, ny] = True
                stack.append((nx, ny))
    dead = passable & ~seen
    grid[dead] = rng.integers(1, 5, size=dead.sum())
    # every door and window must have reachable floor on both sides,
    # and the far half must be a decent size
    for x, y in doors + windows:
        if not (seen[x - 1, y] and seen[x + 1, y]):
            return None
    if seen[X + 1:].sum() < 40:
        return None
    RESERVED.clear()
    for x, y in doors + windows:
        RESERVED.update({(x, y), (x - 1, y), (x + 1, y)})
    return doors, windows


def make_secret_room(grid, rng, px, py, windows):
    """Wall off a hidden 3x2 room behind one wall cell (the secret door),
    with a torch beside that wall that opens it. Only open cells that
    nothing else needs get walled up (every reachable cell stays
    reachable). Returns a dict describing it, or None if no spot fits.

    Keys: door (cell), out (unit step from the door into the corridor),
    room (interior cells), torch ((sprite x, y), (light x, y)),
    lantern (same, on the room's back wall)."""
    passable = grid == 0
    for c in windows:
        passable[c] = False

    def reach(passable):
        seen = np.zeros_like(passable)
        stack = [(int(px), int(py))]
        seen[stack[0]] = True
        while stack:
            x, y = stack.pop()
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if passable[nx, ny] and not seen[nx, ny]:
                    seen[nx, ny] = True
                    stack.append((nx, ny))
        return seen

    seen0 = reach(passable)
    spawn = {(int(px) + i, int(py) + j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
    best = []
    for dx in range(1, MAP_W - 1):
        for dy in range(1, MAP_H - 1):
            for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                pxx, pyy = -oy, ox                      # along the wall
                door = (dx, dy)
                cor = (dx + ox, dy + oy)                # corridor cell
                room = [(dx - ox * j + pxx * i, dy - oy * j + pyy * i)
                        for j in (1, 2) for i in (-1, 0, 1)]
                if not seen0[cor] or cor in RESERVED:
                    continue
                if any(not (1 <= x < MAP_W - 1 and 1 <= y < MAP_H - 1)
                       for x, y in room):
                    continue
                ring = {(x + i, y + j) for x, y in room
                        for i in (-1, 0, 1) for j in (-1, 0, 1)} - set(room)
                cells = ring | set(room)
                if cells & RESERVED or cells & spawn or cor in ring:
                    continue
                if any(x == MAP_W // 2 for x, _ in room):
                    continue                            # not in the divider
                # a torch on the wall beside the door, facing the corridor
                sides = [(dx + pxx * s, dy + pyy * s) for s in (1, -1)]
                sides = [w for w in sides
                         if seen0[w[0] + ox, w[1] + oy]
                         and (w[0] + ox, w[1] + oy) not in ring
                         and (w[0] + ox, w[1] + oy) not in RESERVED]
                if not sides:
                    continue
                cost = sum(1 for c in ring | set(room) if grid[c] == 0)
                best.append((cost + rng.random(), door, (ox, oy), room,
                             ring, sides[0]))
    best.sort(key=lambda b: b[0])
    for _, door, (ox, oy), room, ring, wall in best[:40]:
        trial = passable.copy()
        for c in ring | set(room):
            trial[c] = False
        seen1 = reach(trial)
        lost = seen0 & ~seen1
        for c in ring | set(room):
            lost[c] = False
        if lost.any():
            continue                     # would cut something off: next
        for c in ring:
            if grid[c] == 0 or c == door:
                grid[c] = rng.integers(1, 5)
        for c in room:
            grid[c] = 0
        if SECRET_MARK:
            grid[door] = SECRET_TEX
        RESERVED.update(room)
        RESERVED.update({door, (door[0] + ox, door[1] + oy),
                         (wall[0] + ox, wall[1] + oy)})
        wx, wy = wall[0] + 0.5 + ox * 0.5, wall[1] + 0.5 + oy * 0.5
        back = (door[0] - ox * 3, door[1] - oy * 3)
        bx, by = back[0] + 0.5 + ox * 0.5, back[1] + 0.5 + oy * 0.5
        return dict(door=door, out=(ox, oy), room=room, wall=wall,
                    back=back,
                    torch=((wx + ox * 0.07, wy + oy * 0.07),
                           (wx + ox * 0.3, wy + oy * 0.3)),
                    lantern=((bx + ox * 0.07, by + oy * 0.07),
                             (bx + ox * 0.3, by + oy * 0.3)))
    return None


# ---------------------------------------------------------------- textures
def _window_parts(u, v):
    """Arched window opening and its iron bars, in texel coordinates."""
    cx = (TEX - 1) / 2
    opening = (((u - cx) ** 2 + (v - 30) ** 2 <= 18 ** 2) & (v < 30)) | \
        ((np.abs(u - cx) < 18) & (v >= 30) & (v < 46))
    bars = opening & ((((u + 2) % 11) < 2) | ((v >= 27) & (v < 29)))
    return opening, bars


def _grow(mask, n):
    out = mask.copy()
    for _ in range(n):
        g = out.copy()
        g[1:] |= out[:-1]; g[:-1] |= out[1:]
        g[:, 1:] |= out[:, :-1]; g[:, :-1] |= out[:, 1:]
        out = g
    return out


def window_see_mask():
    """(TEX, TEX) bool: True where you can see through the window."""
    u, v = np.meshgrid(np.arange(TEX), np.arange(TEX), indexing="ij")
    opening, bars = _window_parts(u, v)
    return opening & ~bars


def make_textures():
    """Procedural textures, shape (ids, 2 shades, TEX x, TEX y, 3)."""
    u, v = np.meshgrid(np.arange(TEX), np.arange(TEX), indexing="ij")
    rng = np.random.default_rng(7)
    noise = rng.integers(-18, 18, size=(TEX, TEX, 1))

    def brick(base, mortar):
        row = v // 16
        offset = (row % 2) * 16
        is_mortar = ((v % 16) < 2) | (((u + offset) % 32) < 2)
        t = np.where(is_mortar[..., None], mortar, base)
        return t + noise

    def stone():
        cell = ((u // 16) * 7 + (v // 16) * 13) % 5
        base = 90 + cell[..., None] * 12
        edge = ((u % 16) == 0) | ((v % 16) == 0)
        t = np.repeat(base, 3, axis=2).astype(int)
        t[edge] = 50
        return t + noise

    def wood():
        grain = (np.sin(u / 3.0 + np.sin(v / 9.0) * 2) * 20)[..., None]
        plank = ((u % 16) == 0)[..., None]
        t = np.array([130, 85, 45]) + grain
        return np.where(plank, [60, 35, 20], t) + noise // 2

    def metal():
        rivet = (((u % 32) - 4) ** 2 + ((v % 32) - 4) ** 2) < 5
        panel = ((u % 32) == 0) | ((v % 32) == 0)
        t = np.full((TEX, TEX, 3), [70, 90, 110]) + noise // 3
        t[panel] = [40, 50, 60]
        t[rivet] = [170, 180, 190]
        return t

    def column():
        """Fluted stone pillar. u runs once around the circumference, so
        lighting from a fixed direction is baked in; v is height (top=0)."""
        ang = u / TEX * 2 * np.pi
        light = 0.42 + 0.62 * np.clip(np.cos(ang - COLUMN_LIGHT), 0, 1)
        t = np.array([168, 160, 146]) + noise * 0.6
        flute = (u % 8) < 2
        t = np.where(flute[..., None], t * 0.72, t)
        capital = v < 7
        plinth = v >= 56
        t = np.where((capital | plinth)[..., None],
                     np.array([182, 174, 160]) + noise * 0.5, t)
        rings = (v == 3) | (v == 7) | (v == 56) | (v == 60)
        t = np.where(rings[..., None], t * 0.6, t)
        return t * light[..., None]

    def door():
        """Oak planks with iron straps, rivets and a ring handle."""
        plank = u // 16
        grain = (np.sin(v * 0.45 + plank * 2.3 + np.sin(u * 0.7) * 1.5)
                 * 10)[..., None]
        t = np.array([118, 76, 40]) + grain + noise * 0.4 \
            + (plank * 7 % 13)[..., None]
        t = np.where(((u % 16) < 1)[..., None], t * 0.5, t)      # seams
        strap = ((v >= 10) & (v < 15)) | ((v >= 48) & (v < 53))
        t = np.where(strap[..., None], np.array([58, 56, 60]) + noise * 0.3, t)
        rivet = strap & ((u % 16) >= 7) & ((u % 16) < 10) & \
            (((v - 11) % 38) < 3)
        t = np.where(rivet[..., None], np.array([150, 148, 150]), t)
        ring = np.abs(np.hypot(u - 50, v - 34) - 4) < 1.2
        t = np.where(ring[..., None], np.array([170, 160, 120]), t)
        edge = (u < 2) | (u >= TEX - 2) | (v < 2)
        return np.where(edge[..., None], t * 0.55, t)

    def jamb():
        """Inside of a doorway: dark stone with a timber post."""
        t = stone() * 0.8
        post = u < 12
        timber = np.array([92, 60, 34]) + (np.sin(v * 0.5) * 6)[..., None] \
            + noise * 0.3
        t = np.where(post[..., None], timber, t)
        return np.where(((u >= 12) & (u < 14))[..., None], t * 0.5, t)

    def window():
        """Stone wall with an arched opening crossed by iron bars (the
        opening's see-through pixels are given by window_see_mask())."""
        t = stone()
        opening, bars = _window_parts(u, v)
        frame = _grow(opening, 2) & ~opening
        t = np.where(frame[..., None], t * 0.6, t)
        sill = (np.abs(u - 31.5) < 20) & (v >= 46) & (v < 50)
        t = np.where(sill[..., None], np.array([175, 168, 150]) + noise * 0.4, t)
        t = np.where(bars[..., None], np.array([48, 46, 50]) + noise * 0.2, t)
        return t

    def secret_mark():
        """Stone wall with a glowing magenta frame and X (testing aid)."""
        t = stone()
        cx = (TEX - 1) / 2
        d1 = np.abs((u - cx) - (v - cx))
        d2 = np.abs((u - cx) + (v - cx))
        x = ((d1 < 3) | (d2 < 3)) & (np.abs(u - cx) < 22)
        frame = (np.minimum(np.minimum(u, v), np.minimum(TEX - 1 - u,
                                                          TEX - 1 - v)) < 4)
        mag = np.array([255, 40, 230])
        return np.where((x | frame)[..., None], mag, t)

    texs = [np.zeros((TEX, TEX, 3)),          # 0 = empty (unused)
            brick(np.array([150, 50, 40]), np.array([170, 170, 160])),
            stone(),
            wood(),
            metal(),
            column(),                           # 5 = round pillar
            door(),                             # 6 = door
            jamb(),                             # 7 = doorway sides
            window(),                           # 8 = barred window
            secret_mark()]                      # 9 = marked secret door
    base = np.clip(np.stack(texs), 0, 255)
    dark = base * 0.6                          # y-side walls are darker
    dark[COLUMN_TEX] = base[COLUMN_TEX]        # pillars: lighting baked in
    return np.stack([base, dark], axis=1).astype(np.uint8)


FTEX = 128                  # floor texture size (one tile per map cell)


def make_flagstone():
    """Tileable flagstone floor, shape (FTEX, FTEX, 3).

    Irregular slabs of varied stone with dark mortar joints and bevelled
    edges. Pre-darkened copies are stored so distance fog needs no
    per-pixel float math at render time.
    """
    rng = np.random.default_rng(11)
    # slabs as (x, y, w, h); together they tile the 128x128 square
    slabs = [(0, 0, 72, 48), (72, 0, 56, 64), (0, 48, 40, 80),
             (40, 48, 32, 40), (40, 88, 32, 40), (72, 64, 56, 64)]
    u, v = np.meshgrid(np.arange(FTEX), np.arange(FTEX), indexing="ij")
    tex = np.zeros((FTEX, FTEX, 3))
    for (x, y, w, h) in slabs:
        inside = (u >= x) & (u < x + w) & (v >= y) & (v < y + h)
        edge = np.minimum.reduce([u - x, x + w - 1 - u, v - y, y + h - 1 - v])
        tint = np.array([112, 106, 96]) + rng.integers(-20, 20) \
            + rng.integers(-3, 4, size=3)
        bevel = np.clip(edge / 5.0, 0.55, 1.0)[..., None]   # darker rims
        mottled = rng.normal(0, 9, size=(FTEX, FTEX, 1))
        blotch = np.sin(u / (5 + rng.random() * 6) + rng.random() * 6) \
            * np.cos(v / (5 + rng.random() * 6)) * 10
        stone = (tint + mottled + blotch[..., None]) * bevel
        mortar = (edge < 2)[..., None]
        stone = np.where(mortar, np.array([38, 34, 30]) + mottled * 0.5, stone)
        tex = np.where(inside[..., None], stone, tex)
    tex = np.clip(tex, 0, 255)
    return tex.astype(np.uint8)


def make_block_top():
    """Top of a raised block: one big worn slab per cell with a bevelled
    lip, shape (FTEX, FTEX, 3)."""
    rng = np.random.default_rng(23)
    u, v = np.meshgrid(np.arange(FTEX), np.arange(FTEX), indexing="ij")
    edge = np.minimum.reduce([u, FTEX - 1 - u, v, FTEX - 1 - v])
    mottled = rng.normal(0, 8, size=(FTEX, FTEX, 1))
    blotch = (np.sin(u / 9.0) * np.cos(v / 13.0) * 9)[..., None]
    tex = np.array([150, 138, 112]) + mottled + blotch
    # a couple of hairline cracks
    for _ in range(3):
        x0, y0 = rng.integers(10, FTEX - 10, size=2)
        ang = rng.random() * np.pi
        for t in np.arange(0, 22, 0.5):
            a = ang + np.sin(t / 5) * 0.3
            cx = int(x0 + np.cos(a) * t) % FTEX
            cy = int(y0 + np.sin(a) * t) % FTEX
            tex[cx, cy] *= 0.75
    lip = np.clip(edge / 7.0, 0.5, 1.0)[..., None]       # darker rim
    tex = tex * lip
    tex[(edge >= 7) & (edge < 9)] *= 1.15                 # highlight ridge
    tex[edge < 2] = [45, 40, 34]                          # seam
    tex = np.clip(tex, 0, 255)
    return tex.astype(np.uint8)


def make_blocks(grid, rng, px, py, features):
    """Clusters of raised floor blocks in open cells (never on the spawn
    cell or under a fountain/well). Returns a bool array."""
    blocks = np.zeros_like(grid, dtype=bool)
    banned = {(int(px), int(py))} | {(int(fx), int(fy)) for fx, fy, _ in features}

    def ok(x, y):
        return grid[x, y] == 0 and (x, y) not in banned and not blocks[x, y] \
            and (x, y) not in RESERVED

    cells = [(x, y) for x in range(1, MAP_W - 1) for y in range(1, MAP_H - 1)
             if ok(x, y)]
    for i in rng.choice(len(cells), NUM_BLOCK_CLUSTERS, replace=False):
        x, y = cells[i]
        if not ok(x, y):
            continue
        blocks[x, y] = True
        for _ in range(int(rng.integers(0, 4))):      # grow 1-4 cells
            dx, dy = ((1, 0), (-1, 0), (0, 1), (0, -1))[rng.integers(4)]
            if ok(x + dx, y + dy):
                x, y = x + dx, y + dy
                blocks[x, y] = True
    return blocks


def make_columns(grid, rng, px, py, features, blocks, pits):
    """Round pillars in roomy open cells. Never blocks a passage: every
    open cell stays reachable from the spawn point."""
    cols = np.zeros_like(grid, dtype=bool)
    sx, sy = int(px), int(py)
    solid = grid > 0
    for fx, fy, _ in features:
        solid[int(fx), int(fy)] = True

    def roomy(x, y):
        return sum(not solid[x + dx, y + dy]
                   for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))) >= 3

    cells = [(x, y) for x in range(1, MAP_W - 1) for y in range(1, MAP_H - 1)
             if not solid[x, y] and not blocks[x, y] and not pits[x, y]
             and max(abs(x - sx), abs(y - sy)) > 1 and roomy(x, y)
             and (x, y) not in RESERVED]
    order = rng.permutation(len(cells))
    placed = 0
    for i in order:
        if placed >= NUM_COLUMNS:
            break
        x, y = cells[i]
        if any(cols[x + dx, y + dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            continue                               # no clumps of pillars
        trial = solid | cols
        trial[x, y] = True
        if reachable(trial, sx, sy).sum() == (~trial).sum():
            cols[x, y] = True
            placed += 1
    return cols


def make_pits(grid, rng, px, py, features, blocks):
    """Clusters of sunken tiles: dry, water or slime (at least one each).

    Each cluster is a single type and is kept one cell clear of blocks,
    fountains/wells, the spawn area and other clusters, so every pit has
    one surface height and plain stone edges."""
    pits = np.zeros_like(grid, dtype=np.int8)
    sx, sy = int(px), int(py)
    feat = {(int(fx), int(fy)) for fx, fy, _ in features}

    def ok(x, y, cluster):
        if grid[x, y] or blocks[x, y] or (x, y) in feat or pits[x, y] \
                or (x, y) in RESERVED:
            return False
        if max(abs(x - sx), abs(y - sy)) <= 1:
            return False
        for nx in range(x - 1, x + 2):            # keep a 1-cell gap
            for ny in range(y - 1, y + 2):
                if blocks[nx, ny] or (nx, ny) in feat:
                    return False
                if pits[nx, ny] and (nx, ny) not in cluster:
                    return False
        return True

    types = [PIT_DRY, PIT_WATER, PIT_SLIME] + \
        list(rng.integers(1, 4, size=NUM_PIT_CLUSTERS - 3))
    for kind in types:
        for _ in range(50):                        # find a seed cell
            x, y = int(rng.integers(1, MAP_W - 1)), int(rng.integers(1, MAP_H - 1))
            if ok(x, y, set()):
                break
        else:
            continue
        cluster = {(x, y)}
        pits[x, y] = kind
        for _ in range(int(rng.integers(1, 5))):   # grow to 2-5 cells
            dx, dy = ((1, 0), (-1, 0), (0, 1), (0, -1))[rng.integers(4)]
            nx, ny = x + dx, y + dy
            if ok(nx, ny, cluster):
                x, y = nx, ny
                cluster.add((x, y))
                pits[x, y] = kind
    return pits


def make_pit_floor():
    """Dirt and rubble at the bottom of a dry pit, (FTEX, FTEX, 3)."""
    rng = np.random.default_rng(41)
    u, v = np.meshgrid(np.arange(FTEX), np.arange(FTEX), indexing="ij")
    tex = np.array([62, 54, 45]) + rng.normal(0, 7, size=(FTEX, FTEX, 1))
    tex += (np.sin(u / 7.0) * np.cos(v / 11.0) * 8)[..., None]
    for _ in range(45):                            # pebbles (wrap-around)
        cx, cy = rng.integers(0, FTEX, size=2)
        r = 2 + rng.random() * 5
        du = (u - cx + FTEX / 2) % FTEX - FTEX / 2
        dv = (v - cy + FTEX / 2) % FTEX - FTEX / 2
        d = du ** 2 + dv ** 2
        shade = rng.integers(70, 120)
        tex = np.where((d < r * r)[..., None],
                       np.array([shade, shade - 6, shade - 14])
                       * (1.1 - 0.4 * (dv / r).clip(-1, 1))[..., None], tex)
    tex = np.clip(tex, 0, 255)
    return tex.astype(np.uint8)


def make_liquids():
    """Animated water and slime, each (FRAMES, LTEX, LTEX, 3)."""
    rng = np.random.default_rng(13)
    u, v = np.meshgrid(np.arange(LTEX), np.arange(LTEX), indexing="ij")
    k = 2 * np.pi / LTEX                           # one period per tile
    water = np.zeros((LIQUID_FRAMES, LTEX, LTEX, 3))
    slime = np.zeros((LIQUID_FRAMES, LTEX, LTEX, 3))
    blob = rng.random((6, 3))
    for f in range(LIQUID_FRAMES):
        p = 2 * np.pi * f / LIQUID_FRAMES
        w = (np.sin(k * (2 * u + v) + p) + np.sin(k * (u - 3 * v) - p)
             + 0.6 * np.sin(k * (5 * u + 2 * v) + 2 * p)) / 2.6
        water[f] = np.array([25, 65, 135]) + w[..., None] * [18, 30, 45]
        water[f][w > 0.72] = [120, 175, 230]       # sparkling crests
        s = (np.sin(k * (u + 2 * v) + p) * np.cos(k * (3 * u - v) - p)
             + 0.5 * np.sin(k * (4 * v) + p))
        slime[f] = np.array([55, 150, 30]) + s[..., None] * [15, 40, 10]
        for bx, by, ph in blob:                    # bubbles swell and pop
            t = (f / LIQUID_FRAMES + ph) % 1.0
            du = (u - bx * LTEX + LTEX / 2) % LTEX - LTEX / 2
            dv = (v - by * LTEX + LTEX / 2) % LTEX - LTEX / 2
            d = np.hypot(du, dv)
            r = 1.5 + 5 * t
            slime[f][(d < r) & (d > r - 1.5)] = [170, 255, 110]
            slime[f][d < r - 1.5] = [90, 200, 50]
    return (np.clip(water, 0, 255).astype(np.uint8),
            np.clip(slime, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- lighting
CEILING_TEXTURE = False     # textured, lit ceiling (C toggles); plain is faster
CEIL_GRAD_N = 512           # steps in the plain ceiling gradient
LIGHT_RES = 8               # light-map samples per cell (each way)
FTEX_BITS = 7               # FTEX == 1 << FTEX_BITS
LIGHT_W, LIGHT_H = MAP_W * LIGHT_RES, MAP_H * LIGHT_RES
LIGHT_PAD = 256             # light map is stored padded to 256 x 256 so a
LIGHT_MASK = LIGHT_PAD - 1  # lookup is just shifts and masks (no clamping)
assert LIGHT_W <= LIGHT_PAD and LIGHT_H <= LIGHT_PAD
NL = 24                     # brightness levels for pre-lit texture copies
BMAX = 1.45                 # brightest level (torch-lit can exceed 1.0)
AMBIENT = 0.30              # brightness with no lights nearby
FOG_K = 0.06                # extra darkening with distance
AMB_TINT = np.array([0.80, 0.86, 1.0])      # cool, dim dungeon air
WARM_TINT = np.array([1.22, 0.93, 0.62])    # warm torchlight
TORCH_POWER, TORCH_RADIUS = 1.25, 7.0
LANTERN_POWER, LANTERN_RADIUS = 1.0, 6.0
NUM_TORCHES, NUM_LANTERNS = 12, 4
FIREBALL_LIGHT = (0.95, 3.2)                # power, radius
BURST_LIGHT = (1.9, 4.0)
PLAYER_TORCH_LEVELS = 10                    # Y / U step the carried torch
PLAYER_TORCH_START = 5                      # 0 = out, 10 = blazing
PLAYER_TORCH_MAX = (1.10, 6.0)              # power, radius at level 10
LEVEL_SCALE = (NL - 1) / BMAX               # brightness -> level index
EMISSIVE = set()            # sprite kinds that glow (filled in below)


def lit_levels(tex):
    """NL copies of a texture, from black up to bright warm torchlight.
    Brightness above the ambient level is tinted warm, below it cool."""
    b = np.linspace(0.0, BMAX, NL)
    mix = np.clip((b - AMBIENT) / (1.0 - AMBIENT), 0, 1)[:, None]
    tint = AMB_TINT * (1 - mix) + WARM_TINT * mix            # (NL, 3)
    shape = (NL,) + (1,) * (tex.ndim - 1) + (3,)
    mult = (b[:, None] * tint).reshape(shape)
    return np.clip(tex[None].astype(np.float32) * mult, 0, 255).astype(np.uint8)


def make_ceiling():
    """Timbered ceiling, (FTEX, FTEX, 3): a heavy oak beam across every cell,
    thinner cross joists with iron brackets, and pale plaster between them
    (stained with soot, darker in the corners next to the wood)."""
    rng = np.random.default_rng(19)
    u, v = np.meshgrid(np.arange(FTEX), np.arange(FTEX), indexing="ij")
    grain = rng.normal(0, 1, size=(FTEX, FTEX))

    # plaster panels: warm off-white, blotchy, with a few hairline cracks
    tex = np.array([150, 141, 122]) + (grain * 5)[..., None]
    tex += (np.sin(u / 9.0) * np.cos(v / 13.0) * 7
            + np.sin((u + v) / 21.0) * 5)[..., None]
    for _ in range(4):
        x0, y0 = rng.integers(0, FTEX, size=2)
        ang = rng.random() * np.pi
        for t in np.arange(0, 26, 0.5):
            a = ang + np.sin(t / 4) * 0.4
            tex[int(x0 + np.cos(a) * t) % FTEX,
                int(y0 + np.sin(a) * t) % FTEX] *= 0.78
    # soot: darker blooms over the plaster
    for _ in range(6):
        cx, cy = rng.integers(0, FTEX, size=2)
        du = (u - cx + FTEX / 2) % FTEX - FTEX / 2
        dv = (v - cy + FTEX / 2) % FTEX - FTEX / 2
        tex *= (1 - 0.22 * np.exp(-(du ** 2 + dv ** 2) / 300))[..., None]

    beam = v < 22                           # main beam, along u (x)
    joist = (u >= 56) & (u < 70) & ~beam    # cross joist, along v (y)

    # shadowed plaster next to the timbers (ambient occlusion)
    d_beam = np.minimum(v - 22, FTEX - v).clip(0, None)
    d_joist = np.minimum(np.abs(u - 56), np.abs(u - 69)).astype(float)
    near = np.minimum(d_beam, np.where(joist, 99, d_joist))
    tex *= (0.72 + 0.28 * np.clip(near / 10, 0, 1))[..., None]

    # oak beam: grain runs along its length, rounded light across it
    oak = np.array([98, 63, 34]) + (np.sin(v * 0.9 + np.sin(u * 0.05) * 3)
                                    * 7 + grain * 4)[..., None]
    across = np.sin(np.clip(v, 0, 21) / 21 * np.pi)[..., None]
    beam_col = oak * (0.62 + 0.38 * across)
    beam_col = np.where(((v == 0) | (v == 21))[..., None], beam_col * 0.6,
                        beam_col)
    # joist: same oak, grain the other way
    oak_j = np.array([90, 58, 31]) + (np.sin(u * 0.8 + v * 0.03) * 6
                                      + grain * 4)[..., None]
    across_j = np.sin(np.clip(u - 56, 0, 13) / 13 * np.pi)[..., None]
    joist_col = oak_j * (0.6 + 0.4 * across_j)
    tex = np.where(beam[..., None], beam_col, tex)
    tex = np.where(joist[..., None], joist_col, tex)

    # iron bracket where the joist meets the beam, with rivets
    plate = (u >= 52) & (u < 74) & (v >= 18) & (v < 30)
    tex = np.where(plate[..., None],
                   np.array([62, 60, 64]) + (grain * 4)[..., None], tex)
    for rx, ry in ((55, 21), (70, 21), (55, 27), (70, 27)):
        rivet = (u - rx) ** 2 + (v - ry) ** 2 <= 2.2
        tex = np.where(rivet[..., None], np.array([150, 146, 140]), tex)
    return np.clip(tex, 0, 255).astype(np.uint8)


class Lighting:
    """The level's light map: ambient + flickering wall lights (with walls
    casting shadows) + moving lights from fireballs and explosions.

    lights: list of (x, y, kind) with kind 'torch' or 'lantern'."""

    def __init__(self, grid, lights, rng, occluders=None):
        """occluders: cells that cast shadows (default: the walls)."""
        self.lights = lights
        self.phase = rng.random((len(lights), 2)) * 6.28
        occ = (grid > 0) if occluders is None else occluders
        self.occ = occ
        self._ptorch_key, self._ptorch = None, None
        xs = (np.arange(LIGHT_W) + 0.5) / LIGHT_RES
        ys = (np.arange(LIGHT_H) + 0.5) / LIGHT_RES
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.X, self.Y = X, Y
        wall = grid[(X).astype(int), (Y).astype(int)] > 0
        self.open = ~wall
        maps = np.zeros((len(lights), LIGHT_W, LIGHT_H), np.float32)
        for i, (lx, ly, kind) in enumerate(lights):
            maps[i] = self._light_map(lx, ly, kind)
        self._maps3 = maps
        self.maps = maps.reshape(len(lights), LIGHT_W * LIGHT_H)
        self.L = np.empty(LIGHT_W * LIGHT_H, np.float32)
        self.Lpad = np.zeros((LIGHT_PAD, LIGHT_PAD), np.float32)

    @staticmethod
    def _power_radius(kind):
        return ((TORCH_POWER, TORCH_RADIUS) if kind == "torch"
                else (LANTERN_POWER, LANTERN_RADIUS))

    def _light_map(self, lx, ly, kind):
        """One wall light's brightness over the level, walls casting
        shadows."""
        X, Y, occ = self.X, self.Y, self.occ
        power, radius = self._power_radius(kind)
        out = np.zeros((LIGHT_W, LIGHT_H), np.float32)
        d = np.hypot(X - lx, Y - ly)
        near = (d < radius) & self.open
        px, py, pd = X[near], Y[near], d[near]
        vis = np.ones(px.shape, bool)
        steps = int(radius * 6)
        for t in np.linspace(0, 1, steps, endpoint=False)[1:]:
            vis &= ~occ[(lx + (px - lx) * t).astype(int),
                        (ly + (py - ly) * t).astype(int)]
        fall = power / (1 + (pd / 1.1) ** 2) * (1 - (pd / radius) ** 2) ** 2
        out[near] = fall * vis
        return out

    def open_cell(self, cell):
        """A wall cell has gone (secret door): let light through it and
        redo the lights near it."""
        cx, cy = cell
        self.occ[cx, cy] = False
        self.open[cx * LIGHT_RES:(cx + 1) * LIGHT_RES,
                  cy * LIGHT_RES:(cy + 1) * LIGHT_RES] = True
        for i, (lx, ly, kind) in enumerate(self.lights):
            radius = self._power_radius(kind)[1]
            if math.hypot(lx - cx - 0.5, ly - cy - 0.5) < radius + 1:
                self._maps3[i] = self._light_map(lx, ly, kind)
        self._ptorch_key = None

    def flicker(self, t):
        f = np.empty(len(self.lights), np.float32)
        for i, (_, _, kind) in enumerate(self.lights):
            a, b = self.phase[i]
            if kind == "torch":                # lively, irregular flame
                f[i] = (0.80 + 0.09 * math.sin(t * 11.3 + a)
                        + 0.07 * math.sin(t * 23.7 + b)
                        + 0.04 * math.sin(t * 5.1 + a + b))
            else:                              # steadier lantern
                f[i] = 0.94 + 0.04 * math.sin(t * 3.1 + a)
        return f

    def player_torch(self, x, y, level):
        """The carried torch's light (walls cast shadows), cached until the
        player moves to another light sample or changes the brightness."""
        key = (int(x * LIGHT_RES), int(y * LIGHT_RES), level)
        if key == self._ptorch_key:
            return self._ptorch
        f = level / PLAYER_TORCH_LEVELS
        power = PLAYER_TORCH_MAX[0] * f
        radius = PLAYER_TORCH_MAX[1] * (0.35 + 0.65 * f)
        x0 = max(0, int((x - radius) * LIGHT_RES))
        x1 = min(LIGHT_W, int((x + radius) * LIGHT_RES) + 1)
        y0 = max(0, int((y - radius) * LIGHT_RES))
        y1 = min(LIGHT_H, int((y + radius) * LIGHT_RES) + 1)
        X, Y = self.X[x0:x1, y0:y1], self.Y[x0:x1, y0:y1]
        d = np.hypot(X - x, Y - y)
        fall = power / (1 + (d / 1.0) ** 2) * \
            np.clip(1 - (d / radius) ** 2, 0, 1) ** 2
        fall *= self.open[x0:x1, y0:y1]
        steps = int(radius * 4)
        if HAVE_NUMBA and USE_NUMBA:
            nb_torch_shadow(fall, X, Y, self.occ, x, y, steps)
        else:
            near = fall > 0
            px, py = X[near], Y[near]
            vis = np.ones(px.shape, bool)
            for s in np.linspace(0, 1, steps, endpoint=False)[1:]:
                vis &= ~self.occ[(x + (px - x) * s).astype(int),
                                 (y + (py - y) * s).astype(int)]
            fall[near] *= vis
        self._ptorch_key = key
        self._ptorch = (x0, x1, y0, y1, fall.astype(np.float32))
        return self._ptorch

    def update(self, t, dynamic=(), player=None):
        """Build this frame's light map; dynamic = [(x, y, power, radius)];
        player = (x, y, torch level) for the torch the player carries."""
        L = self.L
        if len(self.lights):
            np.dot(self.flicker(t), self.maps, out=L)
            L += AMBIENT
        else:
            L.fill(AMBIENT)
        L2 = L.reshape(LIGHT_W, LIGHT_H)
        if player is not None and player[2] > 0:
            x0, x1, y0, y1, fall = self.player_torch(*player)
            flick = (0.90 + 0.05 * math.sin(t * 9.7)
                     + 0.03 * math.sin(t * 21.3 + 1.7)
                     + 0.02 * math.sin(t * 4.3 + 0.6))
            L2[x0:x1, y0:y1] += fall * np.float32(flick)
        for x, y, power, radius in dynamic:
            x0 = max(0, int((x - radius) * LIGHT_RES))
            x1 = min(LIGHT_W, int((x + radius) * LIGHT_RES) + 1)
            y0 = max(0, int((y - radius) * LIGHT_RES))
            y1 = min(LIGHT_H, int((y + radius) * LIGHT_RES) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            d = np.hypot(self.X[x0:x1, y0:y1] - x, self.Y[x0:x1, y0:y1] - y)
            fall = power / (1 + (d / 0.9) ** 2) * \
                np.clip(1 - (d / radius) ** 2, 0, 1) ** 2
            L2[x0:x1, y0:y1] += fall
        np.minimum(L, BMAX, out=L)
        self.Lpad[:LIGHT_W, :LIGHT_H] = L2
        return self.Lpad.ravel()

    def at(self, x, y):
        """Brightness at a world point (scalar)."""
        lx = min(max(int(x * LIGHT_RES), 0), LIGHT_W - 1)
        ly = min(max(int(y * LIGHT_RES), 0), LIGHT_H - 1)
        return float(self.L[lx * LIGHT_H + ly])


def place_wall_lights(grid, solid, rng, avoid=()):
    """Torches and lanterns on wall faces, spread around the maze (but not
    on the walls in `avoid`).
    Returns [(sprite_x, sprite_y, light_x, light_y, kind)]."""
    faces = []
    for x in range(MAP_W):
        for y in range(MAP_H):
            if not grid[x, y] or (x, y) in avoid:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 < nx < MAP_W - 1 and 0 < ny < MAP_H - 1 and \
                        not solid[nx, ny]:
                    faces.append((x, y, dx, dy))
    order = rng.permutation(len(faces))
    kinds = ["torch"] * NUM_TORCHES + ["lantern"] * NUM_LANTERNS
    rng.shuffle(kinds)
    out, used = [], []
    for i in order:
        if len(out) >= len(kinds):
            break
        x, y, dx, dy = faces[i]
        nx, ny = x + dx, y + dy
        if any(max(abs(nx - ux), abs(ny - uy)) < 4 for ux, uy in used):
            continue                              # keep them spread out
        used.append((nx, ny))
        bx, by = x + 0.5 + dx * 0.5, y + 0.5 + dy * 0.5   # face centre
        out.append((bx + dx * 0.07, by + dy * 0.07,       # sprite
                    bx + dx * 0.3, by + dy * 0.3,         # light source
                    kinds[len(out)]))
    return out


# ---------------------------------------------------------------- sprites
SPR = 128                  # sprite texture size
SPRITE_SIZE = 0.95          # world size of a sprite (cells)
SPRITE_FRAMES = 6           # animation frames (moving water)
SPRITE_FPS = 10
(FOUNTAIN, WELL, GOBLIN, GOBLIN_HURT, FIREBALL, BURST, ARROW,
 POTION_HEALTH, POTION_MANA, POTION_INVULN, TORCH, LANTERN,
 ORC, ORC_HURT, MINOTAUR, MINOTAUR_HURT, MINOTAUR_SWING, BOLT,
 DUST) = range(19)
NUM_KINDS = 19
WALL_LIGHT_SIZE = 0.42      # world size of torch / lantern sprites
WALL_LIGHT_Z = {TORCH: 0.38, LANTERN: 0.45}   # sprite bottom heights
EMISSIVE.update({FIREBALL, BURST, TORCH, LANTERN})   # glow: not darkened
HIT_DAMAGE = (5, 20)        # health lost per arrow (random, inclusive)
FIREBALL_MANA = 3           # mana per shot

# difficulty: chance a goblin's arrow is aimed true (a miss whizzes past);
# on Impossible goblins also lead their shots (aim where you're going)
DIFFICULTIES = [("EASY", 0.30), ("MEDIUM", 0.55), ("HARD", 0.80),
                ("IMPOSSIBLE", 1.00)]
START_DIFFICULTY = 1        # index into DIFFICULTIES (MEDIUM)
POTION_AMOUNT = 10          # health / mana restored per potion
INVULN_TIME = 20.0          # seconds of invulnerability per yellow potion
NUM_POTIONS = {POTION_HEALTH: 6, POTION_MANA: 8, POTION_INVULN: 2}
POTION_RESPAWN = {POTION_HEALTH: 20.0, POTION_MANA: 20.0, POTION_INVULN: 60.0}
POTION_SIZE = 0.34
PICKUP_R = 0.45
GOBLIN_SIGHT = 10.0         # cells: how far a goblin can spot the player
GOBLIN_REACTION = 0.6       # seconds of sight before the first shot
GOBLIN_RELOAD = (1.3, 2.2)  # seconds between shots (random in range)
ARROW_SPEED = 6.0           # cells per second
ARROW_SIZE = 0.5
ARROW_HIT_R = 0.3
ARROW_LIFE = 4.0
PLAYER_BODY = 0.75          # player hit box height above the feet
HIT_FLASH = 0.3
DEATH_TIME = 3.0
NUM_FEATURES = 3
GOBLIN_HP = 6               # fireball hits to kill a goblin
GOBLIN_HEIGHT = 0.75        # fireballs above this pass over a goblin
HURT_FLASH = 0.18           # seconds a goblin flashes red when hit
FIREBALL_SPEED = 7.0        # cells per second
FIREBALL_SIZE = 0.26
FIREBALL_RANGE = 3.0        # seconds before it fizzles out
FIREBALL_HIT_R = 0.38       # hit radius against a goblin
FIRE_COOLDOWN = 0.28        # seconds between shots
BURST_TIME = 0.35
BURST_SIZE = 0.7
NUM_GOBLINS = 4             # monsters on the map (all start as goblins)
GOBLIN_SPEED = 1.3          # cells per second
GOBLIN_STRIDE = 0.55        # cells per full walk cycle
GOBLIN_RADIUS = 0.45        # how close the player can get

# The monster ladder: a slain goblin has a 60% chance to come back as an
# orc, a slain orc a 60% chance to come back as a minotaur (otherwise
# they return as what they were); a slain minotaur comes back a goblin.
PROMOTE_CHANCE = 0.6
PROMOTE = {"goblin": "orc", "orc": "minotaur", "minotaur": None}
MONSTERS = {
    #  hp: fireball hits.  dmg: health per hit.  height: fireballs above
    #  this pass over.  head: where the head starts (fraction of sprite).
    "goblin": dict(hp=GOBLIN_HP, dmg=HIT_DAMAGE, speed=GOBLIN_SPEED,
                   stride=GOBLIN_STRIDE, size=SPRITE_SIZE, height=0.75,
                   hit_r=FIREBALL_HIT_R, radius=GOBLIN_RADIUS, head=0.30,
                   kind=GOBLIN, hurt=GOBLIN_HURT, score=1,
                   reload=GOBLIN_RELOAD, shot="arrow", shot_z=0.38,
                   map=(60, 230, 60)),
    "orc": dict(hp=round(GOBLIN_HP * 1.5),                    # 9
                dmg=(round(HIT_DAMAGE[0] * 1.5), round(HIT_DAMAGE[1] * 1.5)),
                speed=1.1, stride=0.7, size=1.0, height=0.85, hit_r=0.42,
                radius=0.5, head=0.16, kind=ORC, hurt=ORC_HURT, score=2,
                reload=(1.8, 2.8), shot="bolt", shot_z=0.42,
                map=(230, 150, 40)),
    "minotaur": dict(hp=round(GOBLIN_HP * 1.5) * 2,           # 18
                     dmg=(round(HIT_DAMAGE[0] * 1.5) * 2,
                          round(HIT_DAMAGE[1] * 1.5) * 2),
                     speed=1.9, stride=0.95, size=1.0, height=1.0,
                     hit_r=0.5, radius=0.6, head=0.02, kind=MINOTAUR,
                     hurt=MINOTAUR_HURT, score=5, reload=None, shot=None,
                     shot_z=0.0, map=(230, 40, 40)),
}
BOLT_SPEED = 9.0            # crossbow bolts fly faster than arrows
WIN_MINOTAURS = 5           # slay this many minotaurs to win
TOUCH_KILL_R = 0.15         # invulnerable: touching a goblin/orc kills it
MINO_REACH = 1.5            # cells: how close a minotaur must be to swing
MINO_WINDUP = 0.5           # seconds raising the axe (time to back off!)
MINO_STRIKE = 0.25          # seconds of the downswing
MINO_COOLDOWN = 0.8         # seconds between swings


def draw_goblin(phase):
    """One frame of a green goblin walking toward the viewer.

    phase in [0, 1) is the position in the walk cycle.
    Returns (img (SPR, SPR, 3) float, mask (SPR, SPR) bool).
    """
    rng = np.random.default_rng(31)
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    img = np.zeros((SPR, SPR, 3))
    mask = np.zeros((SPR, SPR), bool)
    grain = rng.normal(0, 6, size=(SPR, SPR, 1))

    def paint(region, color):
        img[:] = np.where(region[..., None], color, img)
        mask[:] = mask | region

    def ellipse(cx, cy, rx, ry):
        return ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2 <= 1

    def capsule(x0, y0, x1, y1, r):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((u - x0) * dx + (v - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        return (u - x0 - t * dx) ** 2 + (v - y0 - t * dy) ** 2 <= r * r

    def tri(a, b, c):
        def edge(p, q):
            return (u - q[0]) * (p[1] - q[1]) - (p[0] - q[0]) * (v - q[1])
        d1, d2, d3 = edge(a, b), edge(b, c), edge(c, a)
        neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        return ~(neg & pos)

    skin = np.array([95, 160, 60]) + grain
    skin_dk = np.array([65, 120, 42]) + grain
    s = math.sin(2 * math.pi * phase)
    b = -1.8 * abs(s)                          # body bobs up mid-stride
    lift_l, lift_r = max(0.0, s) * 5, max(0.0, -s) * 5

    # legs and feet
    for hip_x, foot_x, lift in ((58, 56 + 3 * s, lift_l),
                                (70, 72 - 3 * s, lift_r)):
        paint(capsule(hip_x, 98 + b, foot_x, 119 - lift, 4.5), skin_dk)
        paint(ellipse(foot_x, 122 - lift, 6.5, 3.2),
              np.array([60, 40, 25]) + grain)
    # chest/shoulders, then ragged tunic and belt
    paint(ellipse(64, 84 + b, 16, 16), skin)
    hem = 101 + b + 3 * np.sin(u * 0.9)
    tunic = ellipse(64, 89 + b, 15.5, 14) & (v >= 78 + b) & (v < hem)
    paint(tunic, np.array([110, 75, 40]) + grain * 1.5)
    paint(tunic & (v >= 88 + b) & (v < 91 + b), np.array([55, 38, 22]))
    paint(ellipse(64, 89.5 + b, 2.2, 2), np.array([190, 170, 60]))  # buckle
    # quiver of arrows peeking over the left shoulder
    paint(capsule(44, 62 + b, 50, 82 + b, 4), np.array([90, 55, 30]) + grain)
    for qx in (41, 44, 47):
        paint(capsule(qx, 54 + b, qx + 2, 62 + b, 1.2), np.array([200, 40, 30]))
    # left arm swinging, right arm holding a short bow
    paint(capsule(50, 76 + b, 44 - 3 * s, 96 + b, 4), skin)
    paint(ellipse(44 - 3 * s, 97 + b, 4.5, 4.5), skin_dk)
    bcx, bcy = 82 + 2 * s, 82 + b                  # bow arc centre
    br = np.hypot(u - bcx, v - bcy)
    limb = (np.abs(br - 22) < 2.2) & (u - bcx > 11)
    paint(limb, np.array([125, 80, 38]) + grain)
    paint(capsule(bcx + 11, bcy - 19, bcx + 11, bcy + 19, 0.6),
          np.array([225, 215, 190]))                # bowstring
    hx = bcx + 22
    paint(capsule(78, 76 + b, hx, 83 + b, 4), skin)
    paint(ellipse(hx, 82 + b, 4.5, 4.5), skin_dk)
    # ears (behind head), head and jaw
    paint(tri((53, 53 + b), (22, 42 + b), (53, 64 + b)), skin)
    paint(tri((75, 53 + b), (106, 42 + b), (75, 64 + b)), skin)
    paint(tri((50, 55 + b), (30, 46 + b), (50, 60 + b)), skin_dk * 0.85)
    paint(tri((78, 55 + b), (98, 46 + b), (78, 60 + b)), skin_dk * 0.85)
    paint(ellipse(64, 57 + b, 15, 13), skin)
    paint(ellipse(64, 63 + b, 13, 9), skin)
    # angry face
    for ex in (58, 70):
        paint(ellipse(ex, 55 + b, 3.6, 2.3), np.array([255, 215, 40]))
        paint(ellipse(ex, 55 + b, 1.3, 1.6), np.array([150, 0, 0]))
    paint(capsule(52, 49 + b, 61, 53 + b, 1.3), np.array([35, 60, 20]))
    paint(capsule(76, 49 + b, 67, 53 + b, 1.3), np.array([35, 60, 20]))
    paint(tri((64, 55 + b), (60.5, 62 + b), (67.5, 62 + b)), skin_dk)
    paint(ellipse(64, 66 + b, 7.5, 2.8), np.array([70, 12, 12]))
    for tx in (59.5, 64, 68.5):
        paint(tri((tx - 1.6, 64 + b), (tx + 1.6, 64 + b), (tx, 67.2 + b)),
              np.array([235, 228, 200]))

    # light from the upper left, then a dark outline for readability
    light = (1.12 - 0.3 * u / SPR - 0.1 * v / SPR)[..., None]
    img = img * light
    dil = mask.copy()
    dil[1:] |= mask[:-1]; dil[:-1] |= mask[1:]
    dil[:, 1:] |= mask[:, :-1]; dil[:, :-1] |= mask[:, 1:]
    outline = dil & ~mask
    img[outline] = [20, 32, 12]
    return np.clip(img, 0, 255), dil


class _Painter:
    """Shape helpers for drawing a monster sprite on an SPR x SPR canvas
    (u across, v down)."""

    def __init__(self, seed, grain=6):
        self.rng = np.random.default_rng(seed)
        self.u, self.v = np.meshgrid(np.arange(SPR), np.arange(SPR),
                                     indexing="ij")
        self.img = np.zeros((SPR, SPR, 3))
        self.mask = np.zeros((SPR, SPR), bool)
        self.grain = self.rng.normal(0, grain, size=(SPR, SPR, 1))

    def paint(self, region, color):
        self.img[:] = np.where(region[..., None], color, self.img)
        self.mask |= region

    def ellipse(self, cx, cy, rx, ry):
        return ((self.u - cx) / rx) ** 2 + ((self.v - cy) / ry) ** 2 <= 1

    def capsule(self, x0, y0, x1, y1, r):
        u, v = self.u, self.v
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((u - x0) * dx + (v - y0) * dy) /
                    (dx * dx + dy * dy + 1e-9), 0, 1)
        return (u - x0 - t * dx) ** 2 + (v - y0 - t * dy) ** 2 <= r * r

    def path(self, pts, r0, r1=None):
        """A thick curve through pts, tapering from radius r0 to r1."""
        r1 = r0 if r1 is None else r1
        out = np.zeros((SPR, SPR), bool)
        for i in range(len(pts) - 1):
            r = r0 + (r1 - r0) * (i + 0.5) / (len(pts) - 1)
            out |= self.capsule(*pts[i], *pts[i + 1], r)
        return out

    def tri(self, a, b, c):
        u, v = self.u, self.v

        def edge(p, q):
            return (u - q[0]) * (p[1] - q[1]) - (p[0] - q[0]) * (v - q[1])
        d1, d2, d3 = edge(a, b), edge(b, c), edge(c, a)
        neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        return ~(neg & pos)

    def finish(self, outline):
        """Light from the upper left, then a dark outline. -> (img, mask)"""
        u, v, mask = self.u, self.v, self.mask
        img = self.img * (1.12 - 0.3 * u / SPR - 0.1 * v / SPR)[..., None]
        dil = mask.copy()
        dil[1:] |= mask[:-1]; dil[:-1] |= mask[1:]
        dil[:, 1:] |= mask[:, :-1]; dil[:, :-1] |= mask[:, 1:]
        img[dil & ~mask] = outline
        return np.clip(img, 0, 255), dil


def draw_orc(phase):
    """A hulking grey-green orc in chain mail and iron pauldrons, levelling
    a crossbow at the viewer. phase in [0, 1) is the walk cycle."""
    P = _Painter(47)
    u, v, g = P.u, P.v, P.grain
    paint, ell, cap, tri = P.paint, P.ellipse, P.capsule, P.tri
    skin = np.array([92, 112, 66]) + g
    skin_dk = np.array([62, 78, 44]) + g
    iron = np.array([118, 118, 126]) + g
    leather = np.array([78, 52, 32]) + g
    s = math.sin(2 * math.pi * phase)
    b = -2.2 * abs(s)
    lift_l, lift_r = max(0.0, s) * 6, max(0.0, -s) * 6

    # legs in leather breeches, heavy boots
    for hip_x, foot_x, lift in ((53, 50 + 4 * s, lift_l),
                                (75, 78 - 4 * s, lift_r)):
        paint(cap(hip_x, 96 + b, foot_x, 116 - lift, 7.5), leather * 0.85)
        paint(ell(foot_x, 121 - lift, 10, 4.5), np.array([40, 30, 24]) + g)
    # chain-mail body (ring texture), leather belt, iron skull buckle
    body = ell(64, 76 + b, 27, 24)
    rings = (np.sin(u * 1.6) * np.sin((v - b) * 1.6) > 0.2)[..., None]
    paint(body, np.where(rings, iron, iron * 0.62))
    paint(body & (v >= 91 + b) & (v < 97 + b), leather * 0.7)
    paint(ell(64, 94 + b, 4, 3.5), np.array([205, 200, 180]))
    for ex in (62.4, 65.6):
        paint(ell(ex, 93.5 + b, 0.9, 0.9), np.array([30, 25, 20]))
    for fx in (52, 64, 76):                   # hanging leather tassets
        paint(tri((fx - 7, 97 + b), (fx + 7, 97 + b), (fx, 110 + b)),
              leather * (0.9 + 0.05 * (fx % 3)))
    # thick neck, then the arms coming forward to hold the crossbow
    paint(ell(64, 54 + b, 13, 8), skin_dk)
    paint(cap(38, 60 + b, 44, 84 + b, 7.5), skin)
    paint(cap(90, 60 + b, 84, 84 + b, 7.5), skin)
    for side in (-1, 1):                       # leather bracers
        paint(cap(64 + side * 21, 74 + b, 64 + side * 20, 82 + b, 7.8),
              leather)
    # pauldrons with spikes
    for cx in (38, 90):
        paint(ell(cx, 60 + b, 13, 9), iron * 1.08)
        paint(ell(cx, 63 + b, 13, 3.5) & (v > 62 + b), iron * 0.7)
        for sx in (-6, 0, 6):
            paint(tri((cx + sx - 2.5, 54 + b), (cx + sx + 2.5, 54 + b),
                      (cx + sx * 1.3, 45 + b)), np.array([150, 150, 158]))
    # crossbow seen nose-on: curved iron prod, string, wooden stock, bolt
    bow_y = 83 + b
    prod = (np.abs(v - (bow_y - 0.012 * (u - 64) ** 2)) < 2.4) & \
        (np.abs(u - 64) < 36)
    paint(prod, np.array([70, 70, 80]) + g)
    for side in (-1, 1):
        paint(cap(64 + side * 35, bow_y - 15, 64, bow_y + 4, 0.6),
              np.array([210, 200, 175]))
    paint((np.abs(u - 64) < 6) & (v > bow_y - 4) & (v < bow_y + 12),
          np.array([110, 70, 38]) + g)
    paint(ell(64, bow_y + 1, 3.5, 3.5), np.array([60, 60, 66]))
    paint(ell(64, bow_y + 1, 1.6, 1.6), np.array([215, 215, 225]))
    for hx in (46, 82):                        # fists on the stock
        paint(ell(hx + (6 if hx < 64 else -6), bow_y + 5, 6, 5.5), skin_dk)
    # ears swept back, head, heavy jaw with tusks
    paint(tri((52, 36 + b), (34, 30 + b), (52, 44 + b)), skin_dk)
    paint(tri((76, 36 + b), (94, 30 + b), (76, 44 + b)), skin_dk)
    paint(ell(64, 37 + b, 15, 14), skin)
    paint(ell(64, 46 + b, 15.5, 8.5), skin)
    paint((v >= 31 + b) & (v < 35 + b) & ell(64, 33 + b, 15, 5),
          skin_dk * 0.8)                       # brutish brow ridge
    for ex in (57.5, 70.5):
        paint(ell(ex, 37 + b, 3.4, 2.0), np.array([255, 120, 30]))
        paint(ell(ex, 37 + b, 1.2, 1.5), np.array([90, 0, 0]))
    paint(ell(64, 42 + b, 4.5, 3), skin_dk)    # flat nose
    for nx in (62, 66):
        paint(ell(nx, 43 + b, 1, 0.9), np.array([25, 30, 15]))
    paint(ell(64, 49 + b, 8.5, 2.2), np.array([50, 15, 12]))   # snarl
    for tx in (56.5, 71.5):                    # tusks jutting up
        paint(tri((tx - 2.3, 51 + b), (tx + 2.3, 51 + b),
                  (tx + (-1.5 if tx < 64 else 1.5), 41 + b)),
              np.array([235, 225, 190]))
    paint(cap(70, 30 + b, 74, 44 + b, 0.9), np.array([150, 70, 60]))  # scar
    # black topknot
    paint(ell(64, 23 + b, 4.5, 4), np.array([25, 22, 20]) + g * 0.5)
    paint(cap(64, 21 + b, 72, 14 + b, 2.2), np.array([25, 22, 20]) + g * 0.5)
    paint(ell(64, 26.5 + b, 3, 1.4), np.array([150, 120, 50]))   # band
    return P.finish([22, 26, 16])


def draw_minotaur(phase, swing=None):
    """A huge bull-headed minotaur with a double-bladed axe.

    phase: walk cycle [0, 1). swing: None to walk, else 0..1 through an
    attack (0-0.5 raising the axe overhead, 0.5-1 smashing it down)."""
    P = _Painter(71, grain=9)
    u, v, g = P.u, P.v, P.grain
    paint, ell, cap, tri, path = P.paint, P.ellipse, P.capsule, P.tri, P.path
    fur = np.array([92, 56, 32]) + g
    fur_dk = np.array([60, 36, 22]) + g
    hide = np.array([128, 84, 54]) + g * 0.7
    horn = np.array([228, 216, 182])
    wood = np.array([96, 62, 34]) + g * 0.6
    steel = np.array([160, 162, 170])
    if swing is None:
        s = math.sin(2 * math.pi * phase)
        b = -2.5 * abs(s)
    else:
        s, b = 0.0, 1.5 * math.sin(math.pi * swing)  # crouches into it
    lift_l, lift_r = max(0.0, s) * 6, max(0.0, -s) * 6

    # goat-like legs, cloven hooves
    for hip_x, knee_x, foot_x, lift in ((52, 49, 48 + 4 * s, lift_l),
                                        (76, 79, 80 - 4 * s, lift_r)):
        paint(path([(hip_x, 98 + b), (knee_x, 110 - lift * 0.5),
                    (foot_x, 121 - lift)], 9, 5.5), fur_dk)
        hoof = ell(foot_x, 124 - lift, 7, 3.6)
        paint(hoof, np.array([28, 24, 22]))
        paint(hoof & (np.abs(u - foot_x) < 0.8), np.array([5, 5, 5]))
    # loincloth and studded belt
    paint(tri((46, 92 + b), (82, 92 + b), (64, 113 + b)),
          np.array([110, 30, 25]) + g)
    paint((v >= 89 + b) & (v < 95 + b) & ell(64, 92 + b, 30, 8),
          np.array([55, 38, 25]) + g)
    for sx in range(42, 88, 8):
        paint(ell(sx, 92 + b, 1.4, 1.4), np.array([190, 185, 170]))
    # massive bare torso: pecs and abs shaded in
    paint(ell(64, 72 + b, 30, 22), hide)
    for side in (-1, 1):
        paint(ell(64 + side * 12, 64 + b, 12, 8) &
              (v > 66 + b), hide * 0.82)           # under-pec shadow
    for row in (76, 83):
        for side in (-1, 1):
            paint(ell(64 + side * 5, row + b, 4, 3), hide * 0.93)
    paint(cap(64, 60 + b, 64, 88 + b, 0.7), hide * 0.75)
    # shaggy hump of fur over the shoulders
    paint(ell(64, 52 + b, 36, 13), fur)
    shag = ell(64, 58 + b, 34, 8) & (v > 58 + b) & \
        ((np.sin(u * 0.9) * 3 + 60 + b) > v)
    paint(shag, fur)
    # left arm: hanging fist (or bracing in the swing)
    paint(path([(32, 56 + b), (24, 74 + b), (28, 92 + b)], 10, 8), fur)
    paint(ell(28, 95 + b, 8, 7), hide * 0.9)
    paint(cap(24, 82 + b, 32, 82 + b, 7.5), np.array([70, 50, 32]))  # cuff
    # right arm and the double axe
    if swing is None:
        hx, hy = 98 + 2 * s, 88 + b                # axe held at the side
        head_x, head_y, scale = 102 + 2 * s, 36 + b, 1.0
    elif swing < 0.5:                               # raising it overhead
        k = swing / 0.5
        hx, hy = 98 - 10 * k, 88 - 70 * k
        head_x, head_y, scale = 102 - 30 * k, 36 - 30 * k, 1.0 - 0.2 * k
    else:                                           # smashing down at you
        k = (swing - 0.5) / 0.5
        hx, hy = 88 - 18 * k, 18 + 74 * k
        head_x, head_y, scale = 72 - 6 * k, 6 + 92 * k, 0.8 + 0.7 * k
    paint(path([(96, 56 + b), ((96 + hx) / 2 + 6, (56 + b + hy) / 2),
                (hx, hy)], 10, 8), fur)
    paint(cap(hx, hy + 8, head_x, head_y - 10 * scale, 2.6), wood)  # haft
    paint(ell(hx, hy, 7.5, 6.5), hide * 0.9)        # fist on the haft
    for side in (-1, 1):                            # two crescent blades
        cx = head_x + side * 8 * scale
        blade = ell(cx + side * 6 * scale, head_y, 13 * scale, 15 * scale) & \
            ~ell(cx + side * 18 * scale, head_y, 9 * scale, 13 * scale) & \
            ((u - head_x) * side > 0)
        paint(blade, steel + g * 0.4)
        edge = blade & ~ell(cx + side * 4 * scale, head_y,
                            12 * scale, 13 * scale)
        paint(edge, np.array([225, 228, 235]))
    paint(ell(head_x, head_y, 4 * scale, 6 * scale), np.array([80, 80, 88]))
    # horns: thick at the skull, sweeping out and up to sharp tips
    for side in (-1, 1):
        pts = [(64 + side * 10, 21 + b), (64 + side * 24, 17 + b),
               (64 + side * 38, 15 + b), (64 + side * 47, 9 + b),
               (64 + side * 50, 2 + b)]
        paint(path(pts, 5, 1.2), horn * 0.9)
        paint(path(pts[2:], 3, 1.0), horn * 0.7)      # darker tips
        paint(path(pts[:3], 2, 1.5) & (v < 17 + b), horn)  # highlight
    # ears, then the long bull's head
    for side in (-1, 1):
        paint(ell(64 + side * 17, 25 + b, 7, 3.2), fur_dk)
        paint(ell(64 + side * 17, 25 + b, 4, 1.6), np.array([150, 90, 80]))
    paint(ell(64, 29 + b, 13, 15), fur)
    paint(ell(64, 18 + b, 9, 4) & (v < 18 + b), fur_dk)    # forelock
    paint(ell(64, 42 + b, 10.5, 8), np.array([140, 105, 85]) + g * 0.5)
    for nx in (60, 68):                                     # nostrils
        paint(ell(nx, 44 + b, 2.2, 1.6), np.array([30, 18, 14]))
    ring = np.abs(np.hypot(u - 64, v - (49 + b)) - 3.6) < 1.1
    paint(ring & (v > 47 + b), np.array([225, 185, 60]))    # nose ring
    for side in (-1, 1):                                    # angry red eyes
        paint(ell(64 + side * 7, 27 + b, 3.4, 2.2), np.array([255, 40, 20]))
        paint(ell(64 + side * 7, 27 + b, 1.4, 1.4), np.array([255, 220, 120]))
        paint(cap(64 + side * 3, 25 + b, 64 + side * 11, 22.5 + b, 1.4),
              fur_dk * 0.6)                                 # scowl
    return P.finish([18, 12, 8])


def _fire_colors(heat):
    """Map heat 0..1 to red -> orange -> yellow -> white-hot."""
    heat = np.clip(heat, 0, 1)[..., None]
    red = np.array([170, 25, 5])
    orange = np.array([255, 120, 10])
    yellow = np.array([255, 220, 80])
    white = np.array([255, 255, 235])
    c = np.where(heat < 0.4, red + (orange - red) * (heat / 0.4),
                 np.where(heat < 0.75,
                          orange + (yellow - orange) * ((heat - 0.4) / 0.35),
                          yellow + (white - yellow) * ((heat - 0.75) / 0.25)))
    return c


def draw_fireball(phase):
    """A flickering ball of flame. Returns (img, mask)."""
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    x, y = u - 63.5, v - 63.5
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    p = 2 * np.pi * phase
    edge = (42 + 3.5 * np.sin(5 * th + p) + 2.5 * np.sin(9 * th - 2 * p)
            + 2 * np.sin(13 * th + 3 * p))
    mask = r < edge
    heat = 1.15 - r / edge + 0.12 * np.sin(7 * th - p) * (r / edge)
    img = _fire_colors(heat)
    return np.clip(img, 0, 255), mask


def draw_burst(t):
    """Explosion at time fraction t (0 start .. 1 end). Returns (img, mask)."""
    rng = np.random.default_rng(int(t * 100) + 3)
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    x, y = u - 63.5, v - 63.5
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    radius = 18 + 44 * t
    ragged = radius * (1 + 0.18 * np.sin(7 * th + t * 9) + 0.1 * np.sin(13 * th))
    inner = radius * (0.85 * t ** 1.5)             # hollows out as it fades
    mask = (r < ragged) & (r > inner)
    heat = (1.2 - 0.9 * t) - 0.5 * (r / np.maximum(ragged, 1))
    heat = heat + rng.normal(0, 0.08, size=heat.shape)
    # sparks flying outward
    for _ in range(30):
        a, d = rng.random() * 2 * np.pi, radius * (0.9 + rng.random() * 0.5)
        sx, sy = 63.5 + np.cos(a) * d, 63.5 + np.sin(a) * d
        spark = (u - sx) ** 2 + (v - sy) ** 2 < 4
        mask |= spark
        heat = np.where(spark, 0.9 - 0.5 * t, heat)
    # thin out the flame as it dies
    mask &= rng.random(mask.shape) > t * 0.55
    return np.clip(_fire_colors(heat), 0, 255), mask


def draw_arrow(view, bolt=False):
    """Arrow seen from one of six view angles. Returns (img, mask).

    0 coming at you (head-on), 1/2 pointing left at 45/90 degrees,
    3/4 pointing right at 45/90 degrees, 5 flying away (fletching).
    bolt: a short, thick crossbow quarrel with a heavy head instead."""
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    x, y = u - 63.5, v - 63.5
    if bolt:                                           # shorter and stouter
        x, y = x * 1.35, y * 0.75
    img = np.zeros((SPR, SPR, 3))
    mask = np.zeros((SPR, SPR), bool)
    shaft_c = np.array([150, 105, 55])
    iron = np.array([175, 178, 185])
    feather = np.array([200, 35, 30])
    if bolt:
        shaft_c = np.array([85, 60, 40])
        iron = np.array([120, 122, 132])
        feather = np.array([45, 45, 50])

    def paint(region, color):
        img[:] = np.where(region[..., None], color, img)
        mask[:] = mask | region

    if view in (0, 5):
        if view == 5:                                  # fletching, from behind
            for a in (np.pi / 2, np.pi / 2 + 2.09, np.pi / 2 - 2.09):
                t = np.clip(x * np.cos(a) + y * np.sin(a), 0, 15)
                d = np.hypot(x - t * np.cos(a), y - t * np.sin(a))
                paint(d < 3, feather)
            paint(np.hypot(x, y) < 3, shaft_c * 0.7)
        else:                                          # point first
            for a in (np.pi / 2, np.pi / 2 + 2.09, np.pi / 2 - 2.09):
                t = np.clip(x * np.cos(a) + y * np.sin(a), 0, 9)
                d = np.hypot(x - t * np.cos(a), y - t * np.sin(a))
                paint(d < 1.5, feather * 0.6)
            paint(np.abs(x) + np.abs(y) < 10, iron * 0.75)
            paint(np.abs(x) + np.abs(y) < 4, iron * 1.2)
        return img, mask

    length = 104 if view in (2, 4) else 74             # foreshortening
    sgn = 1 if view in (3, 4) else -1                  # head to the right?
    xs = x * sgn                                       # head always at +xs
    half = length / 2
    paint((np.abs(y) <= 1.8) & (xs > -half) & (xs < half - 14), shaft_c)
    head = (xs >= half - 17) & (xs <= half) & \
        (np.abs(y) <= (half - xs) * 0.42)
    paint(head, iron)
    paint(head & (y < 0), iron * 1.15)                 # glint on the head
    for side in (-1, 1):                               # two swept vanes
        f = xs + half                                  # 0 at the nock
        vane = (f > 0) & (f < 22) & (y * side > 1) & \
            (y * side < 9 - f * 0.36)
        paint(vane, feather)
        paint(vane & (y * side < 3), feather * 0.7)
    return img, mask


def draw_dust(t):
    """A billowing cloud of stone dust at time fraction t (0 fresh .. 1
    settled): grows, softens and thins out. Returns (img, mask)."""
    rng = np.random.default_rng(int(t * 50) + 11)
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    dens = np.zeros((SPR, SPR))
    prng = np.random.default_rng(77)                # same puffs each frame
    for _ in range(14):
        a, r = prng.random() * 6.28, prng.random() ** 0.5
        cx = 64 + math.cos(a) * r * (18 + 26 * t)
        cy = 70 + math.sin(a) * r * (14 + 22 * t) - 10 * t
        rad = (12 + 10 * prng.random()) * (0.8 + 0.7 * t)
        dens += np.exp(-((u - cx) ** 2 + (v - cy) ** 2) / (2 * rad ** 2))
    dens = dens / dens.max() * (1.0 - 0.75 * t)
    mask = rng.random((SPR, SPR)) < np.clip(dens * 1.6 - 0.15, 0, 0.95)
    shade = (0.75 + 0.35 * np.clip(dens, 0, 1))[..., None]
    img = (np.array([150, 138, 120]) + rng.normal(0, 8, (SPR, SPR, 1))) * shade
    return np.clip(img, 0, 255), mask


def draw_potion(liquid, phase):
    """A round glass flask with a cork, filled with coloured liquid.
    phase animates rising bubbles and a sloshing surface."""
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    x = u - 63.5
    img = np.zeros((SPR, SPR, 3))
    mask = np.zeros((SPR, SPR), bool)
    liquid = np.array(liquid, float)

    def paint(region, color):
        img[:] = np.where(region[..., None] if np.ndim(color) == 1 or
                          np.shape(color)[-1] == 3 else region, color, img)
        mask[:] = mask | region

    cy, r = 86, 36
    body = (x ** 2 + (v - cy) ** 2) <= r * r
    neck = (np.abs(x) <= 10) & (v >= 36) & (v < 62)
    lip = (np.abs(x) <= 13) & (v >= 31) & (v < 38)
    cork = (np.abs(x) <= 8.5) & (v >= 16) & (v < 32)
    glass = body | neck
    # empty glass, then liquid below a sloshing surface line
    paint(glass, np.array([55, 62, 75]))
    level = 64 + 2.5 * np.sin(2 * np.pi * phase + x * 0.08)
    fill = glass & (v >= level)
    depth = np.clip((v - level) / (cy + r - level), 0, 1)[..., None]
    paint(fill, liquid * (1.15 - 0.55 * depth))
    paint(fill & (np.abs(v - level) < 1.5), np.minimum(liquid * 1.5 + 40, 255))
    # bubbles rising
    for i, bx in enumerate((-14, 6, 18, -4)):
        by = cy + r - 8 - ((phase + i * 0.27) % 1.0) * (cy + r - 8 - level)
        paint(((x - bx) ** 2 + (v - by) ** 2 <= 5) & fill,
              np.minimum(liquid * 1.6 + 60, 255))
    # glass rim, lip, cork, highlight
    rim = glass & ~((x ** 2 + (v - cy) ** 2 <= (r - 3) ** 2)
                    | ((np.abs(x) <= 7) & (v >= 36) & (v < 62)))
    paint(rim, np.array([170, 190, 205]))
    paint(lip, np.array([190, 205, 215]))
    paint(cork, np.array([150, 105, 60]) - (np.abs(x) * 3)[..., None])
    shine = ((x + 15) ** 2 + (v - 74) ** 2 <= 36) | \
            ((x + 22) ** 2 + (v - 88) ** 2 <= 10)
    paint(shine & body, np.array([245, 250, 255]))
    # outline
    dil = mask.copy()
    dil[1:] |= mask[:-1]; dil[:-1] |= mask[1:]
    dil[:, 1:] |= mask[:, :-1]; dil[:, :-1] |= mask[:, 1:]
    img[dil & ~mask] = [15, 15, 20]
    return np.clip(img, 0, 255), dil


POTION_COLORS = {POTION_HEALTH: (210, 25, 35), POTION_MANA: (140, 45, 220),
                 POTION_INVULN: (245, 205, 30)}


def _outline(img, mask):
    dil = mask.copy()
    dil[1:] |= mask[:-1]; dil[:-1] |= mask[1:]
    dil[:, 1:] |= mask[:, :-1]; dil[:, :-1] |= mask[:, 1:]
    img[dil & ~mask] = [12, 10, 8]
    return dil


def draw_torch(phase):
    """Wall torch in an iron sconce with a flickering flame."""
    rng = np.random.default_rng(int(phase * 100) + 50)
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    x = u - 63.5
    img = np.zeros((SPR, SPR, 3))
    mask = np.zeros((SPR, SPR), bool)
    grain = rng.normal(0, 6, size=(SPR, SPR, 1))

    def paint(region, color):
        img[:] = np.where(region[..., None], color, img)
        mask[:] = mask | region

    p = 2 * np.pi * phase
    # wooden handle with a pitch-soaked cloth wrap at the top
    handle = (np.abs(x - (v - 80) * 0.04) < 4.5) & (v >= 46) & (v < 116)
    paint(handle, np.array([110, 72, 38]) + grain)
    paint(handle & (v < 58), np.array([45, 32, 22]) + grain)
    # iron sconce: a cup around the handle and a wall plate below
    paint((np.abs(x) < 8.5) & (v >= 72) & (v < 80), np.array([70, 70, 76]))
    paint((np.abs(x) < 8.5) & (v >= 72) & (v < 74), np.array([120, 120, 128]))
    paint((np.abs(x) < 3) & (v >= 80) & (v < 104), np.array([58, 58, 64]))
    paint((np.abs(x) < 11) & (v >= 104) & (v < 110), np.array([66, 66, 72]))
    for rx in (-7, 7):
        paint((x - rx) ** 2 + (v - 107) ** 2 < 3, np.array([140, 140, 148]))
    # flame: a wavering teardrop, hottest at the core
    sway = 3.5 * np.sin(v * 0.18 + p) + 1.5 * np.sin(v * 0.41 - 2 * p)
    tip = 6 + 4 * np.sin(p) + 3 * np.sin(2 * p + 1)
    t = np.clip((52 - v) / (52 - tip), 0, 1)            # 0 base .. 1 tip
    width = 11 * np.sqrt(np.clip(1 - t, 0, 1)) * (0.6 + 0.4 * np.sin(t * np.pi))
    flame = (v <= 54) & (v >= tip) & (np.abs(x - sway * t) < width + 0.5)
    heat = 1.15 - np.abs(x - sway * t) / (width + 1) * 0.7 - t * 0.55
    paint(flame, _fire_colors(heat))
    for _ in range(4):                                    # embers
        ex, ey = rng.normal(0, 6), rng.uniform(tip - 8, 30)
        paint((x - ex) ** 2 + (v - ey) ** 2 < 2.5, np.array([255, 190, 80]))
    dil = _outline(img, mask & ~flame)
    return np.clip(img, 0, 255), dil | flame


def draw_lantern(phase):
    """Hanging iron lantern with a glowing candle behind glass."""
    rng = np.random.default_rng(int(phase * 100) + 90)
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    x = u - 63.5
    img = np.zeros((SPR, SPR, 3))
    mask = np.zeros((SPR, SPR), bool)
    iron = np.array([62, 60, 64]) + rng.normal(0, 4, size=(SPR, SPR, 1))

    def paint(region, color):
        img[:] = np.where(region[..., None], color, img)
        mask[:] = mask | region

    glow = 0.92 + 0.08 * np.sin(2 * np.pi * phase)
    # hook and chain
    ring = np.abs(np.hypot(x, v - 10) - 5) < 1.6
    paint(ring, iron)
    for cy in range(16, 30, 5):
        paint(np.abs(np.hypot(x, (v - cy) * 1.4) - 2.6) < 1.2, iron)
    # roof: a little iron pyramid with a finial
    roof = (v >= 30) & (v < 42) & (np.abs(x) < 6 + (v - 30) * 1.3)
    paint(roof, iron * 1.1)
    # glass body: warm glow brightest around the candle flame
    body = (v >= 42) & (v < 86) & (np.abs(x) < 18)
    r = np.hypot(x, (v - 62) * 0.8)
    heat = np.clip(1.0 - r / 30, 0, 1)
    glass = np.array([205, 135, 50]) + heat[..., None] * np.array([50, 110, 140])
    paint(body, glass * glow)
    flame = ((x / 3.2) ** 2 + ((v - 60) / 7) ** 2) <= 1
    paint(flame, np.array([255, 250, 220]))
    paint((np.abs(x) < 3.5) & (v >= 66) & (v < 80), np.array([235, 225, 200]))
    # iron frame over the glass, and the base
    frame = body & ((np.abs(x) > 15.5) | (np.abs(x) < 1.2) & (v > 80) |
                    (v < 45) | (v >= 83))
    paint(frame, iron)
    paint((v >= 86) & (v < 94) & (np.abs(x) < 20 - (v - 86) * 0.8), iron * 1.1)
    dil = _outline(img, mask)
    return np.clip(img, 0, 255), dil


def make_sprites():
    """Procedural fountain and well sprites.

    Returns (images, masks): images (kinds, frames, SPR x, SPR y, 3) uint8,
    masks (kinds, frames, SPR x, SPR y) bool, where True means opaque.
    """
    rng = np.random.default_rng(5)
    u, v = np.meshgrid(np.arange(SPR), np.arange(SPR), indexing="ij")
    x = u - 63.5                                  # horizontal offset
    grain = rng.normal(0, 7, size=(SPR, SPR, 1))

    def cylinder(r):
        """Round-surface lighting and block columns for a cylinder."""
        s = np.clip(x / r, -1, 1)
        light = 0.4 + 0.6 * np.sqrt(1 - s * s)
        light = light * (1.0 - 0.25 * np.clip(s, 0, 1))   # light from left
        ang = np.arcsin(s)
        return light[..., None], ang

    def stone_blocks(r, top, course, base):
        light, ang = cylinder(r)
        row = (v - top) // course
        col = np.floor((ang + np.pi / 2) * 4 + (row % 2) * 0.5)
        col_frac = (ang + np.pi / 2) * 4 + (row % 2) * 0.5 - col
        mortar = (((v - top) % course) < 2) | (col_frac < 0.06)
        tint = (np.sin(col * 7.1 + row * 3.3) * 10)[..., None]
        c = (np.array(base) + tint + grain) * light
        return np.where(mortar[..., None], c * 0.45, c)

    def wood(base=(105, 70, 40)):
        streak = (np.sin(v / 2.5 + np.sin(u / 7.0) * 3) * 12)[..., None]
        return np.array(base) + streak + grain * 0.6

    def ellipse(cx, cy, rx, ry):
        return ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2 <= 1

    def layer(img, mask, region, color):
        img[:] = np.where(region[..., None], color, img)
        mask |= region

    # ---------------- fountain (static parts)
    f_img = np.zeros((SPR, SPR, 3))
    f_mask = np.zeros((SPR, SPR), bool)
    layer(f_img, f_mask, (v >= 114) & (np.abs(x) < 58),
          stone_blocks(58, 114, 14, (120, 116, 108)))
    layer(f_img, f_mask, (v >= 80) & (v < 114) & (np.abs(x) < 52),
          stone_blocks(52, 80, 11, (135, 130, 120)))
    layer(f_img, f_mask, ellipse(63.5, 80, 56, 9),
          (np.array([170, 165, 155]) + grain) * cylinder(56)[0])
    layer(f_img, f_mask, ellipse(63.5, 80, 47, 6),
          np.array([40, 85, 130]) + grain)               # basin water
    layer(f_img, f_mask, (v >= 36) & (v < 82) & (np.abs(x) < 6),
          (np.array([150, 145, 135]) + grain) * cylinder(6)[0])
    bowl_w = 8 + (38 - v) * 1.5
    layer(f_img, f_mask, (v >= 28) & (v < 38) & (np.abs(x) < bowl_w),
          (np.array([140, 135, 125]) + grain) * cylinder(23)[0])
    layer(f_img, f_mask, ellipse(63.5, 28, 24, 4),
          (np.array([170, 165, 155]) + grain) * cylinder(24)[0])
    layer(f_img, f_mask, ellipse(63.5, 28, 19, 2.5),
          np.array([50, 100, 145]) + grain)
    layer(f_img, f_mask, (v >= 16) & (v < 28) & (np.abs(x) < 3),
          (np.array([150, 145, 135]) + grain) * cylinder(3)[0])
    layer(f_img, f_mask, ellipse(63.5, 15, 4, 4),
          (np.array([165, 160, 150]) + grain) * cylinder(4)[0])

    # ---------------- well (static parts)
    w_img = np.zeros((SPR, SPR, 3))
    w_mask = np.zeros((SPR, SPR), bool)
    posts = ((np.abs(x - 44) < 4) | (np.abs(x + 44) < 4)) & (v >= 16) & (v < 76)
    layer(w_img, w_mask, posts, wood((90, 58, 32)))
    layer(w_img, w_mask, (v >= 72) & (np.abs(x) < 50),
          stone_blocks(50, 72, 12, (115, 110, 100)))
    layer(w_img, w_mask, ellipse(63.5, 72, 53, 9),
          (np.array([150, 145, 135]) + grain) * cylinder(53)[0])
    layer(w_img, w_mask, ellipse(63.5, 72, 43, 6),
          np.array([8, 14, 24]) + grain * 0.3)            # dark deep water
    roof_hw = 8 + v * 2.1
    roof = (v < 24) & (np.abs(x) < roof_hw)
    shingle = ((v % 6) < 1) | (((u + (v // 6) % 2 * 5) % 10) < 1)
    roof_col = np.where(shingle[..., None], wood((55, 30, 20)),
                        wood((120, 55, 35)))
    layer(w_img, w_mask, roof, roof_col)
    layer(w_img, w_mask, (v >= 34) & (v < 38) & (np.abs(x) < 46),
          wood((80, 52, 30)))                             # windlass bar
    layer(w_img, w_mask, (v >= 34) & (v < 46) & (x >= 48) & (x < 51),
          np.array([70, 70, 75]) + grain)                 # crank
    layer(w_img, w_mask, (v >= 38) & (v < 55) & (np.abs(x) < 1),
          np.array([170, 150, 110]) + grain)              # rope
    b_hw = 8 - (v - 55) * 0.15
    bucket = (v >= 55) & (v < 66) & (np.abs(x) < b_hw)
    bands = (v == 57) | (v == 63)
    layer(w_img, w_mask, bucket,
          np.where(bands[..., None], np.array([60, 60, 65]), wood()))

    # ---------------- animated frames
    imgs = np.zeros((NUM_KINDS, SPRITE_FRAMES, SPR, SPR, 3), np.uint8)
    masks = np.zeros((NUM_KINDS, SPRITE_FRAMES, SPR, SPR), bool)
    for f in range(SPRITE_FRAMES):                 # goblin walk cycle
        g_img, g_mask = draw_goblin(f / SPRITE_FRAMES)
        imgs[GOBLIN, f] = g_img
        masks[GOBLIN, f] = g_mask
        hurt = g_img * [1.0, 0.35, 0.3] + [110, 20, 10]   # red flash
        imgs[GOBLIN_HURT, f] = np.clip(hurt, 0, 255)
        masks[GOBLIN_HURT, f] = g_mask
        imgs[FIREBALL, f], masks[FIREBALL, f] = draw_fireball(f / SPRITE_FRAMES)
        imgs[BURST, f], masks[BURST, f] = draw_burst(f / (SPRITE_FRAMES - 1))
        imgs[ARROW, f], masks[ARROW, f] = draw_arrow(f)
        imgs[BOLT, f], masks[BOLT, f] = draw_arrow(f, bolt=True)
        imgs[DUST, f], masks[DUST, f] = draw_dust(f / (SPRITE_FRAMES - 1))
        for kind, hurt_kind, (m_img, m_mask) in (
                (ORC, ORC_HURT, draw_orc(f / SPRITE_FRAMES)),
                (MINOTAUR, MINOTAUR_HURT, draw_minotaur(f / SPRITE_FRAMES))):
            imgs[kind, f], masks[kind, f] = m_img, m_mask
            imgs[hurt_kind, f] = np.clip(m_img * [1.0, 0.35, 0.3]
                                         + [110, 20, 10], 0, 255)
            masks[hurt_kind, f] = m_mask
        imgs[MINOTAUR_SWING, f], masks[MINOTAUR_SWING, f] = draw_minotaur(
            0.0, swing=f / (SPRITE_FRAMES - 1))
        for k, col in POTION_COLORS.items():
            imgs[k, f], masks[k, f] = draw_potion(col, f / SPRITE_FRAMES)
        imgs[TORCH, f], masks[TORCH, f] = draw_torch(f / SPRITE_FRAMES)
        imgs[LANTERN, f], masks[LANTERN, f] = draw_lantern(f / SPRITE_FRAMES)
    ts = np.linspace(0, 1, 400)
    for f in range(SPRITE_FRAMES):
        phase = f / SPRITE_FRAMES
        # fountain: streams fall from upper bowl, jet arcs from spout
        img, m = f_img.copy(), f_mask.copy()
        arcs = []
        for side in (-1, 1):
            arcs.append((63.5 + side * (23 + 19 * ts), 30 + 52 * ts ** 2))
            arcs.append((63.5 + side * 19 * ts, 13 - 8 * ts + 21 * ts ** 2))
        for ax, ay in arcs:
            dash = ((ts * 6 - phase) % 1.0) < 0.55
            for dx_ in (-1, 0, 1):
                xi = np.clip((ax + dx_).astype(int), 0, SPR - 1)
                yi = np.clip(ay.astype(int), 0, SPR - 1)
                col = np.where(dash[:, None], [190, 225, 255], [110, 165, 215])
                img[xi, yi] = col
                m[xi, yi] = True
        # ripples / glints on the basin water
        water = ellipse(63.5, 80, 46, 5.5)
        ring = np.sqrt((x / 46) ** 2 + ((v - 80) / 5.5) ** 2)
        rip = water & (((ring * 3 - phase) % 1.0) < 0.15)
        img[rip] = [120, 180, 225]
        glint = ellipse(63.5, 28, 18, 2) & (rng.random((SPR, SPR)) < 0.15)
        img[glint] = [200, 230, 255]
        imgs[FOUNTAIN, f] = np.clip(img, 0, 255)
        masks[FOUNTAIN, f] = m

        # well: faint shimmering glints on the dark water
        img = w_img.copy()
        glint = ellipse(63.5, 72, 40, 5) & (rng.random((SPR, SPR)) < 0.03)
        img[glint] = [70, 100, 130]
        imgs[WELL, f] = np.clip(img, 0, 255)
        masks[WELL, f] = w_mask
    return imgs, masks


def reachable(solid, sx, sy):
    """Flood fill open cells from (sx, sy); returns a bool array."""
    seen = np.zeros_like(solid, dtype=bool)
    stack = [(sx, sy)]
    seen[sx, sy] = True
    while stack:
        x, y = stack.pop()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if not solid[nx, ny] and not seen[nx, ny]:
                seen[nx, ny] = True
                stack.append((nx, ny))
    return seen


def place_features(grid, rng, px, py, count=NUM_FEATURES):
    """Put fountains/wells in random open cells, away from the spawn and
    each other, never sealing off any part of the maze."""
    sx, sy = int(px), int(py)
    cells = [(x, y) for x in range(1, MAP_W - 1) for y in range(1, MAP_H - 1)
             if grid[x, y] == 0 and max(abs(x - sx), abs(y - sy)) > 1
             and (x, y) not in RESERVED]
    kinds = [FOUNTAIN, WELL, int(rng.integers(0, 2))]
    rng.shuffle(kinds)
    open_count = (grid == 0).sum()
    for _ in range(500):
        pick = [cells[i] for i in rng.choice(len(cells), count, replace=False)]
        if any(abs(a[0] - b[0]) + abs(a[1] - b[1]) < 4
               for i, a in enumerate(pick) for b in pick[i + 1:]):
            continue
        solid = grid > 0
        for x, y in pick:
            solid[x, y] = True
        if reachable(solid, sx, sy).sum() == open_count - count:
            return [(x + 0.5, y + 0.5, kinds[i % 3])
                    for i, (x, y) in enumerate(pick)]
    return []


# ---------------------------------------------------------------- monsters
class Monster:
    """A goblin, orc or minotaur (see MONSTERS).

    Goblins and orcs wander cell to cell (they can't climb raised blocks or
    pass fountains, rarely double back, pause now and then) and stand and
    shoot when they see the player. A minotaur hunts the player down by
    the shortest path and swings its axe when in reach. None ever steps
    into the player's cell."""

    def __init__(self, cx, cy, rng, kind="goblin"):
        self.rng = rng
        self.kind = kind
        self.stats = MONSTERS[kind]
        self.cell = (cx, cy)
        self.prev = None
        self.target = None
        self.x, self.y = cx + 0.5, cy + 0.5
        self.z = 0.0                # ground height under it (minotaurs
        self.pause = 0.0            # stride through pits and over blocks)
        self.phase = 0.0
        self.hp = self.stats["hp"]
        self.hurt = 0.0             # red-flash timer
        self.sight = 0.0            # how long it has seen the player
        self.reload = 0.0
        self.want_shot = False
        self.swing = -1.0           # minotaur: time into its axe swing
        self.want_strike = False    # minotaur: the axe is coming down now
        self.chatter = 1.0 + rng.random() * 4.0     # seconds to next noise

    def respawn(self, cx, cy, kind=None):
        self.__init__(cx, cy, self.rng, kind or self.kind)

    @property
    def cells(self):
        """Cells it occupies (current, plus the one it's entering)."""
        return {self.cell} | ({self.target} if self.target else set())

    def update(self, dt, walkable, player_cells, sees_player=False,
               chase=None, player=None):
        """chase(cell) -> next cell toward the player (minotaurs);
        player = (x, y) of the player."""
        self.hurt = max(0.0, self.hurt - dt)
        self.reload = max(0.0, self.reload - dt)
        if self.kind == "minotaur":
            if self._melee(dt, sees_player, player):
                return
        elif sees_player:
            # stand and shoot: aim for a moment, then fire every reload
            self.sight += dt
            self.phase = 0.0
            if self.sight >= GOBLIN_REACTION and self.reload <= 0:
                lo, hi = self.stats["reload"]
                self.reload = lo + self.rng.random() * (hi - lo)
                self.want_shot = True
            return
        self.sight = 0.0
        if self.pause > 0:
            self.pause -= dt
            self.phase = 0.0
            return
        if self.target is None:
            step = chase(self.cell) if chase else None
            if step == self.cell:                    # a door is opening
                self.pause, self.phase = 0.15, 0.0
                return
            if step is not None and step not in player_cells and \
                    not walkable(*step):
                step = None                          # someone's in the way
            if step is not None:                     # hunting the player
                if step in player_cells:             # right next to you
                    self.phase = 0.0
                    return
                self.target = step
            else:
                if chase is not None and self.rng.random() < 0.5:
                    self.pause = 0.3                 # path blocked: wait
                    return
                cx, cy = self.cell
                opts = [(cx + dx, cy + dy) for dx, dy in
                        ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if walkable(cx + dx, cy + dy)
                        and (cx + dx, cy + dy) not in player_cells]
                if not opts:
                    self.pause = 0.4
                    return
                forward = [c for c in opts if c != self.prev]
                if forward and self.rng.random() < 0.9:
                    opts = forward
                if self.rng.random() < 0.12:        # stop and look around
                    self.pause = 0.6 + self.rng.random() * 1.6
                self.target = opts[self.rng.integers(len(opts))]
                if self.pause > 0:
                    return
        if self.target in player_cells and self.target != self.cell:
            self.target = self.cell                  # player got in the way:
            self.pause = 0.25                        # back off to its cell
        tx, ty = self.target[0] + 0.5, self.target[1] + 0.5
        dx, dy = tx - self.x, ty - self.y
        d = math.hypot(dx, dy)
        step = self.stats["speed"] * dt
        self.phase = (self.phase + step / self.stats["stride"]) % 1.0
        if d <= step:
            self.x, self.y = tx, ty
            self.prev, self.cell, self.target = self.cell, self.target, None
        else:
            self.x += dx / d * step
            self.y += dy / d * step

    def _melee(self, dt, sees_player, player):
        """Minotaur axe attack. Returns True while busy swinging."""
        if self.swing >= 0:
            before = self.swing
            self.swing += dt
            if before < MINO_WINDUP <= self.swing:
                self.want_strike = True              # the blow lands now
            if self.swing >= MINO_WINDUP + MINO_STRIKE:
                self.swing = -1.0
                self.reload = MINO_COOLDOWN
            self.phase = 0.0
            return True
        if (sees_player and player is not None and self.reload <= 0
                and math.hypot(player[0] - self.x, player[1] - self.y)
                < MINO_REACH):
            self.swing = 0.0
            self.phase = 0.0
            return True
        return False

    @property
    def swinging(self):
        return self.swing >= 0

    def sprite(self):
        st = self.stats
        if self.swing >= 0:
            kind = MINOTAUR_SWING
            frame = min(SPRITE_FRAMES - 1, int(
                self.swing / (MINO_WINDUP + MINO_STRIKE) * SPRITE_FRAMES))
        else:
            kind = st["hurt"] if self.hurt > 0 else st["kind"]
            frame = int(self.phase * SPRITE_FRAMES)
        return (self.x, self.y, kind, frame, self.z, st["size"], id(self))


Goblin = Monster            # the original name


def free_goblin_cells(solid, blocks, px, py, taken=()):
    """Open floor cells far from the player for a goblin to (re)spawn."""
    return [(x, y) for x in range(1, MAP_W - 1) for y in range(1, MAP_H - 1)
            if not solid[x, y] and not blocks[x, y] and (x, y) not in taken
            and abs(x + 0.5 - px) + abs(y + 0.5 - py) >= 8
            and (x, y) not in RESERVED]


def spawn_goblins(grid, solid, blocks, rng, px, py, n=NUM_GOBLINS):
    """Place goblins on open floor, far from the player (and apart)."""
    cells = free_goblin_cells(solid, blocks, px, py)
    picks = rng.choice(len(cells), min(n, len(cells)), replace=False)
    return [Monster(*cells[i], rng) for i in picks]


class Fireball:
    def __init__(self, x, y, dx, dy, z, slope=0.0):
        self.x, self.y, self.dx, self.dy, self.z = x, y, dx, dy, z
        self.slope = slope          # height change per cell travelled
        self.age = 0.0

    def sprite(self):
        f = int(self.age * 20) % SPRITE_FRAMES
        return (self.x, self.y, FIREBALL, f,
                self.z - FIREBALL_SIZE / 2, FIREBALL_SIZE)


class Potion:
    def __init__(self, kind, cx, cy, z, rng):
        self.kind, self.z = kind, z
        self.x, self.y = cx + 0.5, cy + 0.5
        self.bob = rng.random() * 6.28
        self.gone = 0.0             # > 0: picked up, counting to respawn

    def sprite(self, t):
        f = int((t * 1.5 + self.bob) * SPRITE_FRAMES) % SPRITE_FRAMES
        z = self.z + 0.03 + 0.03 * math.sin(t * 3 + self.bob)
        return (self.x, self.y, self.kind, f, z, POTION_SIZE)


def potion_cells(solid, blocks, px, py, taken):
    """Free cells for a potion: open floor or block tops, not the spawn."""
    return [(x, y) for x in range(1, MAP_W - 1) for y in range(1, MAP_H - 1)
            if not solid[x, y] and (x, y) not in taken
            and (x, y) != (int(px), int(py)) and (x, y) not in RESERVED]


def place_potions(solid, blocks, rng, px, py):
    potions, taken = [], set()
    for kind, n in NUM_POTIONS.items():
        for _ in range(n):
            cells = potion_cells(solid, blocks, px, py, taken)
            cx, cy = cells[rng.integers(len(cells))]
            taken.add((cx, cy))
            potions.append(Potion(kind, cx, cy,
                                  BLOCK_H if blocks[cx, cy] else 0.0, rng))
    return potions


class Arrow:
    """Goblin arrow or orc crossbow bolt: flies at the spot the player was
    when it was loosed. dmg: (low, high) health it takes on a hit."""

    def __init__(self, x, y, z, tx, ty, tz, bolt=False, dmg=HIT_DAMAGE):
        d = math.hypot(tx - x, ty - y) or 1e-6
        self.dx, self.dy = (tx - x) / d, (ty - y) / d
        self.x, self.y, self.z = x, y, z
        self.kind = BOLT if bolt else ARROW
        self.speed = BOLT_SPEED if bolt else ARROW_SPEED
        self.dmg = dmg
        self.vz = (tz - z) / (d / self.speed)       # slight up/down slope
        self.age = 0.0

    def sprite(self, view_dx, view_dy):
        # pick the drawing that matches how we see the arrow
        across = view_dx * self.dy - view_dy * self.dx  # >0: heading right
        toward = view_dx * self.dx + view_dy * self.dy  # >0: flying away
        a = abs(across)
        if a < 0.38:
            f = 5 if toward > 0 else 0
        elif a < 0.85:
            f = 3 if across > 0 else 1
        else:
            f = 4 if across > 0 else 2
        return (self.x, self.y, self.kind, f, self.z - ARROW_SIZE / 2,
                ARROW_SIZE)


class Burst:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
        self.age = 0.0

    def sprite(self):
        f = min(SPRITE_FRAMES - 1, int(self.age / BURST_TIME * SPRITE_FRAMES))
        return (self.x, self.y, BURST, f,
                max(0.0, self.z - BURST_SIZE / 2), BURST_SIZE)


class Dust:
    """A puff of stone dust drifting out of the secret door."""

    def __init__(self, x, y, z, vx, vy, size):
        self.x, self.y, self.z = x, y, z
        self.vx, self.vy = vx, vy
        self.size = size
        self.age = 0.0
        self.life = 1.1 + 0.5 * size

    def sprite(self):
        k = self.age / self.life
        f = min(SPRITE_FRAMES - 1, int(k * SPRITE_FRAMES))
        size = self.size * (0.7 + 0.6 * k)
        return (self.x, self.y, DUST, f, max(0.0, self.z - size * 0.4), size)


# ---------------------------------------------------------------- numba
# Optional compiled renderer. Each kernel does per pixel (or per column) in
# one tight loop what the NumPy code does with many whole-array passes, and
# runs columns in parallel across CPU cores. Without numba installed the
# game falls back to the NumPy renderer, which draws the same picture.
try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:                       # pip install numba
    HAVE_NUMBA = False

USE_NUMBA = True            # use the compiled renderer when available (N)
LIGHT_SHIFT = (FTEX // LIGHT_RES).bit_length() - 1   # texel -> light cell

if HAVE_NUMBA:
    _JIT = dict(cache=True, nogil=True, error_model="numpy")

    @njit(**_JIT)
    def nb_torch_shadow(fall, X, Y, occ, x, y, steps):
        """Zero the carried torch's light wherever a wall blocks the line
        back to the player (same sampling as the NumPy version)."""
        for i in range(fall.shape[0]):
            for j in range(fall.shape[1]):
                if fall[i, j] <= 0:
                    continue
                px, py = X[i, j], Y[i, j]
                for k in range(1, steps):
                    s = k / steps
                    if occ[int(x + (px - x) * s), int(y + (py - y) * s)]:
                        fall[i, j] = 0
                        break

    @njit(inline="always", **_JIT)
    def _nb_light(L, x, y):
        lx = np.int32(x * np.float32(LIGHT_RES)) & LIGHT_MASK
        ly = np.int32(y * np.float32(LIGHT_RES)) & LIGHT_MASK
        return L[(lx << 8) | ly]

    @njit(parallel=True, **_JIT)
    def nb_frame(frame, atlas, L, top, line_h, wall_base, hz,
                 row_dist, row_fr, ceil_dist, ceil_fr, ceil_plain, textured,
                 px, py, rdx, rdy, floor_off, ceil_off):
        """Walls, floor and ceiling in one pass: one atlas lookup a pixel."""
        W, H = frame.shape
        apx = np.float32(px * FTEX)
        apy = np.float32(py * FTEX)
        tmask = FTEX - 1
        for x in prange(W):
            t = top[x]
            lh = line_h[x]
            base = wall_base[x]
            sc = np.float32(TEX) / lh
            ax = rdx[x]
            ay = rdy[x]
            for y in range(H):
                yr = np.float32(y) - t
                if yr >= 0 and yr < lh:                       # wall
                    frame[x, y] = atlas[base + (np.int32(yr * sc) & (TEX - 1))]
                    continue
                if y < hz:
                    if not textured:                          # plain ceiling
                        frame[x, y] = atlas[ceil_plain[y]]
                        continue
                    d = ceil_dist[y] * np.float32(FTEX)
                    fr = ceil_fr[y]
                    off = ceil_off
                else:                                         # floor
                    d = row_dist[y - hz] * np.float32(FTEX)
                    fr = row_fr[y - hz]
                    off = floor_off
                ix = np.int32(apx + d * ax)
                iy = np.int32(apy + d * ay)
                li = (((ix >> LIGHT_SHIFT) & LIGHT_MASK) << 8) | \
                    ((iy >> LIGHT_SHIFT) & LIGHT_MASK)
                lv = np.int32(L[li] * fr)
                frame[x, y] = atlas[((lv << (2 * FTEX_BITS))
                                     | ((ix & tmask) << FTEX_BITS)
                                     | (iy & tmask)) + off]

    @njit(parallel=True, **_JIT)
    def nb_cast(grid, blocks, pits, columns, thin, door_open,
                track, track_pits, track_cols, track_thin, px, py, rdx, rdy,
                dist, side_o, tex_id_o, tex_x_o,
                face_d, face_u, face_s, nface, bs_in, bs_out, nbs,
                seg_in, seg_out, seg_type, seg_side, seg_u, nseg,
                win_hit, win_dist, win_u):
        """The DDA, one column at a time (same outputs as Renderer.cast)."""
        W = rdx.shape[0]
        MF = face_d.shape[0]
        NS = bs_in.shape[0]
        MS = seg_in.shape[0]
        ipx = int(px)
        ipy = int(py)
        start_blk = blocks[ipx, ipy]
        start_pit = pits[ipx, ipy]
        start_thin = thin[ipx, ipy] > 0
        two_pi = 2 * np.pi
        for x in prange(W):
            ax = rdx[x]
            ay = rdy[x]
            ddx = np.float32(1e30) if ax == 0 else abs(np.float32(1.0) / ax)
            ddy = np.float32(1e30) if ay == 0 else abs(np.float32(1.0) / ay)
            mx = ipx
            my = ipy
            stx = -1 if ax < 0 else 1
            sty = -1 if ay < 0 else 1
            sdx = (px - mx) * ddx if ax < 0 else (mx + 1.0 - px) * ddx
            sdy = (py - my) * ddy if ay < 0 else (my + 1.0 - py) * ddy
            side = 0
            hit = False
            nf = 0
            nb = 0
            ns = 0
            prev_blk = start_blk
            if track and start_blk:
                bs_in[0, x] = 0.0
            prev_pit = start_pit
            if track_pits and start_pit:
                seg_in[0, x] = 0.0
                seg_type[0, x] = start_pit
            prev_thin = start_thin
            jamb = False
            col_hit = False
            col_dist = np.float32(0.0)
            col_u = 0
            col_tex = 0
            for _ in range(MAX_DDA_STEPS):
                if hit:
                    break
                go_x = sdx < sdy
                enter = sdx if go_x else sdy
                if go_x:
                    sdx += ddx
                    mx += stx
                    side = 0
                else:
                    sdy += ddy
                    my += sty
                    side = 1
                mx = min(max(mx, 0), MAP_W - 1)
                my = min(max(my, 0), MAP_H - 1)
                is_wall = grid[mx, my] > 0
                if is_wall:
                    hit = True
                s_ = 0 if go_x else 1
                if track_thin:
                    if is_wall and prev_thin:
                        jamb = True
                    th = thin[mx, my]
                    if (not is_wall) and th > 0:
                        tt = (mx + 0.5 - px) / ax
                        hy = py + tt * ay
                        inside = tt > 0 and np.floor(hy) == my
                        frac = hy - my
                        if th == THIN_DOOR:
                            op = door_open[mx, my]
                            if inside and frac >= op:
                                col_hit = True
                                col_dist = np.float32(tt)
                                u = np.int32((frac - op) * TEX)
                                col_u = min(max(u, 0), TEX - 1)
                                col_tex = DOOR_TEX
                                side = 0
                                hit = True
                        elif th == THIN_WINDOW and inside and not win_hit[x]:
                            win_hit[x] = True
                            win_dist[x] = np.float32(tt)
                            u = np.int32(frac * TEX)
                            win_u[x] = min(max(u, 0), TEX - 1)
                    prev_thin = th > 0
                if track:
                    blk = blocks[mx, my]
                    new = blk and (not prev_blk) and (not is_wall)
                    if prev_blk and not blk:                  # span ends
                        if nb < NS:
                            bs_out[nb, x] = enter
                        nb += 1
                    if new:
                        if nb < NS:
                            bs_in[nb, x] = enter
                        if nf < MF:                           # visible face
                            hx = py + enter * ay if s_ == 0 else px + enter * ax
                            u = np.int32((hx - np.floor(hx)) * TEX)
                            if (s_ == 0 and ax > 0) or (s_ == 1 and ay < 0):
                                u = TEX - 1 - u
                            face_d[nf, x] = enter
                            face_u[nf, x] = u
                            face_s[nf, x] = s_
                            nf += 1
                    prev_blk = blk
                if track_pits:
                    pt = pits[mx, my]
                    if prev_pit > 0 and pt == 0:              # far pit wall
                        if ns < MS:
                            hx = py + enter * ay if s_ == 0 else px + enter * ax
                            u = np.int32((hx - np.floor(hx)) * TEX)
                            if (s_ == 0 and ax > 0) or (s_ == 1 and ay < 0):
                                u = TEX - 1 - u
                            seg_out[ns, x] = enter
                            seg_side[ns, x] = s_
                            seg_u[ns, x] = u
                            ns += 1
                    if prev_pit == 0 and pt > 0:
                        if ns < MS:
                            seg_in[ns, x] = enter
                            seg_type[ns, x] = pt
                    prev_pit = pt
                if track_cols and (not is_wall) and columns[mx, my]:
                    ox = px - (mx + 0.5)
                    oy = py - (my + 0.5)
                    a = ax * ax + ay * ay
                    b = 2 * (ox * ax + oy * ay)
                    c = ox * ox + oy * oy - COLUMN_R * COLUMN_R
                    disc = b * b - 4 * a * c
                    if disc >= 0:
                        tt = (-b - np.sqrt(disc)) / (2 * a)
                        if tt > 0:
                            hx = ox + tt * ax
                            hy = oy + tt * ay
                            ang = np.arctan2(hy, hx) % two_pi
                            col_hit = True
                            col_dist = np.float32(tt)
                            col_u = np.int32(ang * (TEX / two_pi)) % TEX
                            col_tex = COLUMN_TEX
                            hit = True
            d = sdx - ddx if side == 0 else sdy - ddy
            d = max(d, 1e-4)
            wxh = py + d * ay if side == 0 else px + d * ax
            wxh -= np.floor(wxh)
            tx = np.int32(wxh * TEX)
            if (side == 0 and ax > 0) or (side == 1 and ay < 0):
                tx = TEX - 1 - tx
            tid = np.int32(grid[mx, my])
            if track_thin and jamb:
                tid = JAMB_TEX
            if col_hit:
                d = max(np.float64(col_dist), 1e-4)
                tx = col_u
                tid = col_tex
            dist[x] = d
            side_o[x] = side
            tex_id_o[x] = tid
            tex_x_o[x] = tx
            nface[x] = nf
            nbs[x] = nb
            nseg[x] = ns

    @njit(inline="always", **_JIT)
    def _nb_fog(d):
        return np.float32(LEVEL_SCALE) / (np.float32(1.0) + np.float32(FOG_K) * d)

    @njit(parallel=True, **_JIT)
    def nb_blocks(frame, depth, hz, cz, proj, r_low, top_dist, top_fr,
                  face_d, face_u, face_s, nmax, bs_in, bs_out, nspan,
                  L, wall_flat, top_flat, n_ids, px, py, rdx, rdy):
        """Raised blocks: a top if the ray reaches BLOCK_H inside a block
        span, else the nearest side face whose height band it crosses."""
        W, H = frame.shape
        ka = np.float32((cz - BLOCK_H) * proj)
        kb = np.float32(cz * proj)
        fcz = np.float32(cz)
        fproj = np.float32(proj)
        fpx = np.float32(px)
        fpy = np.float32(py)
        tmask = FTEX - 1
        for x in prange(W):
            ax = rdx[x]
            ay = rdy[x]
            for r in range(H - hz):
                y = hz + r
                td = top_dist[r]
                top = False
                for k in range(nspan):
                    if td >= bs_in[k, x] and td < bs_out[k, x]:
                        top = True
                        break
                if top:
                    wx = fpx + td * ax
                    wy = fpy + td * ay
                    tx = np.int32(wx * np.float32(FTEX)) & tmask
                    ty = np.int32(wy * np.float32(FTEX)) & tmask
                    lv = np.int32(_nb_light(L, wx, wy) * top_fr[r])
                    frame[x, y] = top_flat[lv * (FTEX * FTEX) + tx * FTEX + ty]
                    depth[x, y] = td
                    continue
                rr = r_low[r]
                for j in range(nmax):
                    e = face_d[j, x]
                    a = ka / e
                    b = kb / e
                    if rr >= a and rr < b:
                        z = fcz - rr * e / fproj
                        tv = np.int32((np.float32(BLOCK_H) - z)
                                      * np.float32(16 / BLOCK_H))
                        tv = min(max(tv, 0), 15)
                        lv = np.int32(_nb_light(
                            L, fpx + (e - np.float32(0.03)) * ax,
                            fpy + (e - np.float32(0.03)) * ay) * _nb_fog(e))
                        frame[x, y] = wall_flat[
                            (((lv * n_ids + 2) * 2 + face_s[j, x]) * TEX
                             + face_u[j, x]) * TEX + tv]
                        depth[x, y] = e
                        break

    @njit(parallel=True, **_JIT)
    def nb_pits(frame, hz, cz, proj, r_low, row_dist_unit,
                seg_in, seg_out, seg_type, seg_side, seg_u, nmax,
                dry_dist, dry_fr, liq_dist, liq_fr,
                L, wall_flat, pit_floor_flat, water_flat, slime_flat,
                n_ids, px, py, rdx, rdy, fi):
        """Sunken tiles: the pit floor / liquid, or the pit's far wall."""
        W, H = frame.shape
        fcz = np.float32(cz)
        fproj = np.float32(proj)
        fpx = np.float32(px)
        fpy = np.float32(py)
        for x in prange(W):
            ax = rdx[x]
            ay = rdy[x]
            for r in range(H - hz):
                df = row_dist_unit[r] * fcz
                k = -1
                for j in range(nmax):
                    if df >= seg_in[j, x] and df < seg_out[j, x]:
                        k = j
                if k < 0:
                    continue
                y = hz + r
                typ = seg_type[k, x]
                exit_d = seg_out[k, x]
                zp = np.float32(-PIT_DEPTH) if typ == PIT_DRY \
                    else np.float32(LIQUID_Z)
                dp = row_dist_unit[r] * (fcz - zp)
                if dp < exit_d:                               # floor / liquid
                    if typ == PIT_DRY:
                        d = dry_dist[r]
                        fr = dry_fr[r] * np.float32(0.8)
                        size = FTEX
                    else:
                        d = liq_dist[r]
                        fr = liq_fr[r]
                        size = LTEX
                    wx = fpx + d * ax
                    wy = fpy + d * ay
                    tx = np.int32(wx * np.float32(size)) & (size - 1)
                    ty = np.int32(wy * np.float32(size)) & (size - 1)
                    lvl = np.int32(_nb_light(L, wx, wy) * fr)
                    if typ == PIT_DRY:
                        frame[x, y] = pit_floor_flat[
                            lvl * size * size + tx * size + ty]
                    else:
                        i = (lvl * LIQUID_FRAMES * size * size
                             + fi * LTEX * LTEX + tx * size + ty)
                        frame[x, y] = water_flat[i] if typ == PIT_WATER \
                            else slime_flat[i]
                else:                                         # far pit wall
                    e = exit_d
                    z = fcz - r_low[r] * e / fproj
                    tv = np.int32(-z * np.float32(16 / PIT_DEPTH))
                    tv = min(max(tv, 0), 15) + 16
                    lv = np.int32(_nb_light(
                        L, fpx + (e - np.float32(0.03)) * ax,
                        fpy + (e - np.float32(0.03)) * ay)
                        * _nb_fog(e) * np.float32(0.6))
                    frame[x, y] = wall_flat[
                        (((lv * n_ids + 2) * 2 + seg_side[k, x]) * TEX
                         + seg_u[k, x]) * TEX + tv]

    @njit(**_JIT)
    def nb_sprite(frame, depth_buf, zbuf, img, mask, x0, x1, y0, y1,
                  left, top, scale, depth, lit, m0, m1, m2, rs, gs, bs):
        """Blit one billboard: wall/block/sprite depth tests, lighting,
        pack to the display format, record depth. Returns pixels drawn."""
        drawn = 0
        for x in range(x0, x1):
            if not depth < zbuf[x]:
                continue
            tu = min(max(np.int32((x + 0.5 - left) * scale), 0), SPR - 1)
            for y in range(y0, y1):
                tv = min(max(np.int32((y + 0.5 - top) * scale), 0), SPR - 1)
                if not mask[tu, tv] or not depth < depth_buf[x, y]:
                    continue
                r = np.float32(img[tu, tv, 0])
                g = np.float32(img[tu, tv, 1])
                b = np.float32(img[tu, tv, 2])
                if lit:
                    r = min(r * m0, np.float32(255))
                    g = min(g * m1, np.float32(255))
                    b = min(b * m2, np.float32(255))
                frame[x, y] = (np.uint32(np.uint8(r)) << rs) | \
                    (np.uint32(np.uint8(g)) << gs) | (np.uint32(np.uint8(b)) << bs)
                depth_buf[x, y] = depth
                drawn += 1
        return drawn


# ---------------------------------------------------------------- renderer
class Renderer:
    """Draws the 3D view into a (W, H, 3) array.

    scale=1 renders the full 800x500 view; scale=2 renders 400x250 (a
    quarter of the pixels, roughly 3x faster) to be scaled up on screen.
    `share` reuses another renderer's textures so switching is instant."""

    def __init__(self, scale=1, share=None, shifts=(16, 8, 0), size=None):
        """shifts: bit positions of red, green, blue in a 32-bit pixel
        (the display surface's format, so frames blit without conversion).
        size: (W, H) to render at any resolution (the GPU path raycasts at
        the window's real size); scale is then derived from it."""
        if size is not None:
            self.W, self.H = int(size[0]), int(size[1])
            scale = SCREEN_W / self.W
        else:
            self.W, self.H = SCREEN_W // scale, VIEW_H // scale
        self.scale = scale
        self.proj = PROJ / scale
        self.shifts = tuple(shifts)
        self.camera_x = (2.0 * np.arange(self.W) / self.W - 1.0
                         ).astype(np.float32)
        self.rows = np.arange(self.H, dtype=np.float32)[None, :]
        # the frame is one packed 32-bit pixel per entry (faster to fill
        # and to copy to the screen than separate R, G, B bytes)
        self.frame = np.empty((self.W, self.H), np.uint32)

        # The horizon row moves when you look up/down (Doom-style y-shear).
        # Per-row tables are built for the most rows that can ever be below
        # (or above) the horizon, and sliced to the current horizon.
        half0 = self.H // 2
        self.max_shift = int(PITCH_MAX * self.H)
        n_low = self.H - (half0 - self.max_shift)     # most rows below horizon
        n_up = half0 + self.max_shift                 # most rows above it
        self.r_all = (np.arange(n_low) + 0.5).astype(np.float32)
        self.rdu_all = (self.proj / self.r_all).astype(np.float32)
        r_up = (np.arange(n_up) + 0.5).astype(np.float32)
        self.rdu_up_all = (self.proj / r_up).astype(np.float32)

        # Pre-lit textures: NL brightness copies of each, flattened so one
        # integer index per pixel picks texel AND brightness (np.take).
        if share is None or tuple(share.shifts) != self.shifts:
            pk = self.pack
            self.textures = make_textures()
            self.wall_flat = pk(lit_levels(self.textures)).ravel()
            self.floor_flat = pk(lit_levels(make_flagstone())).ravel()
            self.ceil_flat = pk(lit_levels(make_ceiling())).ravel()
            self.top_flat = pk(lit_levels(make_block_top())).ravel()
            self.pit_floor_flat = pk(lit_levels(make_pit_floor())).ravel()
            water, slime = make_liquids()              # (NL, FRAMES, ...)
            self.water_flat = pk(lit_levels(water)).ravel()
            self.slime_flat = pk(lit_levels(slime)).ravel()
            self.sprite_img, self.sprite_mask = make_sprites()
            # plain ceiling: a dark gradient, light near the top of the view
            g = np.linspace(0, 1, CEIL_GRAD_N)[:, None]      # 0 horizon..1 top
            grad = np.array([5, 5, 10]) * (1 - g) + np.array([25, 30, 50]) * g
            # one table for the full-frame pass:
            # walls | floor | textured ceiling | plain ceiling gradient
            self.atlas = np.concatenate([self.wall_flat, self.floor_flat,
                                         self.ceil_flat,
                                         self.pack(grad.astype(np.uint8))])
        else:
            for name in ("textures", "wall_flat", "floor_flat", "ceil_flat",
                         "top_flat", "pit_floor_flat", "water_flat",
                         "slime_flat", "sprite_img", "sprite_mask", "atlas"):
                setattr(self, name, getattr(share, name))
        self.n_ids = self.textures.shape[0]
        self.floor_off = len(self.wall_flat)
        self.ceil_off = self.floor_off + len(self.floor_flat)
        self.grad_off = self.ceil_off + len(self.ceil_flat)
        self.textured_ceiling = CEILING_TEXTURE
        # brightness multipliers per level, for sprites
        b = np.linspace(0.0, BMAX, NL)
        mix = np.clip((b - AMBIENT) / (1.0 - AMBIENT), 0, 1)[:, None]
        self.level_mult = (b[:, None] * (AMB_TINT * (1 - mix) + WARM_TINT * mix)
                           ).astype(np.float32)
        self.idx = np.empty((self.W, self.H), np.int32)
        # per-pixel depth of block pixels (for sprite occlusion)
        self.block_depth = np.full((self.W, self.H), np.inf, np.float32)
        self.sprite_rects = {}
        self.window_see = window_see_mask()
        self.win = None
        self.use_numba = HAVE_NUMBA and USE_NUMBA
        # reusable output buffers for the compiled raycast
        W = self.W
        self._nb = dict(
            dist=np.empty(W, np.float64), side=np.empty(W, np.int8),
            tex_id=np.empty(W, np.int32), tex_x=np.empty(W, np.int32),
            face_d=np.empty((MAX_FACES, W), np.float32),
            face_u=np.empty((MAX_FACES, W), np.int32),
            face_s=np.empty((MAX_FACES, W), np.int32),
            nface=np.empty(W, np.int32),
            bs_in=np.empty((MAX_FACES + 1, W), np.float32),
            bs_out=np.empty((MAX_FACES + 1, W), np.float32),
            nbs=np.empty(W, np.int32),
            seg_in=np.empty((MAX_PIT_SEGS, W), np.float32),
            seg_out=np.empty((MAX_PIT_SEGS, W), np.float32),
            seg_type=np.empty((MAX_PIT_SEGS, W), np.int8),
            seg_side=np.empty((MAX_PIT_SEGS, W), np.int32),
            seg_u=np.empty((MAX_PIT_SEGS, W), np.int32),
            nseg=np.empty(W, np.int32),
            win_hit=np.empty(W, np.bool_), win_dist=np.empty(W, np.float32),
            win_u=np.empty(W, np.int32))
        self._empty = {}                  # stand-in arrays for missing maps
        self.L = np.full(LIGHT_PAD * LIGHT_PAD, 1.0, np.float32)  # light map
        self.cam_z = None
        self.half = half0
        self.set_eye(EYE_HEIGHT)

    def pack(self, rgb):
        """(..., 3) uint8 colours -> (...) packed uint32 pixels."""
        rs, gs, bs = self.shifts
        rgb = rgb.astype(np.uint32)
        return (rgb[..., 0] << rs) | (rgb[..., 1] << gs) | (rgb[..., 2] << bs)

    def to_rgb(self, frame=None):
        """Unpack a frame to a (W, H, 3) uint8 array (for screenshots)."""
        f = self.frame if frame is None else frame
        rs, gs, bs = self.shifts
        return np.stack([(f >> rs) & 255, (f >> gs) & 255, (f >> bs) & 255],
                        axis=-1).astype(np.uint8)

    def light(self, wx, wy):
        """Light-map brightness at world points (arrays)."""
        lx = (wx * LIGHT_RES).astype(np.int32) & LIGHT_MASK
        ly = (wy * LIGHT_RES).astype(np.int32) & LIGHT_MASK
        return self.L[(lx << 8) | ly]

    @staticmethod
    def fog(d):
        """Brightness -> level scale, including darkening with distance."""
        return LEVEL_SCALE / (1.0 + FOG_K * d)

    def set_horizon(self, hz):
        """Move the horizon to row hz (looking up/down)."""
        hz = int(min(max(hz, self.H // 2 - self.max_shift),
                     self.H // 2 + self.max_shift))
        if hz != self.half:
            self.half = hz
            self._slice_rows()

    def _slice_rows(self):
        """Point the per-row tables at the rows of the current horizon."""
        n = self.H - self.half
        self.r_low = self.r_all[None, :n]               # row offset below
        self.row_dist_unit = self.rdu_all[:n]
        self.row_dist = self._row_dist[:n]
        self.row_fr = self._row_fr[:n]
        self.top_dist = self._top_dist[:n]
        self.top_fr = self._top_fr[:n]
        self.pit_dist = {z: d[:n] for z, d in self._pit_dist.items()}
        self.pit_fr = {z: d[:n] for z, d in self._pit_fr.items()}
        hz = self.half                                  # ceiling rows 0..hz-1
        self.ceil_dist = self._ceil_dist[:hz][::-1]
        self.ceil_fr = self._ceil_fr[:hz][::-1]
        # plain ceiling: one gradient colour per row, by height above horizon
        above = (hz - 0.5 - np.arange(hz)) / (self.H // 2)
        self.ceil_plain = (self.grad_off + np.clip(above, 0, 1)
                           * (CEIL_GRAD_N - 1)).astype(np.int32)[None, :]

    def draw_sprites(self, sprites, px, py, dx, dy, plx, ply, zbuf, t):
        """Billboard sprites, far to near, clipped against wall depth and
        lit by the light map (glowing ones like flames stay full bright)."""
        inv_det = 1.0 / (plx * dy - dx * ply)
        frame_i = int(t * SPRITE_FPS) % SPRITE_FRAMES
        order = sorted(sprites,
                       key=lambda s: -((s[0] - px) ** 2 + (s[1] - py) ** 2))
        self.sprite_rects = {}
        for spr in order:
            # (x, y, kind[, frame[, z_bottom[, size[, tag]]]])
            sx, sy, kind = spr[:3]
            # features animate on the clock; monsters pass their own frame
            fi = spr[3] if len(spr) > 3 and spr[3] is not None else frame_i
            z_bot = spr[4] if len(spr) > 4 else 0.0
            wsize = spr[5] if len(spr) > 5 else SPRITE_SIZE
            tag = spr[6] if len(spr) > 6 else None
            rx, ry = sx - px, sy - py
            tx = inv_det * (dy * rx - dx * ry)            # sideways
            depth = inv_det * (-ply * rx + plx * ry)      # forward
            if depth < 0.1:
                continue
            unit = self.proj / depth                       # px per world unit
            size = wsize * unit
            left = self.W * 0.5 * (1 + tx / depth) - size * 0.5
            bottom = self.half + (self.cam_z - z_bot) * unit
            top = bottom - size
            x0, x1 = max(0, int(left)), min(self.W, int(left + size) + 1)
            y0, y1 = max(0, int(top)), min(self.H, int(bottom) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            vis = depth < zbuf[x0:x1]                     # in front of walls?
            if not vis.any():
                continue
            scale = SPR / size
            tu = ((np.arange(x0, x1) + 0.5 - left) * scale).astype(np.int32)
            tv = ((np.arange(y0, y1) + 0.5 - top) * scale).astype(np.int32)
            np.clip(tu, 0, SPR - 1, out=tu)
            np.clip(tv, 0, SPR - 1, out=tv)
            if self.use_numba:
                lit = kind not in EMISSIVE
                m = (1.0, 1.0, 1.0)
                if lit:
                    lv = int(self.light(np.array([sx]), np.array([sy]))[0]
                             * self.fog(depth))
                    m = self.level_mult[min(lv, NL - 1)]
                rs, gs, bs = self.shifts
                drawn = nb_sprite(self.frame, self.block_depth, zbuf,
                                  self.sprite_img[kind, fi],
                                  self.sprite_mask[kind, fi], x0, x1, y0, y1,
                                  float(left), float(top), float(scale),
                                  np.float32(depth), lit, np.float32(m[0]),
                                  np.float32(m[1]), np.float32(m[2]),
                                  rs, gs, bs)
                if tag is not None and drawn:
                    self.sprite_rects[tag] = (left + size * 0.5, top, size)
                continue
            img = self.sprite_img[kind, fi]
            opaque = self.sprite_mask[kind, fi][tu[:, None], tv[None, :]]
            opaque &= vis[:, None]
            opaque &= depth < self.block_depth[x0:x1, y0:y1]  # behind a block?
            pix = img[tu[:, None], tv[None, :]]
            if kind not in EMISSIVE:
                lv = int(self.light(np.array([sx]), np.array([sy]))[0]
                         * self.fog(depth))
                pix = np.minimum(pix * self.level_mult[min(lv, NL - 1)],
                                 255).astype(np.uint8)
            np.copyto(self.frame[x0:x1, y0:y1], self.pack(pix), where=opaque)
            # remember the depth, so window bars in front can cover it
            np.minimum(self.block_depth[x0:x1, y0:y1], depth,
                       out=self.block_depth[x0:x1, y0:y1], where=opaque)
            if tag is not None and opaque.any():
                self.sprite_rects[tag] = (left + size * 0.5, top, size)

    def set_eye(self, cam_z):
        """Recompute per-row plane distances and fog for a camera height."""
        if cam_z == self.cam_z:
            return
        self.cam_z = cam_z
        self._row_dist = self.rdu_all * cam_z
        self._row_fr = self.fog(self._row_dist).astype(np.float32)
        self._ceil_dist = self.rdu_up_all * (1.0 - cam_z)
        self._ceil_fr = self.fog(self._ceil_dist).astype(np.float32)
        self._top_dist = self.rdu_all * (cam_z - BLOCK_H)
        self._top_fr = self.fog(self._top_dist).astype(np.float32)
        self._pit_dist, self._pit_fr = {}, {}
        for zp in set(PIT_PLANE.values()):
            d = self.rdu_all * (cam_z - zp)
            self._pit_dist[zp] = d
            self._pit_fr[zp] = self.fog(d).astype(np.float32)
        self._slice_rows()

    def row_band(self, a, b, e):
        """Rows (lower half) spanned by [a, b) offsets where e is finite."""
        ok = np.isfinite(e)
        if not ok.any():
            return 0, 0
        rl = self.r_low[0]
        return (int(np.searchsorted(rl, a[ok].min())),
                int(np.searchsorted(rl, b[ok].max())) + 1)

    def dist_band(self, row_d, d_in, d_out):
        """Rows whose (decreasing) per-row distance row_d can fall inside
        any [d_in, d_out) span; spans with infinite start are unused."""
        ok = np.isfinite(d_in)
        if not ok.any():
            return 0, 0
        lo, hi = d_in[ok].min(), d_out[ok].max()
        neg = -row_d                                   # increasing
        r0 = int(np.searchsorted(neg, -hi, side="left"))
        r1 = int(np.searchsorted(neg, -lo, side="right"))
        return r0, r1

    def plane_index(self, px, py, rdx, rdy, dist, fr, off, out):
        """Cast a horizontal plane (floor or ceiling): per pixel, the atlas
        index of the lit texel. dist/fr are per row; out is (W, rows)."""
        # world position in texels (FTEX per cell); from it both the texel
        # and the light-map cell come out with shifts and masks
        dt = dist[None, :] * FTEX
        ix = (px * FTEX + dt * rdx[:, None]).astype(np.int32)
        iy = (py * FTEX + dt * rdy[:, None]).astype(np.int32)
        shift = (FTEX // LIGHT_RES).bit_length() - 1   # texel -> light cell
        li = ((ix >> shift) & LIGHT_MASK) << 8
        li |= (iy >> shift) & LIGHT_MASK
        lv = np.take(self.L, li)
        lv *= fr[None, :]
        np.left_shift(lv.astype(np.int32), 2 * FTEX_BITS, out=out)
        ix &= FTEX - 1
        ix <<= FTEX_BITS
        iy &= FTEX - 1
        ix |= iy
        out |= ix                                   # level | texel
        out += off

    def pits(self, pit_type, px, py, rdx, rdy, segs, t):
        """Draw sunken tiles into the lower half of the frame.

        Per pixel: where the ray passes floor level (z=0) tells us whether
        it falls into a pit. Inside a pit span [enter, exit) it either
        reaches the pit's floor/liquid plane before the span ends, or it
        hits the pit's far side wall at `exit`.
        """
        seg_in, seg_out, seg_type, seg_side, seg_u, nmax = segs
        if not nmax:
            return
        low = self.frame[:, self.half:]
        cz = self.cam_z
        dfr = self.row_dist_unit * cz
        df = dfr[None, :]                                         # (1, H/2)
        slot = np.full(low.shape[:2], -1, np.int8)
        for k in range(nmax):
            r0, r1 = self.dist_band(dfr, seg_in[k], seg_out[k])
            if r0 >= r1:
                continue
            dd = df[:, r0:r1]
            m = (dd >= seg_in[k][:, None]) & (dd < seg_out[k][:, None])
            np.copyto(slot[:, r0:r1], k, where=m)
        xi, ri = np.nonzero(slot >= 0)
        if not xi.size:
            return
        k = slot[xi, ri]
        typ = seg_type[k, xi]
        exit_d = seg_out[k, xi]
        zp = np.where(typ == PIT_DRY, -PIT_DEPTH, LIQUID_Z).astype(np.float32)
        dp = self.row_dist_unit[ri] * (cz - zp)
        plane = dp < exit_d

        # --- pit side walls (the far edge of the hole)
        w = ~plane
        if w.any():
            e = exit_d[w]
            xw = xi[w]
            z = cz - self.r_low[0, ri[w]] * e / self.proj              # zp..0
            tv = np.clip((-z * (16 / PIT_DEPTH)).astype(np.int32), 0, 15) + 16
            # pit sides are in shadow: 60% of the light just in front
            lv = (self.light(px + (e - 0.03) * rdx[xw], py + (e - 0.03) * rdy[xw])
                  * self.fog(e) * 0.6).astype(np.int32)
            idx = ((((lv * self.n_ids + 2) * 2 + seg_side[k[w], xw]) * TEX
                    + seg_u[k[w], xw]) * TEX + tv)
            low[xw, ri[w]] = self.wall_flat[idx]

        # --- pit floor / liquid surface, by type
        fi = int(t * 6) % LIQUID_FRAMES
        for kind, flat, size, frames, extra in (
                (PIT_DRY, self.pit_floor_flat, FTEX, 1, 0),
                (PIT_WATER, self.water_flat, LTEX, LIQUID_FRAMES,
                 fi * LTEX * LTEX),
                (PIT_SLIME, self.slime_flat, LTEX, LIQUID_FRAMES,
                 fi * LTEX * LTEX)):
            sel = plane & (typ == kind)
            if not sel.any():
                continue
            x_, r_ = xi[sel], ri[sel]
            zp_k = PIT_PLANE[kind]
            d = self.pit_dist[zp_k][r_]
            wx = px + d * rdx[x_]
            wy = py + d * rdy[x_]
            tx = (wx * size).astype(np.int32) & (size - 1)
            ty = (wy * size).astype(np.int32) & (size - 1)
            dim = 0.8 if kind == PIT_DRY else 1.0      # a dry pit is shadowy
            lvl = (self.light(wx, wy) * self.pit_fr[zp_k][r_] * dim
                   ).astype(np.int32)
            low[x_, r_] = flat[(lvl * frames * size * size + extra)
                               + tx * size + ty]

    def blocks(self, blocks, px, py, rdx, rdy, dist, faces):
        """Draw raised blocks into the lower half of the frame.

        The eye is always above the block tops, so every block pixel is
        below the horizon and is either:
          * a top: the ray reaches height BLOCK_H inside a block cell, or
          * a side face: the ray, between heights BLOCK_H and 0, crosses
            into a block cell from open floor (recorded during the DDA).
        A top always wins over a face (it is hit first along the ray).
        """
        face_d, face_u, face_s, nmax = faces
        low = self.frame[:, self.half:]
        depth = self.block_depth[:, self.half:]       # cleared per frame
        cz = self.cam_z
        r = self.r_low

        # --- side faces: per pixel, the nearest face slot whose height
        # band [0, BLOCK_H] the ray passes through. Far slots first so
        # nearer ones overwrite; then texture only the face pixels.
        if nmax:
            slot = np.full(low.shape[:2], -1, np.int8)
            for j in range(nmax - 1, -1, -1):
                e = face_d[j]
                with np.errstate(divide="ignore", invalid="ignore"):
                    a = (cz - BLOCK_H) * self.proj / e
                    b = cz * self.proj / e
                r0, r1 = self.row_band(a, b, e)
                if r0 >= r1:
                    continue
                rr = r[:, r0:r1]
                np.copyto(slot[:, r0:r1], j,
                          where=(rr >= a[:, None]) & (rr < b[:, None]))
            xi, ri = np.nonzero(slot >= 0)
            if xi.size:
                j = slot[xi, ri]
                e = face_d[j, xi]
                z = cz - r[0, ri] * e / self.proj                # 0..BLOCK_H
                tv = np.clip(((BLOCK_H - z) * (16 / BLOCK_H)).astype(np.int32),
                             0, 15)
                lv = (self.light(px + (e - 0.03) * rdx[xi],
                                 py + (e - 0.03) * rdy[xi])
                      * self.fog(e)).astype(np.int32)
                idx = ((((lv * self.n_ids + 2) * 2 + face_s[j, xi]) * TEX
                        + face_u[j, xi]) * TEX + tv)
                low[xi, ri] = self.wall_flat[idx]               # stone texture
                depth[xi, ri] = e

        # --- tops: a pixel sees a block top where the ray reaches height
        # BLOCK_H inside one of the block spans the raycast recorded
        bs_in, bs_out, nspan = self.spans
        td = self.top_dist[None, :]
        tmask = np.zeros(low.shape[:2], bool)
        for k in range(nspan):
            r0, r1 = self.dist_band(self.top_dist, bs_in[k], bs_out[k])
            if r0 >= r1:
                continue
            tt = td[:, r0:r1]
            tmask[:, r0:r1] |= (tt >= bs_in[k][:, None]) & \
                (tt < bs_out[k][:, None])
        xi, ri = np.nonzero(tmask)
        if xi.size:
            d = self.top_dist[ri]
            wx = px + d * rdx[xi]
            wy = py + d * rdy[xi]
            tx = (wx * FTEX).astype(np.int32) & (FTEX - 1)
            ty = (wy * FTEX).astype(np.int32) & (FTEX - 1)
            lv = (self.light(wx, wy) * self.top_fr[ri]).astype(np.int32)
            low[xi, ri] = self.top_flat[lv * (FTEX * FTEX) + tx * FTEX + ty]
            depth[xi, ri] = d


    def _blank(self, shape, dtype):
        key = (shape, np.dtype(dtype).str)
        if key not in self._empty:
            self._empty[key] = np.zeros(shape, dtype)
        return self._empty[key]

    def cast_numba(self, grid, px, py, dx, dy, plx, ply, blocks, pits,
                   columns, thin, door_open):
        """Compiled raycast; fills the same structures as cast()."""
        b = self._nb
        shp = grid.shape
        track = blocks is not None and bool(blocks.any())
        track_pits = pits is not None and bool(pits.any())
        track_cols = columns is not None and bool(columns.any())
        track_thin = thin is not None and bool(thin.any())
        blocks = blocks if blocks is not None else self._blank(shp, np.bool_)
        pits = pits if pits is not None else self._blank(shp, np.int8)
        columns = columns if columns is not None else self._blank(shp, np.bool_)
        thin = thin if thin is not None else self._blank(shp, np.int8)
        door_open = door_open if door_open is not None else \
            self._blank(shp, np.float32)
        for k in ("face_d", "bs_in", "bs_out", "seg_in", "seg_out"):
            b[k].fill(np.inf)
        b["seg_type"].fill(0)
        b["win_hit"].fill(False)
        rdx = dx + plx * self.camera_x
        rdy = dy + ply * self.camera_x
        nb_cast(grid, blocks, pits, columns, thin, door_open,
                track, track_pits, track_cols, track_thin,
                float(px), float(py), rdx, rdy,
                b["dist"], b["side"], b["tex_id"], b["tex_x"],
                b["face_d"], b["face_u"], b["face_s"], b["nface"],
                b["bs_in"], b["bs_out"], b["nbs"],
                b["seg_in"], b["seg_out"], b["seg_type"], b["seg_side"],
                b["seg_u"], b["nseg"], b["win_hit"], b["win_dist"],
                b["win_u"])
        self.faces = (b["face_d"], b["face_u"], b["face_s"],
                      min(int(b["nface"].max()), MAX_FACES) if track else 0)
        self.spans = (b["bs_in"], b["bs_out"],
                      min(int(b["nbs"].max()) + 1, MAX_FACES + 1)
                      if track else 0)
        self.segs = (b["seg_in"], b["seg_out"], b["seg_type"], b["seg_side"],
                     b["seg_u"], min(int(b["nseg"].max()) + 1, MAX_PIT_SEGS)
                     if track_pits else 0)
        self.win = (b["win_hit"], b["win_dist"], b["win_u"]) \
            if track_thin and b["win_hit"].any() else None
        return b["dist"], b["side"], b["tex_id"], b["tex_x"]

    def cast(self, grid, px, py, dx, dy, plx, ply, blocks=None, pits=None,
             columns=None, thin=None, door_open=None):
        """Vectorized DDA for every screen column at once.

        Also records, per column, every point where the ray steps from
        open floor into a raised block (its visible side face), and every
        span of pit cells it crosses (entry, exit and the far pit wall)."""
        rdx = dx + plx * self.camera_x
        rdy = dy + ply * self.camera_x
        with np.errstate(divide="ignore"):
            ddx = np.where(rdx == 0, 1e30, np.abs(1.0 / rdx))
            ddy = np.where(rdy == 0, 1e30, np.abs(1.0 / rdy))

        mx = np.full(self.W, int(px), dtype=np.int32)
        my = np.full(self.W, int(py), dtype=np.int32)
        stx = np.where(rdx < 0, -1, 1).astype(np.int32)
        sty = np.where(rdy < 0, -1, 1).astype(np.int32)
        sdx = np.where(rdx < 0, (px - mx) * ddx, (mx + 1.0 - px) * ddx)
        sdy = np.where(rdy < 0, (py - my) * ddy, (my + 1.0 - py) * ddy)

        side = np.zeros(self.W, dtype=np.int8)
        hit = np.zeros(self.W, dtype=bool)

        track = blocks is not None and blocks.any()
        face_d = np.full((MAX_FACES, self.W), np.inf, np.float32)
        face_u = np.zeros((MAX_FACES, self.W), np.int32)
        face_s = np.zeros((MAX_FACES, self.W), np.int32)
        nface = np.zeros(self.W, np.int32)
        nspan = MAX_FACES + 1
        bs_in = np.full((nspan, self.W), np.inf, np.float32)
        bs_out = np.full((nspan, self.W), np.inf, np.float32)
        nbs = np.zeros(self.W, np.int32)
        if track:
            prev_blk = np.full(self.W, blocks[int(px), int(py)])
            if blocks[int(px), int(py)]:            # standing on a block
                bs_in[0] = 0.0

        track_cols = columns is not None and columns.any()
        col_hit = np.zeros(self.W, bool)          # pillar or door hit
        col_dist = np.zeros(self.W, np.float32)
        col_u = np.zeros(self.W, np.int32)
        col_tex = np.zeros(self.W, np.int32)

        # doors and windows: panels across the middle of their cell (x-plane)
        track_thin = thin is not None and thin.any()
        win_hit = np.zeros(self.W, bool)          # first window crossed
        win_dist = np.zeros(self.W, np.float32)
        win_u = np.zeros(self.W, np.int32)
        jamb = np.zeros(self.W, bool)             # wall entered from a doorway
        if track_thin:
            prev_thin = np.full(self.W, thin[int(px), int(py)] > 0)

        track_pits = pits is not None and pits.any()
        seg_in = np.full((MAX_PIT_SEGS, self.W), np.inf, np.float32)
        seg_out = np.full((MAX_PIT_SEGS, self.W), np.inf, np.float32)
        seg_type = np.zeros((MAX_PIT_SEGS, self.W), np.int8)
        seg_side = np.zeros((MAX_PIT_SEGS, self.W), np.int32)
        seg_u = np.zeros((MAX_PIT_SEGS, self.W), np.int32)
        nseg = np.zeros(self.W, np.int32)
        if track_pits:
            start = pits[int(px), int(py)]
            prev_pit = np.full(self.W, start, np.int8)
            if start:                                  # standing in a pit
                seg_in[0] = 0.0
                seg_type[0] = start

        for _ in range(MAX_DDA_STEPS):
            active = ~hit
            if not active.any():
                break
            go_x = active & (sdx < sdy)
            go_y = active & ~go_x
            if track or track_pits:
                enter = np.where(go_x, sdx, sdy)          # distance to boundary
            sdx[go_x] += ddx[go_x]
            mx[go_x] += stx[go_x]
            sdy[go_y] += ddy[go_y]
            my[go_y] += sty[go_y]
            side[go_x] = 0
            side[go_y] = 1
            np.clip(mx, 0, MAP_W - 1, out=mx)
            np.clip(my, 0, MAP_H - 1, out=my)
            is_wall = grid[mx, my] > 0
            hit |= is_wall
            if track_thin:
                # the sides of a door/window recess show a door-jamb texture
                jamb |= active & is_wall & prev_thin
                th = thin[mx, my]
                tc = active & ~is_wall & (th > 0)
                if tc.any():
                    cols = np.nonzero(tc)[0]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        tt = (mx[cols] + 0.5 - px) / rdx[cols]
                    hy = py + tt * rdy[cols]
                    inside = (tt > 0) & (np.floor(hy) == my[cols])
                    frac = hy - my[cols]
                    kind = th[cols]
                    # door: solid where the sliding panel still covers
                    op = door_open[mx[cols], my[cols]]
                    dh = inside & (kind == THIN_DOOR) & (frac >= op)
                    dc = cols[dh]
                    col_hit[dc] = True
                    col_dist[dc] = tt[dh]
                    col_u[dc] = np.clip(((frac[dh] - op[dh]) * TEX
                                         ).astype(np.int32), 0, TEX - 1)
                    col_tex[dc] = DOOR_TEX
                    side[dc] = 0
                    hit[dc] = True
                    # window: remember the first one, then look through it
                    wh = inside & (kind == THIN_WINDOW) & ~win_hit[cols]
                    wc = cols[wh]
                    win_hit[wc] = True
                    win_dist[wc] = tt[wh]
                    win_u[wc] = np.clip((frac[wh] * TEX).astype(np.int32),
                                        0, TEX - 1)
                prev_thin = np.where(active, th > 0, prev_thin)
            if track:
                blk = blocks[mx, my]
                new = active & blk & ~prev_blk & ~is_wall
                left = active & prev_blk & ~blk         # block span ends
                if left.any():
                    cols = np.nonzero(left)[0]
                    sl = nbs[cols]
                    keep = sl < nspan
                    bs_out[sl[keep], cols[keep]] = enter[cols[keep]]
                    nbs[cols] += 1
                if new.any():
                    cols = np.nonzero(new)[0]
                    sl = nbs[cols]
                    keep = sl < nspan
                    bs_in[sl[keep], cols[keep]] = enter[cols[keep]]
                prev_blk = np.where(active, blk, prev_blk)
                if new.any():
                    cols = np.nonzero(new)[0]
                    slot = nface[cols]
                    keep = slot < MAX_FACES
                    cols, slot = cols[keep], slot[keep]
                    e = enter[cols]
                    s = go_y[cols].astype(np.int32)
                    hx = np.where(s == 0, py + e * rdy[cols], px + e * rdx[cols])
                    u = ((hx - np.floor(hx)) * TEX).astype(np.int32)
                    flip = ((s == 0) & (rdx[cols] > 0)) | ((s == 1) & (rdy[cols] < 0))
                    face_d[slot, cols] = e
                    face_u[slot, cols] = np.where(flip, TEX - 1 - u, u)
                    face_s[slot, cols] = s
                    nface[cols] += 1
            if track_pits:
                pt = pits[mx, my]
                # leaving a pit (into floor, a block or a wall): far side
                out = active & (prev_pit > 0) & (pt == 0)
                if out.any():
                    cols = np.nonzero(out)[0]
                    slot = nseg[cols]
                    keep = slot < MAX_PIT_SEGS
                    cols, slot = cols[keep], slot[keep]
                    e = enter[cols]
                    s = go_y[cols].astype(np.int32)
                    hx = np.where(s == 0, py + e * rdy[cols], px + e * rdx[cols])
                    u = ((hx - np.floor(hx)) * TEX).astype(np.int32)
                    flip = ((s == 0) & (rdx[cols] > 0)) | ((s == 1) & (rdy[cols] < 0))
                    seg_out[slot, cols] = e
                    seg_side[slot, cols] = s
                    seg_u[slot, cols] = np.where(flip, TEX - 1 - u, u)
                    nseg[cols] += 1
                # entering a pit from the floor
                inn = active & (prev_pit == 0) & (pt > 0)
                if inn.any():
                    cols = np.nonzero(inn)[0]
                    slot = nseg[cols]
                    keep = slot < MAX_PIT_SEGS
                    cols, slot = cols[keep], slot[keep]
                    seg_in[slot, cols] = enter[cols]
                    seg_type[slot, cols] = pt[cols]
                prev_pit = np.where(active, pt, prev_pit)
            if track_cols:
                # pillar cells: exact ray/circle test; a miss keeps going
                cc = active & ~is_wall & columns[mx, my]
                if cc.any():
                    cols = np.nonzero(cc)[0]
                    ox = px - (mx[cols] + 0.5)
                    oy = py - (my[cols] + 0.5)
                    ax, ay = rdx[cols], rdy[cols]
                    a = ax * ax + ay * ay
                    b = 2 * (ox * ax + oy * ay)
                    c = ox * ox + oy * oy - COLUMN_R * COLUMN_R
                    disc = b * b - 4 * a * c
                    ok = disc >= 0
                    tt = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
                    ok &= tt > 0
                    cols, tt = cols[ok], tt[ok]
                    hx = ox[ok] + tt * ax[ok]
                    hy = oy[ok] + tt * ay[ok]
                    ang = np.arctan2(hy, hx) % (2 * np.pi)
                    col_hit[cols] = True
                    col_dist[cols] = tt
                    col_u[cols] = (ang * (TEX / (2 * np.pi))).astype(np.int32) \
                        % TEX
                    col_tex[cols] = COLUMN_TEX
                    hit[cols] = True

        self.faces = (face_d, face_u, face_s, int(nface.max()))
        nmax_span = int(nbs.max()) + 1 if track else 0
        self.spans = (bs_in, bs_out, min(nmax_span, nspan))
        self.segs = (seg_in, seg_out, seg_type, seg_side, seg_u,
                     int(nseg.max()) if track_pits else 0)
        dist = np.where(side == 0, sdx - ddx, sdy - ddy)
        dist = np.maximum(dist, 1e-4)

        # exact hit point on the wall -> texture column
        wall_x = np.where(side == 0, py + dist * rdy, px + dist * rdx)
        wall_x -= np.floor(wall_x)
        tex_x = (wall_x * TEX).astype(np.int32)
        flip = ((side == 0) & (rdx > 0)) | ((side == 1) & (rdy < 0))
        tex_x = np.where(flip, TEX - 1 - tex_x, tex_x)
        tex_id = grid[mx, my].astype(np.int32)
        if track_thin:
            tex_id = np.where(jamb, JAMB_TEX, tex_id)
        if col_hit.any():
            dist = np.where(col_hit, np.maximum(col_dist, 1e-4), dist)
            tex_x = np.where(col_hit, col_u, tex_x)
            tex_id = np.where(col_hit, col_tex, tex_id)
        self.win = (win_hit, win_dist, win_u) if win_hit.any() else None

        return dist, side, tex_id, tex_x

    def render(self, grid, px, py, dx, dy, plx, ply, cam_z=None,
               sprites=(), t=0.0, blocks=None, pits=None, columns=None,
               look=0.0, light=None, thin=None, door_open=None):
        """look: vertical view offset as a fraction of the view height
        (+ looks up, - looks down). light: this frame's light map (flat
        float32, see Lighting); default is even, full brightness."""
        if light is not None:
            self.L = light
        self.set_eye(EYE_HEIGHT if cam_z is None else cam_z)
        self.set_horizon(self.H // 2 + int(round(look * self.H)))
        nb = self.use_numba
        caster = self.cast_numba if nb else self.cast
        dist, side, tex_id, tex_x = caster(grid, px, py, dx, dy, plx, ply,
                                           blocks, pits, columns,
                                           thin, door_open)

        # walls span height 0..1; eye at cam_z -> top sits (1 - cam_z) above
        line_h = (self.proj / dist).astype(np.float32)
        top = self.half - (1.0 - self.cam_z) * line_h
        if nb:
            return self._finish_numba(grid, px, py, dx, dy, plx, ply, dist,
                                      side, tex_id, tex_x, line_h, top,
                                      sprites, t, blocks, pits)
        y_rel = self.rows - top[:, None]                  # (W, H)
        mask = (y_rel >= 0) & (y_rel < line_h[:, None])

        tex_y = (y_rel * (TEX / line_h)[:, None]).astype(np.int32)
        tex_y &= TEX - 1                                  # cheap wrap/clip
        rdx = dx + plx * self.camera_x
        rdy = dy + ply * self.camera_x
        # wall brightness per column: light just in front of the hit point
        wlv = (self.light(px + (dist - 0.03) * rdx, py + (dist - 0.03) * rdy)
               * self.fog(dist)).astype(np.int32)
        tex_y += (((((wlv * self.n_ids + tex_id.astype(np.int32)) * 2 + side)
                    * TEX + tex_x) * TEX))[:, None]       # wall atlas index

        # one atlas index per pixel: ceiling, floor, then walls on top;
        # a single lookup then fills the whole frame
        idx = self.idx
        hz = self.half
        if self.textured_ceiling:
            self.plane_index(px, py, rdx, rdy, self.ceil_dist, self.ceil_fr,
                             self.ceil_off, idx[:, :hz])
        else:                                    # cheap: a colour per row
            idx[:, :hz] = self.ceil_plain
        self.plane_index(px, py, rdx, rdy, self.row_dist, self.row_fr,
                         self.floor_off, idx[:, hz:])
        np.copyto(idx, tex_y, where=mask)
        np.take(self.atlas, idx, out=self.frame)
        self.block_depth.fill(np.inf)        # depth of blocks and sprites
        if pits is not None:                 # sunken tiles (behind blocks)
            self.pits(pits, px, py, rdx, rdy, self.segs, t)
        has_blocks = blocks is not None and blocks.any()
        if has_blocks:
            self.blocks(blocks, px, py, rdx, rdy, dist, self.faces)
        self.sprite_rects = {}
        if sprites:
            self.draw_sprites(sprites, px, py, dx, dy, plx, ply, dist, t)
        if self.win is not None:
            self.windows(px, py, rdx, rdy)
        return self.frame

    def _finish_numba(self, grid, px, py, dx, dy, plx, ply, dist, side,
                      tex_id, tex_x, line_h, top, sprites, t, blocks, pits):
        """The rest of render() using the compiled kernels."""
        rdx = dx + plx * self.camera_x
        rdy = dy + ply * self.camera_x
        wlv = (self.light(px + (dist - 0.03) * rdx, py + (dist - 0.03) * rdy)
               * self.fog(dist)).astype(np.int32)
        wall_base = ((((wlv * self.n_ids + tex_id) * 2 + side) * TEX + tex_x)
                     * TEX).astype(np.int32)
        hz = self.half
        nb_frame(self.frame, self.atlas, self.L, top.astype(np.float32),
                 line_h, wall_base, hz, self.row_dist, self.row_fr,
                 np.ascontiguousarray(self.ceil_dist),
                 np.ascontiguousarray(self.ceil_fr),
                 np.ascontiguousarray(self.ceil_plain[0]),
                 self.textured_ceiling, float(px), float(py), rdx, rdy,
                 self.floor_off, self.ceil_off)
        self.block_depth.fill(np.inf)
        cz = float(self.cam_z)
        seg_in, seg_out, seg_type, seg_side, seg_u, nseg = self.segs
        if pits is not None and nseg:
            fi = int(t * 6) % LIQUID_FRAMES
            dry, liq = -PIT_DEPTH, LIQUID_Z
            nb_pits(self.frame, hz, cz, float(self.proj), self.r_low[0],
                    self.row_dist_unit, seg_in, seg_out, seg_type, seg_side,
                    seg_u, nseg, self.pit_dist[dry], self.pit_fr[dry],
                    self.pit_dist[liq], self.pit_fr[liq], self.L,
                    self.wall_flat, self.pit_floor_flat, self.water_flat,
                    self.slime_flat, self.n_ids, float(px), float(py),
                    rdx, rdy, fi)
        if blocks is not None and blocks.any():
            face_d, face_u, face_s, nmax = self.faces
            bs_in, bs_out, nspan = self.spans
            nb_blocks(self.frame, self.block_depth, hz, cz, float(self.proj),
                      self.r_low[0], self.top_dist, self.top_fr,
                      face_d, face_u, face_s, nmax, bs_in, bs_out, nspan,
                      self.L, self.wall_flat, self.top_flat, self.n_ids,
                      float(px), float(py), rdx, rdy)
        self.sprite_rects = {}
        if sprites:
            self.draw_sprites(sprites, px, py, dx, dy, plx, ply, dist, t)
        if self.win is not None:
            self.windows(px, py, rdx, rdy)
        return self.frame

    def windows(self, px, py, rdx, rdy):
        """Paint window frames and bars over whatever was drawn behind
        them, except where something nearer (a block, a sprite) is in front."""
        wh, wd, wu = self.win
        cols = np.nonzero(wh)[0]
        d = wd[cols]
        lh = self.proj / d
        top = self.half - (1.0 - self.cam_z) * lh
        y0 = max(0, int(np.floor(top.min())))
        y1 = min(self.H, int(np.ceil((top + lh).max())) + 1)
        if y0 >= y1:
            return
        ys = np.arange(y0, y1, dtype=np.float32)[None, :]
        yrel = ys - top[:, None]
        inside = (yrel >= 0) & (yrel < lh[:, None])
        tv = (yrel * (TEX / lh)[:, None]).astype(np.int32) & (TEX - 1)
        u = wu[cols][:, None]
        solid = inside & ~self.window_see[u, tv]
        solid &= d[:, None] < self.block_depth[cols, y0:y1]
        if not solid.any():
            return
        lv = (self.light(px + (d - 0.03) * rdx[cols], py + (d - 0.03) * rdy[cols])
              * self.fog(d)).astype(np.int32)
        idx = (((lv * self.n_ids + WINDOW_TEX) * 2) * TEX)[:, None] + u
        idx = idx * TEX + tv
        region = self.frame[cols, y0:y1]
        self.frame[cols, y0:y1] = np.where(solid, self.wall_flat[idx], region)


# ---------------------------------------------------------------- GPU
# Optional GPU renderer (OpenGL through moderngl). The raycast still runs
# on the CPU - one ray per screen column, a fraction of a millisecond - and
# its per-column results are uploaded as a small float texture. A fragment
# shader then shades every pixel (walls, floor, ceiling, pits, blocks,
# windows, lighting), sprites are drawn as quads against a depth buffer,
# and pygame's HUD is drawn on top from an overlay texture.
try:
    import moderngl
    HAVE_GL = True
except ImportError:                       # pip install moderngl
    HAVE_GL = False

USE_GPU = True              # use the GPU renderer when possible (--cpu: off)
GPU_RENDER_SCALE = 1.0      # 3D pixels per screen pixel (lower = faster)
FAR = 64.0                  # depth range for the depth buffer
COL_ROWS = 3 + MAX_FACES + (MAX_FACES + 1) + MAX_PIT_SEGS

_GL_CONSTS = dict(
    TEX=TEX, FTEX=FTEX, LTEX=LTEX, NL=NL, LIGHT_RES=LIGHT_RES,
    LIGHT_SHIFT=LIGHT_SHIFT, CEIL_GRAD_N=CEIL_GRAD_N, SPR=SPR,
    MAX_FACES=MAX_FACES, R_FACE=3, R_SPAN=3 + MAX_FACES,
    R_SEG=3 + MAX_FACES + MAX_FACES + 1, PIT_DRY=PIT_DRY,
    PIT_WATER=PIT_WATER, PIT_SLIME=PIT_SLIME, LIQUID_FRAMES=LIQUID_FRAMES,
    WINDOW_LAYER=WINDOW_TEX * 2,
    FOG_K=repr(float(FOG_K)), LEVEL_SCALE=repr(float(LEVEL_SCALE)),
    BLOCK_H=repr(float(BLOCK_H)), PIT_DEPTH=repr(float(PIT_DEPTH)),
    LIQUID_Z=repr(float(LIQUID_Z)), FAR=repr(float(FAR)))


def _glsl(src):
    for k, v in _GL_CONSTS.items():
        src = src.replace("%" + k + "%", str(v))
    return src


_GL_FULLSCREEN_VS = """
#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# The world: a port of the compiled kernels (nb_frame, nb_pits, nb_blocks)
# and Renderer.windows(), so the picture matches the CPU renderer.
_GL_WORLD_FS = """
#version 330
uniform sampler2D coldata;       // per column (x) and slot (y): ray results
uniform sampler2D rowdata;       // per screen row: plane distances and fog
uniform sampler2D lightmap;      // brightness, 256 x 256
uniform sampler2DArray walls;    // 64x64, layer = texture id * 2 + side
uniform sampler2DArray planes;   // 128x128: floor, ceiling, block top, pit
uniform sampler2DArray liquids;  // 64x64: water frames, then slime frames
uniform vec3 mult[%NL%];         // brightness level -> colour multiplier
uniform int W, H, hz, nface, nspan, nseg, textured, fi;
uniform float cz, proj, px, py;
out vec4 frag;

vec4 C(int x, int r) { return texelFetch(coldata, ivec2(x, r), 0); }
vec4 R(int y, int r) { return texelFetch(rowdata, ivec2(y, r), 0); }
float fogs(float d) { return %LEVEL_SCALE% / (1.0 + %FOG_K% * d); }
float Lat(float x, float y) {
    int lx = int(x * float(%LIGHT_RES%)) & 255;
    int ly = int(y * float(%LIGHT_RES%)) & 255;
    return texelFetch(lightmap, ivec2(lx, ly), 0).r;
}
vec3 lit(vec4 c, int lv) {
    return floor(min(c.rgb * 255.0 * mult[clamp(lv, 0, %NL% - 1)],
                     vec3(255.0))) / 255.0;
}
vec3 plane(int layer, float d, float rdx, float rdy, float fr) {
    float dd = d * float(%FTEX%);
    int ix = int(px * float(%FTEX%) + dd * rdx);
    int iy = int(py * float(%FTEX%) + dd * rdy);
    int lx = (ix >> %LIGHT_SHIFT%) & 255;
    int ly = (iy >> %LIGHT_SHIFT%) & 255;
    int lv = int(texelFetch(lightmap, ivec2(lx, ly), 0).r * fr);
    return lit(texelFetch(planes, ivec3(ix & (%FTEX% - 1), iy & (%FTEX% - 1),
                                        layer), 0), lv);
}

void main() {
    int x = int(gl_FragCoord.x);
    int y = H - 1 - int(gl_FragCoord.y);
    vec4 c0 = C(x, 0);       // dist, texture id, texture column, side
    vec4 c1 = C(x, 1);       // ray dir x, ray dir y, wall light, wall height
    vec4 c2 = C(x, 2);       // wall top, window hit, window dist, window u
    float dist = c0.x;
    float rdx = c1.x, rdy = c1.y, lh = c1.w, top = c2.x;
    vec3 color;
    float depth = %FAR%;
    vec4 ra = R(y, 0);       // plane dist, fog (ceiling above hz, else floor)
    float yr = float(y) - top;
    if (yr >= 0.0 && yr < lh) {                                  // wall
        int tv = int(yr * (float(%TEX%) / lh)) & (%TEX% - 1);
        color = lit(texelFetch(walls, ivec3(int(c0.z), tv,
                                            int(c0.y) * 2 + int(c0.w)), 0),
                    int(c1.z));
        depth = dist;
    } else if (y < hz) {                                         // ceiling
        if (textured == 0) {
            float above = (float(hz) - 0.5 - float(y)) / float(H / 2);
            int gi = int(clamp(above, 0.0, 1.0) * float(%CEIL_GRAD_N% - 1));
            float g = float(gi) / float(%CEIL_GRAD_N% - 1);
            color = floor(vec3(5.0, 5.0, 10.0) * (1.0 - g)
                          + vec3(25.0, 30.0, 50.0) * g) / 255.0;
        } else {
            color = plane(1, ra.x, rdx, rdy, ra.y);
        }
    } else {                                                     // floor
        color = plane(0, ra.x, rdx, rdy, ra.y);
    }

    if (y >= hz) {
        vec4 rc = R(y, 2);   // row offset below the horizon, distance/unit
        // ---- pits: floor or liquid, or the pit's far wall
        if (nseg > 0) {
            float df = rc.y * cz;
            int k = -1;
            for (int j = 0; j < nseg; j++) {
                vec4 sg = C(x, %R_SEG% + j);
                if (df >= sg.x && df < sg.y) k = j;
            }
            if (k >= 0) {
                vec4 sg = C(x, %R_SEG% + k);
                int typ = int(sg.z) / 2, sside = int(sg.z) % 2;
                float zp = typ == %PIT_DRY% ? -%PIT_DEPTH% : %LIQUID_Z%;
                float dp = rc.y * (cz - zp);
                if (dp < sg.y) {
                    vec4 rb = R(y, 1);
                    float d = typ == %PIT_DRY% ? rb.x : rb.z;
                    float fr = typ == %PIT_DRY% ? rb.y * 0.8 : rb.w;
                    float wx = px + d * rdx, wy = py + d * rdy;
                    int lv;
                    if (typ == %PIT_DRY%) {
                        int tx = int(wx * float(%FTEX%)) & (%FTEX% - 1);
                        int ty = int(wy * float(%FTEX%)) & (%FTEX% - 1);
                        lv = int(Lat(wx, wy) * fr);
                        color = lit(texelFetch(planes, ivec3(tx, ty, 3), 0), lv);
                    } else {
                        int tx = int(wx * float(%LTEX%)) & (%LTEX% - 1);
                        int ty = int(wy * float(%LTEX%)) & (%LTEX% - 1);
                        lv = int(Lat(wx, wy) * fr);
                        int layer = fi + (typ == %PIT_SLIME% ? %LIQUID_FRAMES% : 0);
                        color = lit(texelFetch(liquids, ivec3(tx, ty, layer), 0), lv);
                    }
                } else {
                    float e = sg.y;
                    float z = cz - rc.x * e / proj;
                    int tv = clamp(int(-z * (16.0 / %PIT_DEPTH%)), 0, 15) + 16;
                    int lv = int(Lat(px + (e - 0.03) * rdx, py + (e - 0.03) * rdy)
                                 * fogs(e) * 0.6);
                    color = lit(texelFetch(walls, ivec3(int(sg.w), tv,
                                                        2 * 2 + sside), 0), lv);
                }
            }
        }
        // ---- raised blocks: a top, else the nearest side face
        if (nspan > 0) {
            float td = ra.z;
            bool topped = false;
            for (int k = 0; k < nspan; k++) {
                vec4 sp = C(x, %R_SPAN% + k);
                if (td >= sp.x && td < sp.y) { topped = true; break; }
            }
            if (topped) {
                float wx = px + td * rdx, wy = py + td * rdy;
                int tx = int(wx * float(%FTEX%)) & (%FTEX% - 1);
                int ty = int(wy * float(%FTEX%)) & (%FTEX% - 1);
                int lv = int(Lat(wx, wy) * ra.w);
                color = lit(texelFetch(planes, ivec3(tx, ty, 2), 0), lv);
                depth = td;
            } else {
                float ka = (cz - %BLOCK_H%) * proj, kb = cz * proj;
                for (int j = 0; j < nface; j++) {
                    vec4 fc = C(x, %R_FACE% + j);
                    float e = fc.x;
                    if (rc.x >= ka / e && rc.x < kb / e) {
                        float z = cz - rc.x * e / proj;
                        int tv = clamp(int((%BLOCK_H% - z) * (16.0 / %BLOCK_H%)), 0, 15);
                        int lv = int(Lat(px + (e - 0.03) * rdx, py + (e - 0.03) * rdy)
                                     * fogs(e));
                        color = lit(texelFetch(walls, ivec3(int(fc.y), tv,
                                                            2 * 2 + int(fc.z)), 0), lv);
                        depth = e;
                        break;
                    }
                }
            }
        }
    }

    // ---- window frame and bars, in front of whatever is behind them
    if (c2.y > 0.5) {
        float wd = c2.z;
        float wlh = proj / wd;
        float wtop = float(hz) - (1.0 - cz) * wlh;
        float yrel = float(y) - wtop;
        if (yrel >= 0.0 && yrel < wlh && wd < depth) {
            int tv = int(yrel * (float(%TEX%) / wlh)) & (%TEX% - 1);
            vec4 wc = texelFetch(walls, ivec3(int(c2.w), tv, %WINDOW_LAYER%), 0);
            if (wc.a > 0.5) {
                int lv = int(Lat(px + (wd - 0.03) * rdx, py + (wd - 0.03) * rdy)
                             * fogs(wd));
                color = lit(wc, lv);
                depth = wd;
            }
        }
    }
    frag = vec4(color, 1.0);
    gl_FragDepth = clamp(depth / %FAR%, 0.0, 1.0);
}
"""

_GL_SPRITE_VS = """
#version 330
in vec4 rect;        // x0, x1, y0, y1 (pixels)
in vec4 geo;         // left, top, texel scale, depth
in vec4 light;       // colour multiplier (rgb), lit flag
in float layer;
uniform int W, H;
flat out vec4 v_geo;
flat out vec4 v_light;
flat out int v_layer;
void main() {
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    float x = mix(rect.x, rect.y, c.x), y = mix(rect.z, rect.w, c.y);
    gl_Position = vec4(x / float(W) * 2.0 - 1.0, 1.0 - y / float(H) * 2.0,
                       0.0, 1.0);
    v_geo = geo; v_light = light; v_layer = int(layer);
}
"""

_GL_SPRITE_FS = """
#version 330
uniform sampler2DArray sprites;
uniform int H;
flat in vec4 v_geo;
flat in vec4 v_light;
flat in int v_layer;
out vec4 frag;
void main() {
    int x = int(gl_FragCoord.x);
    int y = H - 1 - int(gl_FragCoord.y);
    int tu = clamp(int((float(x) + 0.5 - v_geo.x) * v_geo.z), 0, %SPR% - 1);
    int tv = clamp(int((float(y) + 0.5 - v_geo.y) * v_geo.z), 0, %SPR% - 1);
    vec4 c = texelFetch(sprites, ivec3(tu, tv, v_layer), 0);
    if (c.a < 0.5) discard;
    vec3 rgb = c.rgb;
    if (v_light.w > 0.5)
        rgb = floor(min(rgb * 255.0 * v_light.rgb, vec3(255.0))) / 255.0;
    frag = vec4(rgb, 1.0);
    gl_FragDepth = clamp(v_geo.w / %FAR%, 0.0, 1.0);
}
"""

_GL_QUAD_VS = """
#version 330
uniform vec4 box;    // x, y, w, h in normalized device coordinates
out vec2 uv;
void main() {
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    uv = vec2(c.x, 1.0 - c.y);
    gl_Position = vec4(box.x + c.x * box.z, box.y + (1.0 - c.y) * box.w, 0.0, 1.0);
}
"""

_GL_TEXQUAD_FS = """
#version 330
uniform sampler2D img;
uniform int flip;    // 1: image rows run top to bottom
in vec2 uv;
out vec4 frag;
void main() {
    frag = texture(img, flip == 1 ? vec2(uv.x, 1.0 - uv.y) : uv);
}
"""

_GL_COLOR_FS = """
#version 330
uniform vec4 color;
out vec4 frag;
void main() { frag = color; }
"""


def _gl_layers(arr):
    """(layers, u, v, C) texel arrays indexed [u][v] -> bytes for a GL
    texture array whose texelFetch(ivec3(u, v, layer)) returns arr[l][u][v]."""
    return np.ascontiguousarray(np.swapaxes(arr, 1, 2)).tobytes()


class GLRenderer:
    """Draws the 3D view with OpenGL. Same inputs as Renderer.render()."""

    def __init__(self, ctx, base):
        """ctx: moderngl context. base: a CPU Renderer, whose raycast,
        sprites and settings are reused."""
        self.ctx = ctx
        self.base = base
        self.caster = None
        self.size = None
        self.sprite_rects = {}
        self.scale = 1.0
        self.textured_ceiling = base.textured_ceiling
        self.use_numba = base.use_numba
        nearest = (moderngl.NEAREST, moderngl.NEAREST)

        def tex_array(arr, comps):
            n, w, h = arr.shape[0], arr.shape[1], arr.shape[2]
            t = ctx.texture_array((w, h, n), comps, _gl_layers(arr))
            t.filter = nearest
            return t

        # walls: RGBA, alpha 0 where a window can be seen through
        textures = base.textures                     # (ids, 2, TEX, TEX, 3)
        ids = textures.shape[0]
        walls = np.full((ids * 2, TEX, TEX, 4), 255, np.uint8)
        walls[..., :3] = textures.reshape(ids * 2, TEX, TEX, 3)
        see = window_see_mask()
        for sd in range(2):
            walls[WINDOW_TEX * 2 + sd, see, 3] = 0
        self.walls = tex_array(walls, 4)
        planes = np.stack([make_flagstone(), make_ceiling(), make_block_top(),
                           make_pit_floor()])
        self.planes = tex_array(planes, 3)
        water, slime = make_liquids()
        self.liquids = tex_array(np.concatenate([water, slime]), 3)
        spr = base.sprite_img                         # (kinds, frames, SPR, SPR, 3)
        k, f = spr.shape[:2]
        rgba = np.zeros((k * f, SPR, SPR, 4), np.uint8)
        rgba[..., :3] = spr.reshape(k * f, SPR, SPR, 3)
        rgba[..., 3] = base.sprite_mask.reshape(k * f, SPR, SPR) * 255
        self.sprites = tex_array(rgba, 4)
        self.lightmap = ctx.texture((LIGHT_PAD, LIGHT_PAD), 1, dtype="f4")
        self.lightmap.filter = nearest

        self.world = ctx.program(vertex_shader=_GL_FULLSCREEN_VS,
                                 fragment_shader=_glsl(_GL_WORLD_FS))
        self.world["mult"].write(base.level_mult.astype(np.float32).tobytes())
        for name, unit in (("coldata", 0), ("rowdata", 1), ("lightmap", 2),
                           ("walls", 3), ("planes", 4), ("liquids", 5)):
            self.world[name].value = unit
        self.world_vao = ctx.vertex_array(self.world, [])

        self.sprite_prog = ctx.program(vertex_shader=_GL_SPRITE_VS,
                                       fragment_shader=_glsl(_GL_SPRITE_FS))
        self.sprite_prog["sprites"].value = 6
        self.sprite_buf = ctx.buffer(reserve=13 * 4 * 64, dynamic=True)
        self.sprite_vao = ctx.vertex_array(
            self.sprite_prog,
            [(self.sprite_buf, "4f 4f 4f 1f /i", "rect", "geo", "light",
              "layer")])

        self.tex_prog = ctx.program(vertex_shader=_GL_QUAD_VS,
                                    fragment_shader=_GL_TEXQUAD_FS)
        self.tex_vao = ctx.vertex_array(self.tex_prog, [])
        self.color_prog = ctx.program(vertex_shader=_GL_QUAD_VS,
                                      fragment_shader=_GL_COLOR_FS)
        self.color_vao = ctx.vertex_array(self.color_prog, [])
        self.overlay_tex = ctx.texture((SCREEN_W, SCREEN_H), 4)
        self.overlay_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo = None
        self.render_scale = GPU_RENDER_SCALE
        self.win = None

    # ---- sizes
    def resize(self, win_w, win_h, force=False):
        """Fit the 4:3 game into the window and size the 3D view to it."""
        win_w, win_h = max(1, win_w), max(1, win_h)
        s = min(win_w / SCREEN_W, win_h / SCREEN_H)
        vw, vh = int(SCREEN_W * s), int(SCREEN_H * s)
        self.win = (win_w, win_h)
        self.box = ((win_w - vw) // 2, (win_h - vh) // 2, vw, vh)
        w = max(160, int(vw * self.render_scale))
        h = max(100, int(round(w * VIEW_H / SCREEN_W)))
        if self.size == (w, h) and not force:
            return
        self.size = (w, h)
        self.caster = Renderer(size=(w, h), share=self.base,
                               shifts=self.base.shifts)
        self.caster.use_numba = self.use_numba
        self.scale = self.caster.scale
        ctx = self.ctx
        if self.fbo is not None:
            self.fbo.release(); self.color.release(); self.depth.release()
            self.coldata.release(); self.rowdata.release()
        self.color = ctx.texture((w, h), 4)
        self.color.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth = ctx.depth_texture((w, h))
        self.fbo = ctx.framebuffer([self.color], self.depth)
        self.coldata = ctx.texture((w, COL_ROWS), 4, dtype="f4")
        self.coldata.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.rowdata = ctx.texture((h, 3), 4, dtype="f4")
        self.rowdata.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._col = np.zeros((COL_ROWS, w, 4), np.float32)
        self._row = np.zeros((3, h, 4), np.float32)
        self._row_key = None

    # ---- drawing
    def render(self, grid, px, py, dx, dy, plx, ply, cam_z=None, sprites=(),
               t=0.0, blocks=None, pits=None, columns=None, look=0.0,
               light=None, thin=None, door_open=None):
        """Draw the 3D view into the off-screen buffer."""
        c = self.caster
        c.use_numba = self.use_numba
        if light is not None:
            c.L = light
        c.set_eye(EYE_HEIGHT if cam_z is None else cam_z)
        c.set_horizon(c.H // 2 + int(round(look * c.H)))
        caster = c.cast_numba if c.use_numba else c.cast
        dist, side, tex_id, tex_x = caster(grid, px, py, dx, dy, plx, ply,
                                           blocks, pits, columns, thin,
                                           door_open)
        W, H, hz = c.W, c.H, c.half
        line_h = (c.proj / dist).astype(np.float32)
        top = hz - (1.0 - c.cam_z) * line_h
        rdx = dx + plx * c.camera_x
        rdy = dy + ply * c.camera_x
        wlv = (c.light(px + (dist - 0.03) * rdx, py + (dist - 0.03) * rdy)
               * c.fog(dist)).astype(np.int32)
        col = self._col
        col[0, :, 0] = dist
        col[0, :, 1] = tex_id
        col[0, :, 2] = tex_x
        col[0, :, 3] = side
        col[1, :, 0] = rdx
        col[1, :, 1] = rdy
        col[1, :, 2] = wlv
        col[1, :, 3] = line_h
        col[2, :, 0] = top
        col[2, :, 1:] = 0
        if c.win is not None:
            wh, wd, wu = c.win
            col[2, :, 1] = wh
            col[2, :, 2] = wd
            col[2, :, 3] = wu
        face_d, face_u, face_s, nface = c.faces
        bs_in, bs_out, nspan = c.spans
        seg_in, seg_out, seg_type, seg_side, seg_u, nseg = c.segs
        r = 3
        if nface:
            col[r:r + MAX_FACES, :, 0] = face_d
            col[r:r + MAX_FACES, :, 1] = face_u
            col[r:r + MAX_FACES, :, 2] = face_s
        r += MAX_FACES
        if nspan:
            col[r:r + MAX_FACES + 1, :, 0] = bs_in
            col[r:r + MAX_FACES + 1, :, 1] = bs_out
        r += MAX_FACES + 1
        if nseg:
            col[r:r + MAX_PIT_SEGS, :, 0] = seg_in
            col[r:r + MAX_PIT_SEGS, :, 1] = seg_out
            col[r:r + MAX_PIT_SEGS, :, 2] = seg_type.astype(np.float32) * 2 \
                + seg_side
            col[r:r + MAX_PIT_SEGS, :, 3] = seg_u
        self.coldata.write(col.tobytes())

        key = (c.cam_z, hz)                 # per-row tables change rarely
        if key != self._row_key:
            self._row_key = key
            row = self._row
            row[0, :hz, 0] = c.ceil_dist
            row[0, :hz, 1] = c.ceil_fr
            row[0, hz:, 0] = c.row_dist
            row[0, hz:, 1] = c.row_fr
            row[0, hz:, 2] = c.top_dist
            row[0, hz:, 3] = c.top_fr
            dry, liq = -PIT_DEPTH, LIQUID_Z
            row[1, hz:, 0] = c.pit_dist[dry]
            row[1, hz:, 1] = c.pit_fr[dry]
            row[1, hz:, 2] = c.pit_dist[liq]
            row[1, hz:, 3] = c.pit_fr[liq]
            row[2, hz:, 0] = c.r_low[0]
            row[2, hz:, 1] = c.row_dist_unit
            self.rowdata.write(row.tobytes())
        self.lightmap.write(np.ascontiguousarray(
            c.L.reshape(LIGHT_PAD, LIGHT_PAD).T).tobytes())

        ctx = self.ctx
        self.fbo.use()
        ctx.viewport = (0, 0, W, H)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.depth_func = "1"                 # the world pass writes depth
        p = self.world
        for name, val in (("W", W), ("H", H), ("hz", hz),
                          ("nface", nface), ("nspan", nspan), ("nseg", nseg),
                          ("textured", int(self.textured_ceiling)),
                          ("fi", int(t * 6) % LIQUID_FRAMES),
                          ("cz", float(c.cam_z)), ("proj", float(c.proj)),
                          ("px", float(px)), ("py", float(py))):
            if name in p:                    # unused uniforms are removed
                p[name].value = val
        self.coldata.use(0); self.rowdata.use(1); self.lightmap.use(2)
        self.walls.use(3); self.planes.use(4); self.liquids.use(5)
        self.world_vao.render(moderngl.TRIANGLES, vertices=3)

        # sprites: quads tested against the depth the world wrote
        inst = self._sprite_instances(sprites, px, py, dx, dy, plx, ply,
                                      dist, t)
        self.sprite_rects = inst[1]
        if inst[0]:
            data = np.array(inst[0], np.float32).tobytes()
            if len(data) > self.sprite_buf.size:
                self.sprite_buf.orphan(len(data) * 2)
            self.sprite_buf.write(data)
            ctx.depth_func = "<"
            self.sprite_prog["W"].value = W
            self.sprite_prog["H"].value = H
            self.sprites.use(6)
            self.sprite_vao.render(moderngl.TRIANGLE_STRIP, vertices=4,
                                   instances=len(inst[0]))
        ctx.disable(moderngl.DEPTH_TEST)

    def _sprite_instances(self, sprites, px, py, dx, dy, plx, ply, zbuf, t):
        """Screen placement of each sprite (same maths as draw_sprites)."""
        c = self.caster
        inv_det = 1.0 / (plx * dy - dx * ply)
        frame_i = int(t * SPRITE_FPS) % SPRITE_FRAMES
        rows, rects = [], {}
        for spr in sprites:
            sx, sy, kind = spr[:3]
            fi = spr[3] if len(spr) > 3 and spr[3] is not None else frame_i
            z_bot = spr[4] if len(spr) > 4 else 0.0
            wsize = spr[5] if len(spr) > 5 else SPRITE_SIZE
            tag = spr[6] if len(spr) > 6 else None
            rx, ry = sx - px, sy - py
            tx = inv_det * (dy * rx - dx * ry)
            depth = inv_det * (-ply * rx + plx * ry)
            if depth < 0.1:
                continue
            unit = c.proj / depth
            size = wsize * unit
            left = c.W * 0.5 * (1 + tx / depth) - size * 0.5
            bottom = c.half + (c.cam_z - z_bot) * unit
            top = bottom - size
            x0, x1 = max(0, int(left)), min(c.W, int(left + size) + 1)
            y0, y1 = max(0, int(top)), min(c.H, int(bottom) + 1)
            if x0 >= x1 or y0 >= y1 or not (depth < zbuf[x0:x1]).any():
                continue
            lit = kind not in EMISSIVE
            m = (1.0, 1.0, 1.0)
            if lit:
                lv = int(c.light(np.array([sx]), np.array([sy]))[0]
                         * c.fog(depth))
                m = c.level_mult[min(lv, NL - 1)]
            rows.append((x0, x1, y0, y1, left, top, SPR / size, depth,
                         m[0], m[1], m[2], 1.0 if lit else 0.0,
                         kind * SPRITE_FRAMES + fi))
            if tag is not None:
                rects[tag] = (left + size * 0.5, top, size)
        return rows, rects

    def present(self, overlay, tints=()):
        """Put the 3D view, screen tints and the pygame HUD on screen."""
        ctx = self.ctx
        ctx.screen.use()
        ww, wh = self.win
        ctx.viewport = (0, 0, ww, wh)
        ctx.clear(0.0, 0.0, 0.0)
        bx, by, bw, bh = self.box

        def ndc(x, y, w, h):                     # window pixels -> NDC box
            return (x / ww * 2 - 1, y / wh * 2 - 1, w / ww * 2, h / wh * 2)

        view = ndc(bx, by + bh * BAR_H / SCREEN_H, bw, bh * VIEW_H / SCREEN_H)
        self.tex_prog["box"].value = view
        self.tex_prog["flip"].value = 0
        self.color.use(0)
        self.tex_prog["img"].value = 0
        self.tex_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        for (r, g, b), a in tints:               # full-view colour washes
            self.color_prog["box"].value = view
            self.color_prog["color"].value = (r / 255, g / 255, b / 255, a / 255)
            self.color_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        self.overlay_tex.write(pygame.image.tobytes(overlay, "RGBA"))
        self.overlay_tex.use(0)
        self.tex_prog["box"].value = ndc(bx, by, bw, bh)
        self.tex_prog["flip"].value = 1
        self.tex_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        ctx.disable(moderngl.BLEND)

    def read_view(self):
        """The 3D view as a (W, H, 3) uint8 array (for tests)."""
        w, h = self.size
        a = np.frombuffer(self.fbo.read(components=3), np.uint8)
        return np.ascontiguousarray(a.reshape(h, w, 3)[::-1].swapaxes(0, 1))


# ---------------------------------------------------------------- minimap
_minimap_cache = {}


PIT_MAP_COLORS = {PIT_DRY: (55, 45, 38), PIT_WATER: (40, 90, 210),
                  PIT_SLIME: (70, 210, 50)}


def draw_minimap(surf, grid, px, py, dx, dy, features=(), blocks=None,
                 pits=None, columns=None, torches=(), thin=None, cell=6):
    ox, oy = 10, 10
    key = (id(grid), id(blocks), id(pits), id(columns), id(torches),
           id(thin))
    if key not in _minimap_cache:              # static part: once per maze
        _minimap_cache.clear()
        m = pygame.Surface((MAP_W * cell + 4, MAP_H * cell + 4)).convert()
        m.fill((0, 0, 0))
        for x in range(MAP_W):
            for y in range(MAP_H):
                if grid[x, y]:
                    color = (160, 160, 160)
                elif blocks is not None and blocks[x, y]:
                    color = (120, 95, 55)
                elif pits is not None and pits[x, y]:
                    color = PIT_MAP_COLORS[int(pits[x, y])]
                elif thin is not None and thin[x, y] == THIN_WINDOW:
                    pygame.draw.rect(m, (160, 160, 160),
                                     (2 + x * cell, 2 + y * cell, cell, cell))
                    pygame.draw.rect(m, (120, 200, 255),
                                     (2 + x * cell + 2, 2 + y * cell, 2, cell))
                    continue
                else:
                    continue
                pygame.draw.rect(m, color, (2 + x * cell, 2 + y * cell,
                                            cell, cell))
        if columns is not None:
            for x, y in zip(*np.nonzero(columns)):
                pygame.draw.circle(m, (200, 195, 180),
                                   (int(2 + (x + 0.5) * cell),
                                    int(2 + (y + 0.5) * cell)), 2)
        for tx, ty, kind, _ in torches:
            pygame.draw.circle(m, (255, 150, 30) if kind == TORCH
                               else (255, 225, 120),
                               (int(2 + tx * cell), int(2 + ty * cell)), 2)
        for fx, fy, kind in features:
            color = (70, 150, 255) if kind == FOUNTAIN else (40, 200, 200)
            pygame.draw.circle(m, color,
                               (int(2 + fx * cell), int(2 + fy * cell)), 3)
        _minimap_cache[key] = m
    surf.blit(_minimap_cache[key], (ox - 2, oy - 2))
    cx, cy = ox + px * cell, oy + py * cell
    pygame.draw.circle(surf, (255, 60, 60), (int(cx), int(cy)), 3)
    pygame.draw.line(surf, (255, 220, 60), (cx, cy),
                     (cx + dx * cell * 2, cy + dy * cell * 2), 2)


# ---------------------------------------------------------------- status bar
FACE_W, FACE_H = 64, 72     # face art resolution (scaled up on the bar)


def draw_face(damage, look, expr):
    """Doom-style portrait of the hero.

    damage: 0 (healthy) .. 4 (badly hurt)
    look:   -1 left, 0 ahead, 1 right
    expr:   'normal', 'ouch', 'grin', 'god', 'dead'
    Returns an RGB uint8 array (FACE_W, FACE_H, 3) on the panel colour.
    """
    rng = np.random.default_rng(77)
    u, v = np.meshgrid(np.arange(FACE_W), np.arange(FACE_H), indexing="ij")
    bg = np.array([38, 40, 46])
    img = np.zeros((FACE_W, FACE_H, 3)) + bg
    mask = np.zeros((FACE_W, FACE_H), bool)
    grain = rng.normal(0, 4, size=(FACE_W, FACE_H, 1))

    def paint(region, color):
        img[:] = np.where(region[..., None], color, img)
        mask[:] = mask | region

    def ellipse(cx, cy, rx, ry):
        return ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2 <= 1

    def seg(x0, y0, x1, y1, r):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((u - x0) * dx + (v - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        return (u - x0 - t * dx) ** 2 + (v - y0 - t * dy) ** 2 <= r * r

    pale = damage * 6
    skin = np.array([228 - pale, 178 - pale, 138 - pale]) + grain
    skin_dk = skin * 0.8
    hair = np.array([92, 58, 28]) + grain
    blood = np.array([150, 10, 10])
    if expr == "dead":
        skin = skin * [0.8, 0.8, 0.85]
        skin_dk = skin * 0.8

    # armour collar and neck
    paint((v >= 62) & (np.abs(u - 31.5) < 30), np.array([78, 98, 52]) + grain)
    paint((v >= 62) & (v < 65) & (np.abs(u - 31.5) < 30),
          np.array([110, 130, 70]))
    paint((v >= 54) & (v < 66) & (np.abs(u - 31.5) < 9), skin_dk)
    # ears, head
    paint(ellipse(11, 38, 4, 6.5), skin_dk)
    paint(ellipse(52, 38, 4, 6.5), skin_dk)
    paint(ellipse(31.5, 37, 20, 25), skin)
    paint(ellipse(31.5, 46, 16, 15), skin)             # jaw
    # cheek shading: lit from the left
    shade = np.clip((u - 31.5) / 20, 0, 1)[..., None] * 0.18
    head = ellipse(31.5, 37, 20, 25) | ellipse(31.5, 46, 16, 15)
    img[:] = np.where(head[..., None], img * (1 - shade), img)
    # hair: a cap with a jagged fringe
    fringe = 22 + 2.5 * np.sin(u * 0.9) + 1.5 * np.sin(u * 2.3)
    paint(ellipse(31.5, 27, 22, 17) & (v < fringe), hair)
    paint(ellipse(12, 30, 3, 8) | ellipse(51, 30, 3, 8), hair)   # sideburns

    # eyes
    ey = 35
    if expr == "dead":
        for ex in (22, 41):
            paint(seg(ex - 3, ey - 3, ex + 3, ey + 3, 0.9), np.array([60, 20, 20]))
            paint(seg(ex - 3, ey + 3, ex + 3, ey - 3, 0.9), np.array([60, 20, 20]))
    elif expr == "ouch":
        for ex in (22, 41):                               # squeezed shut
            paint(seg(ex - 4, ey, ex + 4, ey + 1, 0.9), np.array([60, 30, 20]))
    else:
        for ex in (22, 41):
            if expr == "god":
                paint(ellipse(ex, ey, 5, 3.2), np.array([255, 230, 90]))
                paint(ellipse(ex, ey, 2.5, 1.8), np.array([255, 255, 230]))
            else:
                paint(ellipse(ex, ey, 5, 3.2), np.array([245, 245, 240]))
                px_ = ex + look * 2.5
                paint(ellipse(px_, ey, 2.2, 2.4) & ellipse(ex, ey, 5, 3.2),
                      np.array([50, 90, 150]))
                paint(ellipse(px_, ey, 1, 1.2), np.array([10, 10, 20]))
    # brows: level, angry (god/grin) or pained (ouch)
    tilt = {"ouch": -2.0, "grin": 2.0, "god": 2.5}.get(expr, 0.0)
    brow = np.array([70, 42, 20])
    paint(seg(16, ey - 6 - tilt / 2, 27, ey - 6 + tilt / 2, 1.2), brow)
    paint(seg(36, ey - 6 + tilt / 2, 47, ey - 6 - tilt / 2, 1.2), brow)
    # nose
    paint(seg(31.5, ey + 1, 29.5, ey + 10, 1.2), skin_dk)
    paint(seg(29.5, ey + 10, 34, ey + 10, 1.0), skin_dk * 0.9)
    # mouth
    my = 52
    if expr == "ouch" or expr == "dead":
        paint(ellipse(31.5, my, 5.5, 4), np.array([70, 15, 15]))
        paint(ellipse(31.5, my - 2.5, 4.5, 1.2), np.array([235, 230, 215]))
    elif expr in ("grin", "god"):
        curve = my - 1 + ((u - 31.5) / 9) ** 2 * -3
        smile = (np.abs(u - 31.5) < 9) & (v > curve - 1) & (v < curve + 3.5)
        paint(smile, np.array([90, 20, 20]))
        paint(smile & (v < curve + 1.5), np.array([240, 235, 220]))
    else:
        paint(seg(25, my, 38, my - 0.5, 1.1), np.array([130, 50, 45]))

    # damage: cuts, bruises and blood, getting worse
    if damage >= 1:
        paint(seg(40, 44, 45, 47, 0.8), blood)               # cheek cut
    if damage >= 2:
        bruise = ellipse(22, ey + 4, 5, 2.5)
        img[:] = np.where(bruise[..., None], img * [0.75, 0.6, 0.85], img)
        paint(seg(19, 24, 21, 31, 0.9), blood)                # forehead
    if damage >= 3:
        paint(seg(21, 31, 20, 44, 0.8), blood * 0.9)          # dripping
        paint(seg(35, my + 2, 37, 60, 0.9), blood)            # from the mouth
        bruise = ellipse(43, ey + 5, 5, 3)
        img[:] = np.where(bruise[..., None], img * [0.75, 0.6, 0.85], img)
    if damage >= 4:
        for bx, by, br in ((44, 27, 2.6), (15, 45, 2.2), (27, 20, 2),
                           (47, 50, 1.8)):
            paint(ellipse(bx, by, br, br * 1.3) & head, blood * 1.1)
        paint(seg(44, 27, 42, 40, 1.1), blood)
        paint(seg(15, 45, 16, 55, 0.9), blood)

    # dark outline
    dil = mask.copy()
    dil[1:] |= mask[:-1]; dil[:-1] |= mask[1:]
    dil[:, 1:] |= mask[:, :-1]; dil[:, :-1] |= mask[:, 1:]
    img[dil & ~mask] = [15, 15, 18]
    return np.clip(img, 0, 255).astype(np.uint8)


_TEXT_CACHE = {}


def text(font, s, color):
    """font.render with a cache: most on-screen text doesn't change."""
    key = (id(font), s, color)
    surf = _TEXT_CACHE.get(key)
    if surf is None:
        if len(_TEXT_CACHE) > 500:
            _TEXT_CACHE.clear()
        surf = _TEXT_CACHE[key] = font.render(s, True, color).convert_alpha()
    return surf


class StatusBar:
    """Wolfenstein/Doom-style bar: SCORE | HEALTH | face | MANA | POWER."""

    PANELS = {"score": (6, 176), "health": (182, 352), "face": (358, 442),
              "mana": (448, 618), "power": (624, 794)}

    def __init__(self):
        self.font_lbl = pygame.font.SysFont("monospace", 15, bold=True)
        self.font_num = pygame.font.SysFont("monospace", 40, bold=True)
        self.faces = {}
        self.look, self.look_t = 0, 1.0
        self.rng = np.random.default_rng()
        self.bg = self._make_background()

    def _make_background(self):
        rng = np.random.default_rng(9)
        a = np.zeros((SCREEN_W, BAR_H, 3)) + [44, 50, 68]
        a += rng.normal(0, 5, size=(SCREEN_W, BAR_H, 1))
        a[:, :3] = [90, 98, 120]                    # top highlight edge
        a[:, -2:] = [20, 22, 30]
        surf = pygame.surfarray.make_surface(
            np.clip(a, 0, 255).astype(np.uint8)).convert()
        for x0, x1 in self.PANELS.values():         # sunken panels
            r = pygame.Rect(x0, 8, x1 - x0, BAR_H - 16)
            pygame.draw.rect(surf, (16, 18, 26), r)
            pygame.draw.line(surf, (10, 10, 14), r.topleft, r.topright, 2)
            pygame.draw.line(surf, (10, 10, 14), r.topleft, r.bottomleft, 2)
            pygame.draw.line(surf, (100, 108, 130), r.bottomleft, r.bottomright, 2)
            pygame.draw.line(surf, (100, 108, 130), r.topright, r.bottomright, 2)
        return surf

    def face(self, damage, look, expr):
        key = (damage, look, expr)
        if key not in self.faces:
            s = pygame.surfarray.make_surface(draw_face(damage, look, expr))
            self.faces[key] = pygame.transform.scale(s, (74, 82)).convert()
        return self.faces[key]

    def _label(self, surf, label, panel, color, y=12):
        x0, x1 = self.PANELS[panel]
        t = text(self.font_lbl, label, color)
        surf.blit(t, ((x0 + x1 - t.get_width()) // 2, VIEW_H + y))

    def _number(self, surf, label, panel, color):
        x0, x1 = self.PANELS[panel]
        t = text(self.font_num, label, color)
        sh = text(self.font_num, label, (0, 0, 0))
        x = (x0 + x1 - t.get_width()) // 2
        surf.blit(sh, (x + 2, VIEW_H + 30))
        surf.blit(t, (x, VIEW_H + 28))

    def _meter(self, surf, panel, frac, color):
        x0, x1 = self.PANELS[panel]
        r = pygame.Rect(x0 + 12, VIEW_H + 76, x1 - x0 - 24, 8)
        pygame.draw.rect(surf, (40, 40, 48), r)
        pygame.draw.rect(surf, color, (r.x, r.y, int(r.w * max(0, frac)), r.h))
        pygame.draw.rect(surf, (0, 0, 0), r, 1)

    def draw(self, surf, dt, score, health, mana, invuln, expr, clock_t):
        surf.blit(self.bg, (0, VIEW_H))
        # score
        self._label(surf, "SCORE", "score", (200, 200, 220))
        self._number(surf, f"{score}", "score", (240, 240, 250))
        # health: colour warns as it drops
        if health > 50:
            hc = (240, 230, 200)
        elif health > 25:
            hc = (255, 150, 40)
        else:
            hc = (255, 40, 40) if int(clock_t * 4) % 2 else (150, 20, 20)
        self._label(surf, "HEALTH", "health", (230, 90, 90))
        self._number(surf, f"{max(0, int(health))}%", "health", hc)
        self._meter(surf, "health", health / 100, (210, 30, 40))
        # mana
        self._label(surf, "MANA", "mana", (190, 120, 255))
        self._number(surf, f"{int(mana)}%", "mana",
                     (220, 190, 255) if mana >= FIREBALL_MANA else (120, 90, 140))
        self._meter(surf, "mana", mana / 100, (150, 60, 230))
        # power-up
        self._label(surf, "INVULNERABLE", "power",
                    (255, 220, 80) if invuln > 0 else (110, 110, 120))
        if invuln > 0:
            self._number(surf, f"{int(math.ceil(invuln))}s", "power",
                         (255, 230, 90))
            self._meter(surf, "power", invuln / INVULN_TIME, (255, 210, 40))
        else:
            self._number(surf, "--", "power", (80, 80, 90))
        # face: glances around every so often
        self.look_t -= dt
        if self.look_t <= 0:
            self.look = int(self.rng.choice([-1, 0, 0, 1]))
            self.look_t = 0.6 + self.rng.random() * 1.2
        damage = min(4, max(0, int((100 - health) / 20)))
        x0, x1 = self.PANELS["face"]
        look = 0 if expr in ("ouch", "dead") else self.look
        surf.blit(self.face(damage, look, expr),
                  ((x0 + x1 - 74) // 2, VIEW_H + 9))


def open_display(fullscreen):
    """Open the 800x600 game display. SCALED keeps the game drawing at
    800x600 and lets the graphics card scale it to fill the monitor
    (keeping the 4:3 shape) in fullscreen, or to fit a resizable window."""
    flags = pygame.SCALED | (pygame.FULLSCREEN if fullscreen else 0)
    try:
        return pygame.display.set_mode((SCREEN_W, SCREEN_H), flags), fullscreen
    except pygame.error:                      # no scaling support: plain
        return pygame.display.set_mode((SCREEN_W, SCREEN_H)), False


def set_gl_mode(fullscreen):
    """Fullscreen at the desktop resolution, or a resizable 800x600
    window. pygame keeps the same OpenGL context when switching."""
    flags = pygame.OPENGL | pygame.DOUBLEBUF
    if fullscreen:
        pygame.display.set_mode((0, 0), flags | pygame.FULLSCREEN)
    else:
        pygame.display.set_mode((SCREEN_W, SCREEN_H), flags | pygame.RESIZABLE)


def open_gl_display(fullscreen):
    """An OpenGL window (fullscreen at the desktop resolution, or a
    resizable 800x600 window) and its moderngl context, or None."""
    if not HAVE_GL:
        return None
    for attr, val in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3),
                      (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                      (pygame.GL_CONTEXT_PROFILE_MASK,
                       pygame.GL_CONTEXT_PROFILE_CORE)):
        pygame.display.gl_set_attribute(attr, val)
    try:
        set_gl_mode(fullscreen)
        return moderngl.create_context(require=330)
    except Exception as e:                    # no OpenGL 3.3: use the CPU
        print("GPU renderer unavailable, using the CPU renderer:", e)
        return None


def toggle_fullscreen(screen, fullscreen):
    """Switch between fullscreen and a window; returns (screen, state)."""
    try:
        if pygame.display.toggle_fullscreen():  # works with SCALED displays
            return pygame.display.get_surface(), not fullscreen
    except pygame.error:
        pass
    return open_display(not fullscreen)       # fallback: reopen the display


# ---------------------------------------------------------------- sound
SAMPLE_RATE = 44100
SOUND_VOLUME = 0.7          # master volume 0..1


def _band_noise(rng, n, lo, hi):
    """White noise filtered to roughly lo..hi Hz (soft edges), peak 1."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    centre, width = math.sqrt(lo * hi), math.log(hi / lo) / 2
    with np.errstate(divide="ignore"):
        shape = np.exp(-((np.log(np.maximum(f, 1)) - math.log(centre))
                         / width) ** 2)
    out = np.fft.irfft(spec * shape, n)
    return out / (np.abs(out).max() + 1e-9)


def synth_fireball():
    """Fireball launch: a rushing 'fwoosh' with a hiss at the start, a
    low thump that drops in pitch, and crackles of flame. Mono float."""
    rng = np.random.default_rng(101)
    dur = 0.65
    n = int(SAMPLE_RATE * dur)
    t = np.arange(n) / SAMPLE_RATE
    # body of the whoosh: mid-band noise, fast swell then a long tail
    whoosh = _band_noise(rng, n, 180, 1100) * \
        (1 - np.exp(-t / 0.018)) * np.exp(-t / 0.20)
    # bright hiss of ignition, gone quickly
    hiss = _band_noise(rng, n, 2000, 7000) * \
        (1 - np.exp(-t / 0.004)) * np.exp(-t / 0.06)
    # thump: a sine sweeping 190 Hz -> 55 Hz
    freq = 55 + 135 * np.exp(-t / 0.07)
    thump = np.sin(2 * np.pi * np.cumsum(freq) / SAMPLE_RATE) * \
        (1 - np.exp(-t / 0.003)) * np.exp(-t / 0.11)
    # crackle: short random pops of noise, thinning out
    crackle = np.zeros(n)
    pop = _band_noise(rng, 220, 800, 5000) * np.exp(-np.arange(220) / 40)
    for _ in range(70):
        at = int(rng.exponential(0.14) * SAMPLE_RATE)
        if at + 220 < n:
            crackle[at:at + 220] += pop * rng.uniform(0.3, 1.0) * \
                rng.choice([-1, 1])
    mix = 0.6 * whoosh + 0.3 * hiss + 0.55 * thump + 0.22 * crackle
    fade = np.clip((dur - t) / 0.03, 0, 1)            # no click at the end
    mix *= fade
    return mix / (np.abs(mix).max() + 1e-9) * 0.9


def _env(t, attack, decay):
    """Quick attack, exponential decay."""
    return (1 - np.exp(-t / attack)) * np.exp(-t / decay)


def _voice(t, f0, formants, rough=0.0, breath=0.0, seed=0):
    """Formant voice by additive synthesis: every harmonic of a buzzy
    vocal source is weighted by vowel resonances (which may glide).

    f0: pitch per sample (Hz). formants: [(F, B, a)] where F (and B, a)
    may be arrays per sample. rough: growl (a subharmonic flutter).
    breath: hiss mixed in, shaped by the same resonances."""
    rng = np.random.default_rng(seed)
    n = len(t)
    jitter = np.cumsum(rng.normal(0, 1, n))
    jitter = (jitter - np.linspace(jitter[0], jitter[-1], n)) / (np.abs(jitter).max() + 1e-9)
    f0 = f0 * (1 + 0.012 * jitter)                   # natural wobble
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    out = np.zeros(n)
    kmax = int(5500 / f0.min())
    for k in range(1, kmax + 1):
        fk = k * f0
        amp = sum(a / (1 + ((fk - F) / B) ** 2) for F, B, a in formants)
        amp = amp * k ** -0.6 * (fk < 6000)
        out += amp * np.sin(k * phase)
    if rough:                                        # growl: half-pitch flutter
        out *= 1 + rough * np.sin(phase / 2 + 0.3 * np.sin(phase / 3))
    if breath:
        noise = _band_noise(rng, n, 400, 4000)
        out = out / (np.abs(out).max() + 1e-9) + breath * noise
    return out / (np.abs(out).max() + 1e-9)


def _glide(t, a, b, tau):
    """Smooth move from a to b with time constant tau."""
    return b + (a - b) * np.exp(-t / tau)


def synth_arrow(seed):
    """Bow shot: a low bowstring twang and the arrow's thin whoosh."""
    rng = np.random.default_rng(300 + seed)
    t = np.arange(int(0.45 * SAMPLE_RATE)) / SAMPLE_RATE
    f = (176, 196, 211)[seed % 3] * (1 - 0.04 * (1 - np.exp(-t / 0.05)))
    ph = 2 * np.pi * np.cumsum(f) / SAMPLE_RATE
    twang = sum((1 / k) * np.sin(k * ph) * np.exp(-t * (7 + 3.5 * k))
                for k in range(1, 9)) * (1 - np.exp(-t / 0.0015))
    whoosh = _band_noise(rng, len(t), 1800, 6500) * _env(t, 0.006, 0.07)
    thrum = _band_noise(rng, len(t), 120, 400) * _env(t, 0.002, 0.03)
    mix = 0.75 * twang + 0.32 * whoosh + 0.25 * thrum
    return mix / (np.abs(mix).max() + 1e-9) * 0.9


def synth_explosion(seed):
    """Fireball impact: a sharp crack, a deep boom and a crackling tail."""
    rng = np.random.default_rng(400 + seed)
    dur = 1.1
    t = np.arange(int(dur * SAMPLE_RATE)) / SAMPLE_RATE
    n = len(t)
    crack = _band_noise(rng, n, 1500, 9000) * _env(t, 0.0008, 0.025)
    body = _band_noise(rng, n, 250, 1800) * _env(t, 0.002, 0.16)
    rumble = _band_noise(rng, n, 35, 250) * _env(t, 0.004, 0.38)
    f = 34 + 46 * np.exp(-t / 0.09)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SAMPLE_RATE) * _env(t, 0.002, 0.22)
    crackle = np.zeros(n)
    pop = _band_noise(rng, 260, 900, 6000) * np.exp(-np.arange(260) / 45)
    for _ in range(45):
        at = int((0.05 + rng.exponential(0.22)) * SAMPLE_RATE)
        if at + 260 < n:
            crackle[at:at + 260] += pop * rng.uniform(0.2, 0.8) * rng.choice([-1, 1])
    mix = 0.45 * crack + 0.5 * body + 0.8 * rumble + 0.75 * boom + 0.2 * crackle
    mix *= np.clip((dur - t) / 0.05, 0, 1)
    return mix / (np.abs(mix).max() + 1e-9) * 0.95


def synth_goblin_voice(kind, seed):
    """Goblin noises: 'growl', 'snarl', 'shout' (Grah!) and 'cackle'."""
    sr = SAMPLE_RATE
    if kind == "growl":                  # low, rough "uhhrrr"
        t = np.arange(int(0.95 * sr)) / sr
        f0 = 92 + 10 * np.sin(2 * np.pi * 1.3 * t + seed) - 12 * t
        fm = [(600, 90, 1.0), (1050, 110, 0.6), (2400, 160, 0.25)]
        v = _voice(t, f0, fm, rough=0.85, breath=0.15, seed=seed)
        env = np.minimum(1, t / 0.09) * np.clip((0.95 - t) / 0.3, 0, 1) * \
            (0.85 + 0.15 * np.sin(2 * np.pi * 2.1 * t))
    elif kind == "snarl":                # hissing "ahh-ehh"
        t = np.arange(int(0.7 * sr)) / sr
        f0 = _glide(t, 165, 110, 0.25)
        fm = [(_glide(t, 760, 560, 0.2), 95, 1.0),
              (_glide(t, 1200, 1800, 0.2), 120, 0.7), (2600, 170, 0.3)]
        v = _voice(t, f0, fm, rough=0.5, breath=0.45, seed=seed)
        env = np.minimum(1, t / 0.03) * np.clip((0.7 - t) / 0.25, 0, 1)
    elif kind == "shout":                # "GRAH!"
        t = np.arange(int(0.55 * sr)) / sr
        f0 = 150 + 95 * np.exp(-((t - 0.16) / 0.11) ** 2) + 20 * (t > 0.16)
        f1 = np.where(t < 0.05, 320 + 9000 * t, 820)        # g -> aa
        fm = [(f1, 100, 1.0), (_glide(t, 900, 1320, 0.04), 120, 0.75),
              (2650, 170, 0.35)]
        v = _voice(t, f0, fm, rough=0.35, breath=0.12, seed=seed)
        env = np.minimum(1, t / 0.012) * np.clip((0.55 - t) / 0.2, 0, 1)
    else:                                # cackle: "heh-heh-heh-heh"
        t = np.arange(int(0.75 * sr)) / sr
        rng = np.random.default_rng(seed)
        f0 = np.full(len(t), 240.0)
        env = np.zeros(len(t))
        for i in range(5):
            st = i * 0.14
            f0[(t >= st) & (t < st + 0.12)] = 225 + 45 * rng.random() - 8 * i
            tt = t - st
            env += np.where((tt >= 0) & (tt < 0.12),
                            np.minimum(1, tt / 0.012) * np.exp(-tt / 0.05), 0)
        fm = [(560, 80, 1.0), (1850, 120, 0.8), (2650, 160, 0.35)]
        v = _voice(t, f0, fm, rough=0.2, breath=0.5, seed=seed)
    v = v * env
    return v / (np.abs(v).max() + 1e-9) * 0.9


def synth_goblin_death(seed):
    """Dying scream that falls away into a gurgle, then a thud."""
    sr = SAMPLE_RATE
    dur = 1.35
    t = np.arange(int(dur * sr)) / sr
    f0 = 115 + 175 * np.exp(-t / 0.38)
    f0 = f0 * (1 + 0.04 * np.minimum(1, t / 0.6) * np.sin(2 * np.pi * 7 * t))
    fm = [(_glide(t, 820, 480, 0.4), 100, 1.0),
          (_glide(t, 1350, 820, 0.4), 120, 0.7), (2550, 170, 0.3)]
    v = _voice(t, f0, fm, rough=0.3, breath=0.2, seed=500 + seed)
    gurgle = 1 + 0.7 * np.minimum(1, t / 0.9) * np.sin(2 * np.pi * 23 * t)
    env = np.minimum(1, t / 0.02) * np.clip((1.05 - t) / 0.45, 0, 1)
    v = v * gurgle * env
    th = np.clip(t - 1.08, 0, None)                    # body hits the floor
    thud = np.sin(2 * np.pi * 62 * th) * np.exp(-th / 0.07) * (t >= 1.08)
    rng = np.random.default_rng(600 + seed)
    thud += _band_noise(rng, len(t), 80, 500) * np.exp(-th / 0.04) * (t >= 1.08) * 0.6
    mix = v / (np.abs(v).max() + 1e-9) * 0.85 + 0.7 * thud
    return mix / (np.abs(mix).max() + 1e-9) * 0.9


def synth_victory():
    """A short triumphant fanfare: a rising D-major arpeggio, then a held
    chord, on bright brassy tones with a bell on top."""
    sr = SAMPLE_RATE
    notes = [(62, 0.0, 0.22), (66, 0.18, 0.22), (69, 0.36, 0.22),
             (74, 0.54, 1.6), (66, 0.54, 1.6), (69, 0.54, 1.6), (50, 0.54, 1.6)]
    dur = 2.4
    n = int(dur * sr)
    out = np.zeros(n)
    for m, st, length in notes:
        f = 440.0 * 2 ** ((m - 69) / 12)
        t = np.arange(int((length + 0.4) * sr)) / sr
        env = np.minimum(1, t / 0.02) * np.where(
            t < length, 1 - 0.3 * t / max(length, 0.01),
            0.7 * np.exp(-(t - length) / 0.12))
        vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3)
        ph = 2 * np.pi * f * np.cumsum(vib) / sr
        brass = sum(a * np.sin(k * ph) for k, a in
                    ((1, 1.0), (2, 0.6), (3, 0.45), (4, 0.3), (5, 0.18),
                     (6, 0.1)))
        bell = np.sin(2 * np.pi * f * 2 * t) * np.exp(-t / 0.5) * 0.3
        sig = (brass + bell) * env
        i0 = int(st * sr)
        k = min(len(sig), n - i0)
        out[i0:i0 + k] += sig[:k]
    out *= np.clip((dur - np.arange(n) / sr) / 0.2, 0, 1)
    return out / (np.abs(out).max() + 1e-9) * 0.9


def synth_lever(seed):
    """The torch-lever turning: a metallic clack and a deep knock as some
    mechanism inside the wall lets go."""
    rng = np.random.default_rng(1100 + seed)
    t = np.arange(int(0.7 * SAMPLE_RATE)) / SAMPLE_RATE
    n = len(t)
    clack = _band_noise(rng, n, 1200, 6000) * _env(t, 0.0005, 0.012)
    ring = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, d in
               ((410, 0.09), (1030, 0.05), (1720, 0.03))) * 0.3
    tk = np.clip(t - 0.18, 0, None)
    knock = (np.sin(2 * np.pi * (70 + 50 * np.exp(-tk / 0.02)) * tk)
             * _env(tk, 0.001, 0.09) * (t >= 0.18))
    knock += _band_noise(rng, n, 80, 600) * _env(tk, 0.001, 0.05) * \
        (t >= 0.18) * 0.5
    mix = 0.6 * clack + ring + 0.9 * knock
    return mix / (np.abs(mix).max() + 1e-9) * 0.9


def synth_stone_grind(seed):
    """A heavy stone wall grinding aside: rough, juddering scraping over a
    low rumble, ending in a dull thud."""
    rng = np.random.default_rng(1200 + seed)
    dur = 2.4
    t = np.arange(int(dur * SAMPLE_RATE)) / SAMPLE_RATE
    n = len(t)
    judder = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 7.3 * t
                                       + 2 * np.sin(2 * np.pi * 1.1 * t)))
    stutter = np.repeat(rng.uniform(0.5, 1.0, n // 600 + 1), 600)[:n]
    scrape = _band_noise(rng, n, 180, 1800) * judder * stutter
    grit = _band_noise(rng, n, 1500, 5000) * judder * 0.25
    rumble = _band_noise(rng, n, 25, 140)
    body = np.minimum(1, t / 0.15) * np.clip((1.75 - t) / 0.25, 0, 1)
    th = np.clip(t - 1.75, 0, None)
    thud = (np.sin(2 * np.pi * 48 * th) * np.exp(-th / 0.12)
            + _band_noise(rng, n, 50, 400) * np.exp(-th / 0.08)) * (t >= 1.75)
    mix = (0.7 * scrape + grit + 0.9 * rumble) * body + 0.9 * thud
    mix *= np.clip((dur - t) / 0.1, 0, 1)
    return mix / (np.abs(mix).max() + 1e-9) * 0.95


def synth_crossbow(seed):
    """Crossbow shot: the trigger's clack, a taut, high string snap and a
    short, fast whoosh."""
    rng = np.random.default_rng(700 + seed)
    t = np.arange(int(0.4 * SAMPLE_RATE)) / SAMPLE_RATE
    clack = _band_noise(rng, len(t), 1500, 7000) * _env(t, 0.0003, 0.006)
    f = (330, 352, 370)[seed % 3]
    ph = 2 * np.pi * f * t
    snap = sum((1 / k) * np.sin(k * ph + k) * np.exp(-t * (28 + 9 * k))
               for k in range(1, 10)) * (1 - np.exp(-t / 0.0007))
    thunk = np.sin(2 * np.pi * (95 + 60 * np.exp(-t / 0.02)) * t) * \
        _env(t, 0.001, 0.035)                       # the prod slamming home
    whoosh = _band_noise(rng, len(t), 2500, 8000) * _env(t, 0.004, 0.04)
    mix = 0.5 * clack + 0.7 * snap + 0.6 * thunk + 0.25 * whoosh
    return mix / (np.abs(mix).max() + 1e-9) * 0.9


def synth_orc_voice(kind, seed):
    """Orc noises, deeper and heavier than a goblin's: 'grunt' (hrrmph),
    'roar' (RAAWR!) and 'laugh' (hur-hur-hur)."""
    sr = SAMPLE_RATE
    if kind == "grunt":
        t = np.arange(int(0.6 * sr)) / sr
        f0 = 78 + 8 * np.sin(2 * np.pi * 2 * t + seed) - 10 * t
        fm = [(480, 85, 1.0), (850, 110, 0.55), (2200, 160, 0.2)]
        v = _voice(t, f0, fm, rough=0.95, breath=0.25, seed=40 + seed)
        env = np.minimum(1, t / 0.03) * np.clip((0.6 - t) / 0.35, 0, 1)
    elif kind == "roar":
        t = np.arange(int(1.1 * sr)) / sr
        f0 = 85 + 70 * np.exp(-((t - 0.3) / 0.22) ** 2) - 15 * t
        fm = [(np.where(t < 0.08, 380 + 4000 * t, 700), 110, 1.0),
              (_glide(t, 900, 1150, 0.08), 130, 0.7), (2300, 180, 0.3)]
        v = _voice(t, f0, fm, rough=0.7, breath=0.3, seed=50 + seed)
        env = np.minimum(1, t / 0.04) * np.clip((1.1 - t) / 0.45, 0, 1)
    else:                                       # laugh
        t = np.arange(int(0.95 * sr)) / sr
        rng = np.random.default_rng(60 + seed)
        f0 = np.full(len(t), 105.0)
        env = np.zeros(len(t))
        for i in range(4):
            st = i * 0.21
            f0[(t >= st) & (t < st + 0.18)] = 112 + 18 * rng.random() - 6 * i
            tt = t - st
            env += np.where((tt >= 0) & (tt < 0.18),
                            np.minimum(1, tt / 0.02) * np.exp(-tt / 0.07), 0)
        fm = [(520, 90, 1.0), (900, 110, 0.6), (2300, 160, 0.25)]
        v = _voice(t, f0, fm, rough=0.6, breath=0.35, seed=60 + seed)
    v = v * env
    return v / (np.abs(v).max() + 1e-9) * 0.9


def synth_orc_death(seed):
    """A deep dying bellow that chokes off, then armour clanking down."""
    sr = SAMPLE_RATE
    dur = 1.6
    t = np.arange(int(dur * sr)) / sr
    f0 = 70 + 110 * np.exp(-t / 0.45)
    fm = [(_glide(t, 720, 420, 0.5), 110, 1.0),
          (_glide(t, 1150, 760, 0.5), 130, 0.6), (2300, 180, 0.25)]
    v = _voice(t, f0, fm, rough=0.6, breath=0.25, seed=800 + seed)
    v *= np.minimum(1, t / 0.03) * np.clip((1.2 - t) / 0.5, 0, 1)
    rng = np.random.default_rng(810 + seed)
    th = np.clip(t - 1.2, 0, None)
    hit = t >= 1.2
    thud = np.sin(2 * np.pi * 55 * th) * np.exp(-th / 0.09) * hit
    clank = sum(np.sin(2 * np.pi * f * th) * np.exp(-th / d)
                for f, d in ((523, 0.12), (1187, 0.08), (1960, 0.05),
                             (2810, 0.04))) * hit * 0.35
    clank += _band_noise(rng, len(t), 1500, 6000) * np.exp(-th / 0.015) * hit * 0.4
    mix = v / (np.abs(v).max() + 1e-9) * 0.8 + 0.8 * thud + clank
    return mix / (np.abs(mix).max() + 1e-9) * 0.9


def synth_minotaur_voice(kind, seed):
    """Minotaur: a huge, rumbling bull's 'bellow' or a snorting 'snort'."""
    sr = SAMPLE_RATE
    rng = np.random.default_rng(900 + seed)
    if kind == "bellow":
        dur = 1.7
        t = np.arange(int(dur * sr)) / sr
        f0 = 58 + 22 * np.exp(-((t - 0.55) / 0.4) ** 2) - 6 * t
        fm = [(_glide(t, 330, 520, 0.25), 90, 1.0),
              (_glide(t, 650, 900, 0.3), 110, 0.6), (1900, 170, 0.25)]
        v = _voice(t, f0, fm, rough=1.0, breath=0.35, seed=910 + seed)
        v *= np.minimum(1, t / 0.12) * np.clip((dur - t) / 0.6, 0, 1)
        rumble = _band_noise(rng, len(t), 30, 120) * \
            np.minimum(1, t / 0.2) * np.clip((dur - t) / 0.6, 0, 1)
        mix = v + 0.35 * rumble
    else:                                       # two hard snorts
        dur = 0.75
        t = np.arange(int(dur * sr)) / sr
        mix = np.zeros(len(t))
        for st, a in ((0.0, 1.0), (0.32, 0.8)):
            tt = np.clip(t - st, 0, None)
            on = t >= st
            mix += a * on * (_band_noise(rng, len(t), 250, 2500)
                             * _env(tt, 0.008, 0.09)
                             + 0.5 * _band_noise(rng, len(t), 60, 250)
                             * _env(tt, 0.01, 0.12))
    return mix / (np.abs(mix).max() + 1e-9) * 0.9


def synth_minotaur_death(seed):
    """A long, falling bellow that sags into a groan, then a ground-shaking
    crash as the giant hits the floor."""
    sr = SAMPLE_RATE
    dur = 2.3
    t = np.arange(int(dur * sr)) / sr
    f0 = 45 + 55 * np.exp(-t / 0.6)
    f0 = f0 * (1 + 0.05 * np.minimum(1, t / 1.0) * np.sin(2 * np.pi * 5 * t))
    fm = [(_glide(t, 560, 320, 0.7), 95, 1.0),
          (_glide(t, 950, 620, 0.7), 115, 0.55), (1800, 170, 0.2)]
    v = _voice(t, f0, fm, rough=1.0, breath=0.3, seed=950 + seed)
    v *= np.minimum(1, t / 0.05) * np.clip((1.75 - t) / 0.7, 0, 1)
    rng = np.random.default_rng(960 + seed)
    th = np.clip(t - 1.75, 0, None)
    hit = t >= 1.75
    crash = (np.sin(2 * np.pi * (32 + 30 * np.exp(-th / 0.05)) * th)
             * np.exp(-th / 0.25) * hit
             + _band_noise(rng, len(t), 40, 400) * np.exp(-th / 0.2) * hit
             + 0.4 * _band_noise(rng, len(t), 400, 3000)
             * np.exp(-th / 0.03) * hit)
    mix = v / (np.abs(v).max() + 1e-9) * 0.75 + 0.9 * crash
    mix *= np.clip((dur - t) / 0.1, 0, 1)
    return mix / (np.abs(mix).max() + 1e-9) * 0.95


def synth_axe_swing(seed):
    """A heavy axe whooshing through the air (pitch rises, then falls)."""
    rng = np.random.default_rng(980 + seed)
    dur = 0.45
    t = np.arange(int(dur * SAMPLE_RATE)) / SAMPLE_RATE
    n = len(t)
    env = np.exp(-((t - 0.2) / 0.09) ** 2)
    lo = _band_noise(rng, n, 150, 700)
    hi = _band_noise(rng, n, 700, 2600)
    mix = (0.7 * lo + 0.5 * hi * np.exp(-((t - 0.2) / 0.05) ** 2)) * env
    return mix / (np.abs(mix).max() + 1e-9) * 0.9


def synth_axe_hit(seed):
    """The axe connecting: a meaty thud and a crunch."""
    rng = np.random.default_rng(990 + seed)
    t = np.arange(int(0.5 * SAMPLE_RATE)) / SAMPLE_RATE
    n = len(t)
    thud = np.sin(2 * np.pi * (60 + 80 * np.exp(-t / 0.03)) * t) * \
        _env(t, 0.001, 0.1)
    crunch = _band_noise(rng, n, 500, 4000) * _env(t, 0.001, 0.05)
    body = _band_noise(rng, n, 100, 600) * _env(t, 0.002, 0.08)
    mix = 0.9 * thud + 0.45 * crunch + 0.5 * body
    return mix / (np.abs(mix).max() + 1e-9) * 0.95


SFX_VARIANTS = {             # name -> (synth function, number of variants)
    "arrow": (synth_arrow, 3),
    "explode": (synth_explosion, 3),
    "growl": (lambda i: synth_goblin_voice("growl", i), 2),
    "snarl": (lambda i: synth_goblin_voice("snarl", i), 2),
    "shout": (lambda i: synth_goblin_voice("shout", i), 2),
    "cackle": (lambda i: synth_goblin_voice("cackle", i), 2),
    "death": (synth_goblin_death, 2),
    "crossbow": (synth_crossbow, 3),
    "orc_grunt": (lambda i: synth_orc_voice("grunt", i), 2),
    "orc_roar": (lambda i: synth_orc_voice("roar", i), 2),
    "orc_laugh": (lambda i: synth_orc_voice("laugh", i), 2),
    "orc_death": (synth_orc_death, 2),
    "mino_bellow": (lambda i: synth_minotaur_voice("bellow", i), 2),
    "mino_snort": (lambda i: synth_minotaur_voice("snort", i), 2),
    "mino_death": (synth_minotaur_death, 1),
    "axe_swing": (synth_axe_swing, 2),
    "axe_hit": (synth_axe_hit, 2),
    "lever": (synth_lever, 1),
    "grind": (synth_stone_grind, 1),
}
# what each monster says when it's near, and when it dies
CHATTER = {"goblin": ["growl", "snarl", "shout", "cackle"],
           "orc": ["orc_grunt", "orc_roar", "orc_laugh"],
           "minotaur": ["mino_bellow", "mino_snort", "mino_snort"]}
DEATH_SOUND = {"goblin": "death", "orc": "orc_death", "minotaur": "mino_death"}
HEAR_DIST = 12.0            # cells: beyond this, positional sounds are silent
GOBLIN_CHATTER = (3.0, 8.0)  # seconds between a nearby goblin's noises
CHATTER_DIST = 7.0          # cells: goblins this close may growl or shout


MUSIC_VOLUME = 0.32         # background music, relative to the effects
MUSIC_ON = True             # start with music playing (B toggles)


def _midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def synth_music():
    """A slow, moody dungeon loop in D minor (64 s, loops seamlessly).
    Layers: warm pad chords, a low heartbeat bass, a plucked arpeggio,
    an occasional deep bell and faint wind. Returns stereo float (n, 2)."""
    rng = np.random.default_rng(1985)
    sr = SAMPLE_RATE
    beat = 1.0                                   # 60 BPM
    seg = 8 * beat                               # two bars per chord
    chords = [(50, 53, 57), (46, 50, 53), (43, 46, 50), (45, 49, 52),   # Dm Bb Gm A
              (50, 53, 57), (46, 50, 53), (48, 52, 55), (45, 49, 52)]   # Dm Bb C  A
    total = len(chords) * seg
    n = int(total * sr)
    out = np.zeros((n, 2))

    def add(start, sig, pan=0.0):
        """Mix a mono or stereo signal in at `start` seconds, wrapping
        anything past the end round to the beginning (seamless loop)."""
        i0 = int(start * sr) % n
        if sig.ndim == 1:
            l, r = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
            sig = np.stack([sig * l, sig * r], axis=1) * 1.41
        m = len(sig)
        first = min(m, n - i0)
        out[i0:i0 + first] += sig[:first]
        if m > first:
            out[:m - first] += sig[first:]

    def tone(f, dur, harm=(1, 0.35, 0.12), detune=0.0):
        t = np.arange(int(dur * sr)) / sr
        return sum(a * np.sin(2 * np.pi * f * (k + 1) * (1 + detune) * t)
                   for k, a in enumerate(harm))

    # pad: chord tones, slow swell, overlapping into the next chord;
    # left and right slightly detuned for width
    pad_len = seg + 2.5
    t = np.arange(int(pad_len * sr)) / sr
    env = np.minimum(1, t / 1.8) * np.clip((pad_len - t) / 2.5, 0, 1)
    env *= 1 + 0.08 * np.sin(2 * np.pi * 0.25 * t)            # gentle swell
    pad_tones = {}                               # chords share notes

    def pad_tone(m, dt):
        if (m, dt) not in pad_tones:
            pad_tones[m, dt] = tone(_midi(m), pad_len, detune=dt)
        return pad_tones[m, dt]

    for ci, chord in enumerate(chords):
        voices = [chord[0] - 12] + list(chord)
        L = sum(pad_tone(m, -0.0015) for m in voices)
        R = sum(pad_tone(m, +0.0015) for m in voices)
        add(ci * seg, np.stack([L, R], axis=1) * env[:, None] * 0.05)

    # heartbeat bass on beats 1 and 3: the root two octaves down
    hb = np.arange(int(1.6 * sr)) / sr
    for ci, chord in enumerate(chords):
        f = _midi(chord[0] - 24)
        thump = tone(f, 1.6, harm=(1, 0.25)) * \
            np.minimum(1, hb / 0.01) * np.exp(-hb / 0.45)
        for b in range(0, 8, 2):
            add(ci * seg + b * beat, thump * (0.22 if b % 4 == 0 else 0.14))

    # plucked arpeggio: eighth notes over the chord, two octaves up;
    # some steps rest, which keeps it sparse and uneasy
    pl = np.arange(int(2.4 * sr)) / sr

    plucks = {}                                  # each pitch built once

    def pluck(f):
        if f not in plucks:
            sig = sum((1 / k ** 1.4) * np.sin(2 * np.pi * f * k * pl)
                      * np.exp(-pl * (2.2 + 1.6 * k)) for k in range(1, 6))
            plucks[f] = sig * np.minimum(1, pl / 0.004)
        return plucks[f]

    shape = [0, 1, 2, 3, 4, 3, 2, 1, 0, 2, 1, 3, 2, 4, 3, 1]
    for ci, chord in enumerate(chords):
        tones = [chord[0] + 12, chord[1] + 12, chord[2] + 12,
                 chord[0] + 24, chord[1] + 24]
        for step, idx in enumerate(shape):
            if rng.random() < 0.28:
                continue                          # a rest
            vel = 0.075 * (0.7 + 0.3 * rng.random()) * \
                (1.0 if step % 4 == 0 else 0.8)
            add(ci * seg + step * beat / 2, pluck(_midi(tones[idx])) * vel,
                pan=rng.uniform(-0.6, 0.6))

    # deep bell every 16 s: inharmonic partials, long ring
    bt = np.arange(int(6 * sr)) / sr
    for ci in range(0, len(chords), 2):
        f = _midi(chords[ci][0] - 12)
        bell = sum(a * np.sin(2 * np.pi * f * p * bt) * np.exp(-bt / d)
                   for p, a, d in ((1, 1, 3.5), (2.76, 0.5, 2.0),
                                   (5.40, 0.25, 1.2), (8.93, 0.12, 0.7)))
        add(ci * seg + 0.02, bell * np.minimum(1, bt / 0.005) * 0.09,
            pan=-0.3 if ci % 4 == 0 else 0.3)

    # wind: soft band noise that rises and falls (made to loop)
    tt = np.arange(n) / sr
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * tt / total * 4) * \
        np.sin(2 * np.pi * tt / total * 3 + 1)
    for ch in range(2):
        out[:, ch] += _band_noise(rng, n, 250, 900) * swell * 0.035

    return out / (np.abs(out).max() + 1e-9) * 0.85


class Sounds:
    """Synthesized sound effects and music. Silently does nothing if
    there's no working audio device."""

    def __init__(self):
        self.ok = False
        self.sounds = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(SAMPLE_RATE, -16, 2, 512)
            freq, _, channels = pygame.mixer.get_init()
            pygame.mixer.set_num_channels(16)
            self.channels = channels
            self.ok = True
        except pygame.error:
            return
        self.add("fireball", synth_fireball())
        self.add("victory", synth_victory())
        self.rng = np.random.default_rng()
        for name, (fn, count) in SFX_VARIANTS.items():
            self.variants = getattr(self, "variants", {})
            self.variants[name] = [self._make(fn(i)) for i in range(count)]
            for snd in self.variants[name]:
                snd.set_volume(SOUND_VOLUME)
        # music gets its own reserved channel, looping forever
        pygame.mixer.set_reserved(1)
        self.music_channel = pygame.mixer.Channel(0)
        self.music = self._make(synth_music())
        self.music.set_volume(SOUND_VOLUME * MUSIC_VOLUME)
        self.music_on = False
        if MUSIC_ON:
            self.toggle_music()

    def _make(self, sig):
        """Float signal (mono or stereo) -> pygame Sound."""
        if sig.ndim == 1:
            sig = sig[:, None]
        if sig.shape[1] != self.channels:
            sig = np.repeat(sig.mean(axis=1, keepdims=True), self.channels,
                            axis=1) if self.channels != 2 else \
                np.repeat(sig[:, :1], 2, axis=1)
        return pygame.sndarray.make_sound(
            np.ascontiguousarray((sig * 32767).astype(np.int16)))

    def add(self, name, mono):
        snd = self._make(mono)
        snd.set_volume(SOUND_VOLUME)
        self.sounds[name] = snd

    def toggle_music(self):
        """Start/stop the background music; returns True if now playing."""
        if not self.ok:
            return False
        if self.music_on:
            self.music_channel.pause()
        elif self.music_channel.get_busy():
            self.music_channel.unpause()
        else:
            self.music_channel.play(self.music, loops=-1)
        self.music_on = not self.music_on
        return self.music_on

    def play(self, name):
        if self.ok and name in self.sounds:
            self.sounds[name].play()

    def play_at(self, name, volume, pan):
        """Play a random variant of `name` at a volume (0..1) and stereo
        position (-1 left .. +1 right)."""
        if not self.ok or volume <= 0.01:
            return
        options = self.variants.get(name) if hasattr(self, "variants") else None
        if not options:
            return
        ch = options[int(self.rng.integers(len(options)))].play()
        if ch is not None:
            a = (max(-1.0, min(1.0, pan)) + 1) * math.pi / 4
            ch.set_volume(min(1.0, volume * math.cos(a) * 1.41),
                          min(1.0, volume * math.sin(a) * 1.41))


class _NoKeys:
    """Stand-in for pygame.key.get_pressed() while the player is dead."""

    def __getitem__(self, key):
        return False


_NO_KEYS = _NoKeys()


# ---------------------------------------------------------------- main
def main():
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)   # low-latency audio
    pygame.init()
    # GPU (OpenGL) if we can, else the CPU renderer in a pygame window
    fullscreen = START_FULLSCREEN
    ctx = None
    if USE_GPU and "--cpu" not in sys.argv:
        ctx = open_gl_display(fullscreen)
    gpu = ctx is not None
    if gpu:
        # the HUD is drawn by pygame onto this transparent layer, which the
        # GPU puts over the 3D view (scaled to the window)
        screen = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        shifts = (16, 8, 0)
        view = small = None
    else:
        screen, fullscreen = open_display(fullscreen)
        # surfaces in the display's own pixel format blit much faster
        view = pygame.Surface((SCREEN_W, VIEW_H)).convert()
        if view.get_bitsize() != 32:             # rare: non-32-bit display
            view = pygame.Surface((SCREEN_W, VIEW_H), 0, 32)
        shifts = view.get_shifts()[:3]           # where R, G, B live
    tints = []                                   # this frame's colour washes
    pygame.display.set_caption("Python Raycaster")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 16, bold=True)

    rng = np.random.default_rng()
    renderers = {1: Renderer(1, shifts=shifts)}
    renderers[2] = Renderer(2, share=renderers[1], shifts=shifts)
    gl = None
    if gpu:
        gl = GLRenderer(ctx, renderers[1])
        gl.resize(*pygame.display.get_window_size())
    else:
        small = pygame.Surface((renderers[2].W, renderers[2].H), 0, view)

    def tint_view(color, alpha):
        """Wash the 3D view with a translucent colour."""
        if gpu:
            tints.append((color, alpha))
        else:
            tint.fill(color)
            tint.set_alpha(int(alpha))
            screen.blit(tint, (0, 0))
    detail = 1                  # 1 = full resolution, 2 = half (faster)
    auto_t, auto_frames, auto_done = 0.0, 0, False
    fps_text, fps_t = None, 0.0
    frame_times = deque()       # (timestamp, frame seconds) for FPS stats
    last_pc = perf_counter()

    def new_level():
        while True:                          # split map: doors + windows
            grid, px, py = make_map(rng)
            split = make_divider(grid, rng, px, py)
            if not split:
                continue
            secret = make_secret_room(grid, rng, px, py, split[1])
            if secret:                       # ... and a hidden room
                break
        door_cells, window_cells = split
        thin = np.zeros_like(grid, dtype=np.int8)
        for c in door_cells:
            thin[c] = THIN_DOOR
        for c in window_cells:
            thin[c] = THIN_WINDOW
        # for placing things, windows count as wall (you can't walk through)
        nav = grid.copy()
        for c in window_cells:
            nav[c] = 1
        features = place_features(nav, rng, px, py)
        solid = nav > 0                      # walls, windows, fountains/wells
        for c in door_cells:
            solid[c] = True                  # doors start closed
        for fx, fy, _ in features:
            solid[int(fx), int(fy)] = True
        blocks = make_blocks(grid, rng, px, py, features)
        pits = make_pits(grid, rng, px, py, features, blocks)
        columns = make_columns(nav, rng, px, py, features, blocks, pits)
        sunk = pits > 0
        # goblins can't cross pits; potions don't sit in pits or pillars
        goblins = spawn_goblins(grid, solid, blocks | sunk | columns,
                                rng, px, py)
        potions = place_potions(solid | sunk | columns, blocks, rng, px, py)
        wall_lights = place_wall_lights(
            grid, solid | columns, rng,
            avoid={secret["door"], secret["wall"], secret["back"]})
        # the torch that opens the secret door, and a lantern in the room
        (tsx, tsy), (tlx, tly) = secret["torch"]
        (lsx, lsy), (llx, lly) = secret["lantern"]
        wall_lights += [(tsx, tsy, tlx, tly, "torch"),
                        (lsx, lsy, llx, lly, "lantern")]
        occluders = grid > 0                 # closed doors block light
        for c in door_cells:
            occluders[c] = True
        lighting = Lighting(grid, [(lx, ly, k) for _, _, lx, ly, k
                                   in wall_lights], rng, occluders)
        torches = [(sx, sy, TORCH if k == "torch" else LANTERN,
                    rng.random() * SPRITE_FRAMES)
                   for sx, sy, _, _, k in wall_lights]
        # the secret room's potions: one red and one purple in every cell
        # (they don't come back once drunk)
        ox, oy = secret["out"]
        for i, (cx, cy) in enumerate(secret["room"]):
            for j, kind in enumerate((POTION_HEALTH, POTION_MANA)
                                     if i % 2 else
                                     (POTION_MANA, POTION_HEALTH)):
                if len([q for q in potions if getattr(q, "secret", 0)]) \
                        >= SECRET_POTIONS:
                    break
                pot = Potion(kind, cx, cy, 0.0, rng)
                off = (j - 0.5) * 0.44
                pot.x += -oy * off
                pot.y += ox * off
                pot.secret = True
                potions.append(pot)
        # until it's found, the minimap shows the room as solid wall
        map_grid = grid.copy()
        for c in secret["room"]:
            map_grid[c] = 1
        secret.update(state="closed", t=0.0, dust_t=0.0, grind=False,
                      map_grid=map_grid,
                      map_torches=[t_ for t_ in torches
                                   if (t_[0], t_[1]) != (lsx, lsy)],
                      torch_sprite=(tsx, tsy))
        doors = {c: {"open": 0.0, "target": 0, "stay": 0.0}
                 for c in door_cells}
        door_open = np.zeros(grid.shape, np.float32)
        return (grid, px, py, features, solid, blocks, goblins, potions,
                pits, columns, torches, lighting, thin, doors, door_open,
                secret)

    (grid, px, py, features, solid, blocks, goblins, potions,
     pits, columns, torches, lighting, thin, doors, door_open, secret) = new_level()

    angle = 0.0
    plane_len = math.tan(math.radians(FOV / 2))
    show_map = True

    foot_z = 0.0                # height of the player's feet
    vel_z = 0.0                 # vertical velocity

    fireballs, bursts, arrows = [], [], []
    dusts = []                  # stone dust from the secret door
    shake = 0.0                 # view shake (0..1) while it grinds open
    lever_rect = (None, 1.0)    # where the secret torch was drawn
    fire_cool = 0.0
    score = 0
    minotaur_kills = 0          # slay WIN_MINOTAURS of them to win
    won = False                 # showing the victory screen
    play_again = False          # Enter pressed on the victory screen
    health = 100.0
    mana = 100.0
    invuln = 0.0                # seconds of invulnerability left
    hurt_t = 0.0                # red screen flash
    ouch_t = 0.0                # face winces
    grin_t = 0.0                # face grins after a pickup
    flash_t, flash_col = 0.0, (0, 0, 0)     # pickup / block flash
    dead_t = 0.0                # > 0 while showing the death screen
    in_slime = False            # inside a slime pit cell
    splashed = False            # already took the splash damage
    slime_t = 0.0
    tint = pygame.Surface((SCREEN_W, VIEW_H))
    if not gpu:
        tint = tint.convert()
    band = pygame.Surface((SCREEN_W, VIEW_H), pygame.SRCALPHA)
    bar = StatusBar()
    sounds = Sounds()

    def flash(color, t=0.35):
        nonlocal flash_t, flash_col
        flash_t, flash_col = t, color

    def pickup_potions(dt):
        """Collect potions you walk over; respawn used ones later."""
        nonlocal health, mana, invuln, grin_t, message, message_t
        for p in potions:
            if p.gone > 0:
                p.gone -= dt
                if p.gone <= 0:                       # reappear elsewhere
                    taken = {(int(o.x), int(o.y)) for o in potions if o is not p}
                    cells = potion_cells(solid | (pits > 0) | columns,
                                         blocks, px, py, taken)
                    cx, cy = cells[rng.integers(len(cells))]
                    p.x, p.y = cx + 0.5, cy + 0.5
                    p.z = BLOCK_H if blocks[cx, cy] else 0.0
                    p.gone = 0.0
                continue
            if math.hypot(p.x - px, p.y - py) > PICKUP_R or \
                    abs(foot_z - p.z) > 0.3:
                continue
            if p.kind == POTION_HEALTH:
                if health >= 100:
                    continue                          # leave it for later
                health = min(100.0, health + POTION_AMOUNT)
                message, message_t = f"+{POTION_AMOUNT} HEALTH", 1.0
            elif p.kind == POTION_MANA:
                if mana >= 100:
                    continue
                mana = min(100.0, mana + POTION_AMOUNT)
                message, message_t = f"+{POTION_AMOUNT} MANA", 1.0
            else:
                invuln += INVULN_TIME
                message, message_t = "INVULNERABLE!", 1.5
            flash(POTION_COLORS[p.kind])
            grin_t = 0.8
            p.gone = math.inf if getattr(p, "secret", False) else \
                POTION_RESPAWN[p.kind]

    def line_of_sight(ax, ay, bx, by):
        """True if no wall/fountain/well lies between the two points.
        (Raised blocks are low enough to see and shoot over.)"""
        d = math.hypot(bx - ax, by - ay)
        if d > GOBLIN_SIGHT:
            return False
        n = max(1, int(d / 0.1))
        for i in range(1, n):
            t = i / n
            qx, qy = ax + (bx - ax) * t, ay + (by - ay) * t
            if solid[int(qx), int(qy)] or pillar_at(qx, qy):
                return False
        return True

    def door_ahead():
        """The door cell you're facing within reach, or None."""
        fx, fy = math.cos(angle), math.sin(angle)
        for i in range(3, int(USE_RANGE * 10) + 1):
            d = i / 10
            c = (int(px + fx * d), int(py + fy * d))
            if c in doors:
                return c
            if grid[c] > 0 or (thin[c] == THIN_WINDOW):
                return None
        return None

    def door_clear(c):
        """Nothing standing in the doorway (so it may close)."""
        if (int(px), int(py)) == c:
            return False
        if step_mode and anim is not None and \
                (int(anim[3]), int(anim[4])) == c:
            return False
        return not any(c in g.cells for g in goblins)

    def aiming_at_lever():
        """True if the crosshair is on the secret torch and it's in reach."""
        if secret["state"] != "closed" or dead_t > 0 or won:
            return False
        tx_, ty_ = secret["torch_sprite"]
        if math.hypot(tx_ - px, ty_ - py) > 2.2:
            return False
        rect = lever_rect[0]
        if rect is None:
            return False
        cx_, top, size = (v_ * lever_rect[1] for v_ in rect)
        return (abs(cx_ - SCREEN_W / 2) <= max(size * 0.4, 14)
                and top - 12 <= VIEW_H / 2 <= top + size + 12)

    def pull_lever():
        """Turn the torch: the secret door starts to grind open."""
        nonlocal message, message_t
        secret["state"], secret["t"] = "opening", 0.0
        hear("lever", *secret["torch_sprite"], 1.2)
        message, message_t = "*CLICK*  THE TORCH TURNS...", 1.5

    def update_secret(dt):
        """The secret door: grinding, dust, then the wall is gone."""
        nonlocal message, message_t, shake
        shake = 0.0
        if secret["state"] != "opening":
            return
        secret["t"] += dt
        t_ = secret["t"]
        door = secret["door"]
        ox, oy = secret["out"]
        fx, fy = door[0] + 0.5 + ox * 0.55, door[1] + 0.5 + oy * 0.55
        if t_ >= 0.3 and not secret["grind"]:
            secret["grind"] = True
            hear("grind", door[0] + 0.5, door[1] + 0.5, 1.4)
        if 0.3 <= t_ < 2.3:
            near = max(0.0, 1 - math.hypot(fx - px, fy - py) / 12)
            shake = near * min(1.0, (t_ - 0.3) / 0.3) * \
                min(1.0, (2.3 - t_) / 0.5)
            secret["dust_t"] -= dt
            if secret["dust_t"] <= 0:            # puffs of stone dust
                secret["dust_t"] = 0.07
                side = rng.uniform(-0.45, 0.45)
                dusts.append(Dust(fx - oy * side, fy + ox * side,
                                  rng.uniform(-0.05, 0.6),
                                  ox * 0.35, oy * 0.35,
                                  rng.uniform(0.35, 0.7)))
        if t_ >= SECRET_OPEN_TIME and grid[door] != 0:
            grid[door] = 0                       # the wall gives way
            solid[door] = False
            lighting.open_cell(door)
            secret["map_grid"] = grid
            secret["map_torches"] = torches
            for _ in range(8):                   # a last big billow
                side = rng.uniform(-0.45, 0.45)
                dusts.append(Dust(door[0] + 0.5 - oy * side + ox * 0.2,
                                  door[1] + 0.5 + ox * side + oy * 0.2,
                                  rng.uniform(0.0, 0.6), ox * 0.5, oy * 0.5,
                                  rng.uniform(0.5, 0.9)))
            message, message_t = "A SECRET ROOM!", 2.5
        if t_ >= 2.6:
            secret["state"] = "open"

    def update_dust(dt):
        for d_ in dusts[:]:
            d_.age += dt
            d_.x += d_.vx * dt
            d_.y += d_.vy * dt
            d_.z += 0.08 * dt
            if d_.age >= d_.life:
                dusts.remove(d_)

    def use_door():
        nonlocal message, message_t
        c = door_ahead()
        if c is None:
            return
        st = doors[c]
        if st["target"] == 0:
            st["target"], st["stay"] = 1, 0.0
        elif door_clear(c):
            st["target"] = 0

    def update_doors(dt):
        """Slide doors; open ones close by themselves after a while."""
        for c, st in doors.items():
            if st["target"] == 1:
                st["open"] = min(1.0, st["open"] + dt / DOOR_TIME)
                if st["open"] >= 1.0:
                    st["stay"] += dt
                    if st["stay"] >= DOOR_STAY and door_clear(c):
                        st["target"] = 0
            else:
                if not door_clear(c):        # someone stepped in: reopen
                    st["target"], st["stay"] = 1, 0.0
                else:
                    st["open"] = max(0.0, st["open"] - dt / DOOR_TIME)
            door_open[c] = st["open"]
            solid[c] = st["open"] < 0.95     # walk through when (nearly) open

    def take_damage(amount, color=None):
        """Lose health (unless invulnerable); handles the face and death."""
        nonlocal health, hurt_t, ouch_t, dead_t, message, message_t
        if dead_t > 0 or won:
            return
        if invuln > 0:                                  # shrugged off
            flash((255, 220, 60), 0.2)
            return
        health -= amount
        hurt_t = HIT_FLASH
        ouch_t = 0.5
        if color:
            flash(color, 0.35)
        if health <= 0:
            health = 0.0
            dead_t = DEATH_TIME
            message, message_t = "YOU DIED", DEATH_TIME

    def update_arrows(dt):
        for a in arrows[:]:
            a.age += dt
            travel = a.speed * dt
            n = max(1, int(math.ceil(travel / 0.08)))
            gone = a.age > ARROW_LIFE
            for _ in range(n):
                if gone:
                    break
                a.x += a.dx * travel / n
                a.y += a.dy * travel / n
                a.z += a.vz * dt / n
                cx, cy = int(a.x), int(a.y)
                if solid[cx, cy] or a.z <= cell_height(cx, cy) + 0.02 \
                        or pillar_at(a.x, a.y):
                    gone = True             # thunk into wall/floor/block
                elif (dead_t <= 0
                      and math.hypot(a.x - px, a.y - py) < ARROW_HIT_R
                      and foot_z - 0.05 <= a.z <= foot_z + PLAYER_BODY):
                    gone = True
                    take_damage(int(rng.integers(a.dmg[0], a.dmg[1] + 1)))
            if gone:
                arrows.remove(a)
    message, message_t = "", 0.0
    font_big = pygame.font.SysFont("monospace", 26, bold=True)
    font_huge = pygame.font.SysFont("monospace", 64, bold=True)

    def hear(name, x, y, loud=1.0):
        """Play a sound from a place in the world: quieter with distance,
        panned left/right by direction, muffled when walls are between."""
        d = math.hypot(x - px, y - py)
        if d >= HEAR_DIST:
            return
        vol = loud * min(1.0, 2.5 / (d + 0.5)) * (1 - d / HEAR_DIST) ** 0.7
        if d > 0.8 and not line_of_sight(px, py, x, y):
            vol *= 0.45                               # around a corner
        rel = math.atan2(y - py, x - px) - angle
        sounds.play_at(name, vol, math.sin(rel))

    def boom(x, y, z):
        """A fireball burst: the flash, plus the explosion sound."""
        bursts.append(Burst(x, y, z))
        hear("explode", x, y)

    def shoot():
        """Launch a fireball from just below eye level, straight ahead."""
        nonlocal fire_cool, mana, message, message_t
        if fire_cool > 0:
            return
        if mana < FIREBALL_MANA:
            message, message_t = "NOT ENOUGH MANA", 1.0
            return
        mana -= FIREBALL_MANA
        fire_cool = FIRE_COOLDOWN
        sounds.play("fireball")
        dx, dy = math.cos(angle), math.sin(angle)
        # aim where the crosshair points: looking up/down tilts the shot
        slope = look * VIEW_H / PROJ
        z = foot_z + EYE_HEIGHT - 0.12 + slope * 0.3
        sx, sy = px + dx * 0.3, py + dy * 0.3
        if solid[int(sx), int(sy)]:                 # point blank at a wall
            boom(px + dx * 0.2, py + dy * 0.2, z)
        else:
            fireballs.append(Fireball(sx, sy, dx, dy, z, slope))

    def kill_goblin(g):
        """A monster dies; it comes back elsewhere, perhaps promoted:
        goblin -> orc -> minotaur (60% chance each), minotaur -> goblin."""
        nonlocal score, message, message_t, minotaur_kills, won
        score += g.stats["score"]
        if g.kind == "minotaur":
            minotaur_kills += 1
        bursts.append(Burst(g.x, g.y, 0.35 if g.kind == "goblin" else 0.5))
        hear(DEATH_SOUND[g.kind], g.x, g.y, 1.3)
        up = PROMOTE[g.kind]
        if up is None:
            new = "goblin"
        elif rng.random() < PROMOTE_CHANCE:
            new = up
        else:
            new = g.kind
        msg = f"{g.kind.upper()} SLAIN!"
        if new != g.kind and up is not None:
            msg += "  AN ORC APPEARS..." if new == "orc" else \
                "  A MINOTAUR HUNTS YOU!"
        if g.kind == "minotaur":
            msg += f"  ({minotaur_kills}/{WIN_MINOTAURS})"
        message, message_t = msg, 2.0
        if minotaur_kills >= WIN_MINOTAURS and not won:
            won = True
            message_t = 0.0
            sounds.play("victory")
        taken = {(int(px), int(py))}
        for o in goblins:
            if o is not g:
                taken |= o.cells
        cells = free_goblin_cells(solid, blocks | (pits > 0) | columns,
                                  px, py, taken)
        g.respawn(*cells[rng.integers(len(cells))], new)

    def update_fireballs(dt):
        for fb in fireballs[:]:
            fb.age += dt
            if fb.age > FIREBALL_RANGE:
                fireballs.remove(fb)
                continue
            travel = FIREBALL_SPEED * dt
            n = max(1, int(math.ceil(travel / 0.08)))   # no tunnelling
            for _ in range(n):
                fb.x += fb.dx * travel / n
                fb.y += fb.dy * travel / n
                fb.z += fb.slope * travel / n
                cx, cy = int(fb.x), int(fb.y)
                hit = solid[cx, cy] or pillar_at(fb.x, fb.y) or \
                    fb.z - FIREBALL_SIZE * 0.3 < cell_height(cx, cy) or \
                    fb.z > 0.97                        # floor / ceiling
                if not hit:
                    for g in goblins:
                        if (math.hypot(fb.x - g.x, fb.y - g.y)
                                < g.stats["hit_r"]
                                and g.z - 0.1 < fb.z
                                < g.z + g.stats["height"]):
                            g.hp -= 1
                            g.hurt = HURT_FLASH
                            if g.hp <= 0:
                                kill_goblin(g)
                            hit = True
                            break
                if hit:
                    boom(fb.x - fb.dx * 0.12, fb.y - fb.dy * 0.12, fb.z)
                    fireballs.remove(fb)
                    break
        for b in bursts[:]:
            b.age += dt
            if b.age >= BURST_TIME:
                bursts.remove(b)

    def cell_height(cx, cy):
        if blocks[cx, cy]:
            return BLOCK_H
        if pits[cx, cy]:
            return -PIT_DEPTH
        return 0.0

    def ground_at(x, y):
        return cell_height(int(x), int(y))

    def enterable(cx, cy):
        """Walls/fountains block. You can always step down; stepping up
        (onto a block, or out of a pit) needs your feet near the top."""
        if solid[cx, cy]:
            return False
        return foot_z >= cell_height(cx, cy) - STEP_TOL

    def free(x, y):
        return enterable(int(x), int(y))

    def pillar_at(x, y, pad=0.0):
        """True if (x, y) is inside a pillar (grown by `pad`)."""
        cx, cy = int(x), int(y)
        for nx in (cx - 1, cx, cx + 1):
            for ny in (cy - 1, cy, cy + 1):
                if columns[nx, ny] and math.hypot(
                        x - nx - 0.5, y - ny - 0.5) < COLUMN_R + pad:
                    return True
        return False

    def goblin_blocks(ox, oy, nx, ny):
        """True if moving (ox,oy)->(nx,ny) pushes into a goblin."""
        for g in goblins:
            dn = math.hypot(nx - g.x, ny - g.y)
            if dn < g.stats["radius"] and \
                    dn < math.hypot(ox - g.x, oy - g.y):
                return True
        return False

    def try_move(px, py, mx, my):
        # slide along walls: test each axis separately with a margin
        nx = px + mx
        if free(nx + math.copysign(WALL_MARGIN, mx), py) and \
                not goblin_blocks(px, py, nx, py) and \
                not pillar_at(nx, py, PLAYER_R):
            px = nx
        ny = py + my
        if free(px, ny + math.copysign(WALL_MARGIN, my)) and \
                not goblin_blocks(px, py, px, ny) and \
                not pillar_at(px, ny, PLAYER_R):
            py = ny
        return px, py

    # ---- step mode state
    step_mode = False
    facing = 0                  # 0=east 1=south 2=west 3=north
    anim = None                 # (from_x, from_y, from_angle, to_x, to_y, to_angle, t)
    queued = None               # one buffered action pressed mid-animation

    def snap_to_grid():
        nonlocal px, py, angle, facing, anim, queued
        px, py = int(px) + 0.5, int(py) + 0.5
        facing = round(angle / (math.pi / 2)) % 4
        angle = facing * math.pi / 2
        anim = queued = None

    def start_step(action):
        """Begin a one-cell move or a 90-degree turn."""
        nonlocal facing, anim
        fwd, strafe, turn = action
        cx, cy = int(px), int(py)
        to_angle = angle
        tx, ty = cx, cy
        if turn:
            facing = (facing + turn) % 4
            to_angle = angle + turn * math.pi / 2
        else:
            fdx, fdy = ((1, 0), (0, 1), (-1, 0), (0, -1))[facing]
            tx = cx + fwd * fdx - strafe * fdy
            ty = cy + fwd * fdy + strafe * fdx
            if not enterable(tx, ty) or columns[tx, ty]:
                return          # wall, fountain, pillar or too high: no move
            for g in goblins:
                if (tx, ty) in g.cells:
                    if invuln > 0 and g.kind != "minotaur":
                        kill_goblin(g)   # invulnerable: trample it
                    else:
                        return           # a monster is in the way
        anim = (px, py, angle, tx + 0.5, ty + 0.5, to_angle, 0.0)

    difficulty = START_DIFFICULTY
    torch_level = PLAYER_TORCH_START
    pvx = pvy = 0.0             # player velocity (goblins lead on Impossible)
    last_px, last_py = px, py

    # ---- mouse look
    grabbed = False
    look = 0.0                  # vertical look (fraction of view height)
    mouse_dx = mouse_dy = 0

    def grab_mouse(on):
        """Capture the mouse for mouse-look (hidden, relative motion)."""
        nonlocal grabbed
        grabbed = on
        pygame.event.set_grab(on)
        pygame.mouse.set_visible(not on)
        pygame.mouse.get_rel()                   # discard the jump

    grab_mouse(True)
    switch_t, regrab = 0.0, False   # fullscreen switch in progress

    # compile the Numba renderer now (cached on disk after the first run),
    # rather than freezing on the first frame of play
    if renderers[1].use_numba or gpu:
        screen.fill((0, 0, 0, 255))
        msg = font.render("Preparing the compiled renderer... "
                          "(the first run takes a little while)",
                          True, (255, 220, 120))
        screen.blit(msg, ((SCREEN_W - msg.get_width()) // 2, SCREEN_H // 2))
        warm = dict(blocks=blocks, pits=pits, columns=columns, thin=thin,
                    door_open=door_open, sprites=[(px + 2, py, GOBLIN, 0)],
                    light=lighting.update(0.0, (), (px, py, torch_level)))
        if gpu:
            gl.render(grid, px, py, 1.0, 0.0, 0.0, 0.66, **warm)
            gl.present(screen)
        pygame.display.flip()
        pygame.event.pump()
        for rd in ([gl] if gpu else list(renderers.values())):
            rd.render(grid, px, py, 1.0, 0.0, 0.0, 0.66, **warm)

    running = True
    last_pc = None                               # don't count startup time
    while running:
        dt = min(clock.tick(FPS_CAP) / 1000.0, 0.05)
        mouse_dx = mouse_dy = 0
        pc = perf_counter()                      # precise frame time
        if last_pc is not None:
            frame_times.append((pc, pc - last_pc))
        last_pc = pc
        while frame_times and frame_times[0][0] < pc - FPS_WINDOW:
            frame_times.popleft()
        if gpu:
            screen.fill((0, 0, 0, 0))            # fresh transparent HUD layer
            tints.clear()
            win = pygame.display.get_window_size()
            if win != gl.win:                    # resized / fullscreen
                gl.resize(*win)
        if switch_t > 0:                          # finishing a display switch
            switch_t -= dt
            if switch_t <= 0 and regrab:
                grab_mouse(True)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEMOTION:
                if grabbed:
                    mouse_dx += event.rel[0]
                    mouse_dy += event.rel[1]
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if not grabbed:                  # click to capture the mouse
                    grab_mouse(True)
                elif dead_t > 0 or won:
                    pass
                elif event.button == 1:          # left click: fire (or pull
                    if aiming_at_lever():        # the secret torch)
                        pull_lever()
                    else:
                        shoot()
                elif event.button == 3:          # right click: jump
                    if foot_z == ground_at(px, py) and vel_z == 0.0:
                        vel_z = JUMP_VELOCITY
            elif event.type == pygame.WINDOWFOCUSLOST:
                if switch_t <= 0:                # not just a display switch
                    grab_mouse(False)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if grabbed:                  # first Esc frees the mouse
                        grab_mouse(False)
                    else:
                        running = False
                elif event.key == pygame.K_m:
                    show_map = not show_map
                elif event.key == pygame.K_F11 or (
                        event.key == pygame.K_RETURN
                        and event.mod & pygame.KMOD_ALT):  # fullscreen
                    regrab = grabbed                       # keep mouse-look
                    if gpu:
                        fullscreen = not fullscreen
                        set_gl_mode(fullscreen)
                        try:                     # same context? (normally)
                            gl.ctx.finish()
                        except Exception:        # rebuild on a fresh one
                            ctx = moderngl.create_context(require=330)
                            gl = GLRenderer(ctx, renderers[1])
                        gl.resize(*pygame.display.get_window_size())
                    else:
                        screen, fullscreen = toggle_fullscreen(screen,
                                                               fullscreen)
                    switch_t = 0.6       # ignore focus blips while switching
                    message, message_t = ("FULLSCREEN (F11)" if fullscreen
                                          else "WINDOWED (F11)"), 1.5
                elif event.key == pygame.K_b:          # background music
                    on = sounds.toggle_music()
                    message, message_t = ("MUSIC ON (B)" if on
                                          else "MUSIC OFF (B)"), 1.2
                elif event.key == pygame.K_n:          # numba / numpy
                    if HAVE_NUMBA:
                        for rd in renderers.values():
                            rd.use_numba = not rd.use_numba
                        if gpu:
                            gl.use_numba = renderers[1].use_numba
                        message, message_t = (
                            "RENDERER: NUMBA (COMPILED)"
                            if renderers[1].use_numba
                            else "RENDERER: NUMPY"), 1.5
                    else:
                        message, message_t = ("NUMBA NOT INSTALLED "
                                              "(pip install numba)"), 2.0
                elif event.key == pygame.K_c:          # ceiling texture
                    for rd in renderers.values():
                        rd.textured_ceiling = not rd.textured_ceiling
                    if gpu:
                        gl.textured_ceiling = renderers[1].textured_ceiling
                    message, message_t = (
                        "CEILING: TEXTURED (C)" if renderers[1].textured_ceiling
                        else "CEILING: PLAIN, FASTER (C)"), 1.5
                elif event.key == pygame.K_e:          # open / close a door
                    if aiming_at_lever():
                        pull_lever()
                    else:
                        use_door()
                elif event.key in (pygame.K_y, pygame.K_u):   # carried torch
                    step = 1 if event.key == pygame.K_u else -1
                    torch_level = min(max(torch_level + step, 0),
                                      PLAYER_TORCH_LEVELS)
                elif event.key == pygame.K_l:          # difficulty level
                    difficulty = (difficulty + 1) % len(DIFFICULTIES)
                    message, message_t = (
                        "DIFFICULTY: " + DIFFICULTIES[difficulty][0], 1.5)
                elif event.key == pygame.K_q:          # detail: full / half
                    detail = 3 - detail
                    auto_done = True
                    message, message_t = ("FULL RESOLUTION" if detail == 1
                                          else "HALF RESOLUTION (FASTER)"), 1.5
                elif won:                        # victory screen
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER,
                                     pygame.K_r):
                        play_again = True
                elif dead_t > 0:
                    pass                         # no controls while dead
                elif event.key == pygame.K_r:
                    (grid, px, py, features, solid, blocks, goblins,
                     potions, pits, columns, torches, lighting, thin, doors,
                     door_open, secret) = new_level()
                    foot_z = vel_z = 0.0
                    fireballs.clear()
                    bursts.clear()
                    dusts.clear()
                    arrows.clear()
                    if step_mode:
                        snap_to_grid()
                elif event.key == pygame.K_j:
                    if foot_z == ground_at(px, py) and vel_z == 0.0:
                        vel_z = JUMP_VELOCITY    # only when standing
                elif event.key == pygame.K_SPACE:
                    shoot()
                elif event.key == pygame.K_t:
                    step_mode = not step_mode
                    if step_mode:
                        snap_to_grid()
                elif step_mode and event.key in STEP_KEYS:
                    if anim is None:
                        start_step(STEP_KEYS[event.key])
                    else:
                        queued = STEP_KEYS[event.key]

        keys = pygame.key.get_pressed()
        if won:                                  # frozen on the victory
            keys = _NO_KEYS                      # screen until Enter
        if dead_t > 0 or play_again:
            keys = _NO_KEYS
            dead_t -= dt
            if dead_t <= 0:                      # start over
                dead_t = 0.0
                won = play_again = False
                minotaur_kills = 0
                (grid, px, py, features, solid, blocks, goblins,
                 potions, pits, columns, torches, lighting, thin, doors,
                     door_open, secret) = new_level()
                foot_z = vel_z = 0.0
                health, mana, invuln = 100.0, 100.0, 0.0
                score, hurt_t, ouch_t, grin_t = 0, 0.0, 0.0, 0.0
                fireballs.clear()
                bursts.clear()
                dusts.clear()
                arrows.clear()
                message_t = 0.0
                if step_mode:
                    snap_to_grid()
        hurt_t = max(0.0, hurt_t - dt)
        ouch_t = max(0.0, ouch_t - dt)
        grin_t = max(0.0, grin_t - dt)
        flash_t = max(0.0, flash_t - dt)
        invuln = max(0.0, invuln - dt)

        # vertical physics (both modes): jumping, landing on blocks,
        # falling off their edges, bumping the ceiling
        ground = ground_at(px, py)
        if foot_z > ground or vel_z > 0.0:
            vel_z -= GRAVITY * dt
            foot_z += vel_z * dt
            if foot_z + EYE_HEIGHT > MAX_EYE:            # head hits ceiling
                foot_z = MAX_EYE - EYE_HEIGHT
                vel_z = min(vel_z, 0.0)
        if foot_z <= ground:                            # landed / step-up
            foot_z, vel_z = ground, 0.0

        # liquids: wading slows you; slime burns on contact and keeps burning
        here = pits[int(px), int(py)]
        in_liquid = here in (PIT_WATER, PIT_SLIME) and foot_z < LIQUID_Z
        wade = WADE_SPEED if in_liquid else 1.0
        if here == PIT_SLIME and dead_t <= 0:
            if not in_slime:                 # just came into a slime pit
                in_slime, splashed = True, False
            if in_liquid:
                if not splashed:             # first contact: splash damage
                    take_damage(SLIME_SPLASH, (60, 230, 40))
                    message, message_t = "THE SLIME BURNS!", 1.2
                    splashed, slime_t = True, SLIME_TICK[1]
                else:                        # then it keeps burning
                    slime_t -= dt
                    if slime_t <= 0:
                        take_damage(SLIME_TICK[0], (60, 230, 40))
                        slime_t += SLIME_TICK[1]
        else:
            in_slime = False

        if step_mode:
            # advance the current step animation
            if anim is not None:
                fx, fy, fa, tx, ty, ta, t = anim
                t = 1.0 if STEP_TIME <= 0 else t + dt * wade / STEP_TIME
                if t >= 1.0:
                    px, py, angle = tx, ty, ta % (2 * math.pi)
                    anim = None
                else:
                    s = t * t * (3 - 2 * t)          # smoothstep easing
                    px = fx + (tx - fx) * s
                    py = fy + (ty - fy) * s
                    angle = fa + (ta - fa) * s
                    anim = (fx, fy, fa, tx, ty, ta, t)
            # when idle: run a tap buffered during the last step
            # (one key press = one action; holding a key does not repeat)
            if anim is None and queued is not None:
                start_step(queued)
                queued = None
        else:
            if keys[pygame.K_LEFT]:
                angle -= ROT_SPEED * dt
            if keys[pygame.K_RIGHT]:
                angle += ROT_SPEED * dt
            angle += mouse_dx * MOUSE_SENS           # mouse look: turn

            dx, dy = math.cos(angle), math.sin(angle)
            step = MOVE_SPEED * dt * wade
            mvx = mvy = 0.0
            if keys[pygame.K_UP] or keys[pygame.K_w]:
                mvx += dx; mvy += dy
            if keys[pygame.K_DOWN] or keys[pygame.K_s]:
                mvx -= dx; mvy -= dy
            if keys[pygame.K_a]:                 # strafe left
                mvx += dy; mvy -= dx
            if keys[pygame.K_d]:                 # strafe right
                mvx -= dy; mvy += dx
            length = math.hypot(mvx, mvy)
            if length:
                px, py = try_move(px, py,
                                  mvx / length * step, mvy / length * step)

        # mouse look: up/down (both modes)
        if dead_t <= 0:
            look += mouse_dy * MOUSE_PITCH_SENS * (1 if INVERT_MOUSE_Y else -1)
            look = max(-PITCH_MAX, min(PITCH_MAX, look))

        # player velocity, for goblins that lead their shots
        if dt > 0:
            vx = max(-6.0, min(6.0, (px - last_px) / dt))   # ignore teleports
            vy = max(-6.0, min(6.0, (py - last_py) / dt))
            pvx = 0.8 * pvx + 0.2 * vx
            pvy = 0.8 * pvy + 0.2 * vy
        last_px, last_py = px, py

        # monsters
        player_cells = {(int(px), int(py))}
        if step_mode and anim is not None:
            player_cells.add((int(anim[3]), int(anim[4])))

        def goblin_walkable(cx, cy):
            return (not solid[cx, cy] and not blocks[cx, cy]
                    and not pits[cx, cy] and not columns[cx, cy]
                    and not any((cx, cy) in o.cells for o in goblins))

        def chase(start):
            """Minotaur pathfinding: the first step of the shortest route
            to the player (breadth-first; doors count as passable, and
            one that's shut gets shoved open). None if there's no way."""
            if dead_t > 0:
                return None
            goal = (int(px), int(py))
            prev = {start: None}
            queue = deque([start])
            while queue:
                c = queue.popleft()
                if c == goal:
                    while prev[c] != start and prev[c] is not None:
                        c = prev[c]
                    if c in doors and doors[c]["open"] < 0.95:
                        doors[c]["target"], doors[c]["stay"] = 1, 0.0
                        return start                 # wait for it to open
                    return c
                for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    n = (c[0] + ddx, c[1] + ddy)
                    if n in prev:
                        continue
                    if n == goal or (not columns[n] and (
                            not solid[n] or n in doors)):
                        prev[n] = c
                        queue.append(n)
            return None

        def minotaur_walkable(cx, cy):
            """A minotaur strides through pits and over raised blocks."""
            return (not solid[cx, cy] and not columns[cx, cy]
                    and not any((cx, cy) in o.cells for o in goblins))

        for g in (() if won else goblins):
            # invulnerable: running into a goblin or orc kills it outright
            if (invuln > 0 and dead_t <= 0 and g.kind != "minotaur"
                    and math.hypot(g.x - px, g.y - py)
                    < g.stats["radius"] + TOUCH_KILL_R):
                flash((255, 220, 60), 0.25)
                kill_goblin(g)
                continue
            sees = dead_t <= 0 and line_of_sight(g.x, g.y, px, py)
            hunting = g.kind == "minotaur"
            g.update(dt, minotaur_walkable if hunting else goblin_walkable,
                     player_cells, sees, chase if hunting else None,
                     (px, py))
            if hunting:                          # follow the ground's height
                h0 = cell_height(*g.cell)
                if g.target is not None:
                    left = math.hypot(g.target[0] + 0.5 - g.x,
                                      g.target[1] + 0.5 - g.y)
                    k = max(0.0, min(1.0, 1 - left))
                    h0 += (cell_height(*g.target) - h0) * k
                g.z += (h0 - g.z) * min(1.0, dt * 12)
            # a nearby monster growls, roars or snorts now and then
            if dead_t <= 0 and math.hypot(g.x - px, g.y - py) < (
                    CHATTER_DIST * (1.6 if hunting else 1)):
                g.chatter -= dt
                if g.chatter <= 0:
                    names = CHATTER[g.kind]
                    hear(names[int(rng.integers(len(names)))], g.x, g.y,
                         1.2 if hunting else 0.9)
                    g.chatter = GOBLIN_CHATTER[0] + rng.random() * \
                        (GOBLIN_CHATTER[1] - GOBLIN_CHATTER[0])
            if g.swing == 0.0:                   # starts raising the axe
                hear("mino_snort", g.x, g.y, 0.8)
            if g.want_strike:                    # the axe comes down
                g.want_strike = False
                hear("axe_swing", g.x, g.y, 1.1)
                accuracy = DIFFICULTIES[difficulty][1]
                if (dead_t <= 0 and foot_z < 0.9 and line_of_sight(
                        g.x, g.y, px, py)
                        and math.hypot(g.x - px, g.y - py) < MINO_REACH + 0.25
                        and rng.random() < 0.35 + 0.65 * accuracy):
                    hear("axe_hit", px, py, 1.0)
                    lo, hi = g.stats["dmg"]
                    take_damage(int(rng.integers(lo, hi + 1)))
            if g.want_shot:                      # loose an arrow at the player
                bolt = g.stats["shot"] == "bolt"
                hear("crossbow" if bolt else "arrow", g.x, g.y)
                g.want_shot = False
                name, accuracy = DIFFICULTIES[difficulty]
                tx, ty, tz = px, py, foot_z + 0.38
                speed = BOLT_SPEED if bolt else ARROW_SPEED
                if name == "IMPOSSIBLE":         # lead the target: aim where
                    for _ in range(4):           # you'll be when it arrives
                        flight = (math.hypot(tx - g.x, ty - g.y) - 0.3) \
                            / speed
                        tx, ty = px + pvx * flight, py + pvy * flight
                if rng.random() >= accuracy:     # a miss: aim beside you
                    d = math.hypot(tx - g.x, ty - g.y) or 1e-6
                    ux, uy = (tx - g.x) / d, (ty - g.y) / d
                    side = rng.choice([-1, 1]) * (0.55 + rng.random() * 0.4)
                    tx, ty = tx - uy * side, ty + ux * side   # sideways
                    tz += rng.uniform(-0.1, 0.25)
                d = math.hypot(tx - g.x, ty - g.y) or 1e-6
                arrows.append(Arrow(g.x + (tx - g.x) / d * 0.3,
                                    g.y + (ty - g.y) / d * 0.3,
                                    g.stats["shot_z"], tx, ty, tz,
                                    bolt, g.stats["dmg"]))

        update_doors(dt)
        fire_cool = max(0.0, fire_cool - dt)
        message_t = max(0.0, message_t - dt)
        update_fireballs(dt)
        update_arrows(dt)
        update_secret(dt)
        update_dust(dt)
        if dead_t <= 0:
            pickup_potions(dt)

        dx, dy = math.cos(angle), math.sin(angle)
        now = pygame.time.get_ticks() / 1000.0

        # camera plane is perpendicular to the direction vector
        plx, ply = -dy * plane_len, dx * plane_len

        # this frame's lighting: flickering wall lights + glowing fireballs
        # and explosions (which fade as they burn out)
        dyn = [(f.x, f.y) + FIREBALL_LIGHT for f in fireballs]
        dyn += [(b.x, b.y, BURST_LIGHT[0] * (1 - b.age / BURST_TIME),
                 BURST_LIGHT[1]) for b in bursts]
        light_map = lighting.update(now, dyn, (px, py, torch_level))
        wall_sprites = [(sx, sy, k, int(now * 12 + ph) % SPRITE_FRAMES,
                         WALL_LIGHT_Z[k], WALL_LIGHT_SIZE)
                         + (("lever",) if (sx, sy) == secret["torch_sprite"]
                            else ())
                        for sx, sy, k, ph in torches]
        # the view shakes while the secret wall grinds open
        if shake > 0:
            jx = (rng.random() - 0.5) * 0.04 * shake
            jy = (rng.random() - 0.5) * 0.04 * shake
            look_s = look + (rng.random() - 0.5) * 0.02 * shake
        else:
            jx = jy = 0.0
            look_s = look

        renderer = gl if gpu else renderers[detail]
        if gpu:                                  # Q: full or half 3D detail
            want = 1.0 if detail == 1 else 0.5
            if want != gl.render_scale:
                gl.render_scale = want
                gl.resize(*gl.win, force=True)
        frame = renderer.render(grid, px + jx, py + jy, dx, dy, plx, ply,
                                cam_z=EYE_HEIGHT + foot_z, look=look_s,
                                sprites=features
                                + [g.sprite() for g in goblins]
                                + [f.sprite() for f in fireballs]
                                + [b.sprite() for b in bursts]
                                + [d_.sprite() for d_ in dusts]
                                + [a.sprite(dx, dy) for a in arrows]
                                + [p.sprite(now) for p in potions
                                   if p.gone <= 0]
                                + wall_sprites,
                                t=now, light=light_map,
                                blocks=blocks, pits=pits, columns=columns,
                                thin=thin, door_open=door_open)
        lever_rect = (renderer.sprite_rects.get("lever"), renderer.scale)
        if gpu:
            pass                                 # drawn on the GPU already
        elif detail == 1:
            pygame.surfarray.blit_array(view, frame)
            screen.blit(view, (0, 0))
        else:                                   # chunky pixels, scaled up
            pygame.surfarray.blit_array(small, frame)
            pygame.transform.scale(small, (SCREEN_W, VIEW_H), view)
            screen.blit(view, (0, 0))

        # if the first few seconds run slowly, drop to half resolution
        if not auto_done:
            auto_t += dt
            auto_frames += 1
            if auto_t > 3.0:
                auto_done = True
                if detail == 1 and auto_frames / auto_t < 30:
                    detail = 2
                    message, message_t = "HALF RESOLUTION FOR SPEED (Q)", 2.5
        if invuln > 0:                           # golden shimmer
            pulse = 0.5 + 0.5 * math.sin(now * 6)
            tint_view((255, 200, 40), int(22 + 22 * pulse) if invuln > 3
                      else int(40 * (int(now * 6) % 2)))      # blink: ending
        if in_liquid:                            # wading: liquid around you
            col = (40, 110, 230) if here == PIT_WATER else (70, 220, 40)
            tint_view(col, 30)
            band.fill((0, 0, 0, 0))
            pts = [(x, int(VIEW_H * 0.78 + 6 * math.sin(x / 45 + now * 3)
                          + 3 * math.sin(x / 17 - now * 5)))
                   for x in range(0, SCREEN_W + 20, 20)]
            pygame.draw.polygon(band, col + (95,),
                                pts + [(SCREEN_W, VIEW_H), (0, VIEW_H)])
            pygame.draw.lines(band, tuple(min(255, c + 90) for c in col)
                              + (170,), False, pts, 3)
            screen.blit(band, (0, 0))
        if flash_t > 0:                          # pickup flash
            tint_view(flash_col, int(90 * flash_t / 0.35))

        # goblin health bars, floating above their heads
        for g in goblins:
            rect = renderer.sprite_rects.get(id(g))
            if rect:
                cx, top, size = (v * renderer.scale for v in rect)
                w = int(min(140, max(24, size * 0.45)))
                h = 5 if size < 200 else 8
                bx = int(cx - w / 2)
                by = int(top + size * g.stats["head"]) - h - 6
                pygame.draw.rect(screen, (0, 0, 0), (bx - 1, by - 1, w + 2, h + 2))
                pygame.draw.rect(screen, (140, 0, 0), (bx, by, w, h))
                pygame.draw.rect(screen, (40, 220, 40),
                                 (bx, by, int(w * g.hp / g.stats["hp"]), h))

        if show_map:
            draw_minimap(screen, secret["map_grid"], px, py, dx, dy, features,
                         blocks, pits, columns, secret["map_torches"], thin)
            if SECRET_MARK and secret["state"] == "closed":
                sdx, sdy = secret["door"]          # testing: show the
                pygame.draw.rect(screen, (255, 40, 230),   # secret door
                                 (10 + sdx * 6, 10 + sdy * 6, 6, 6))
                tsx_, tsy_ = secret["torch_sprite"]  # ... and its torch
                pygame.draw.circle(screen, (255, 40, 230),
                                   (int(10 + tsx_ * 6), int(10 + tsy_ * 6)), 2)
            for (cx_, cy_), st in doors.items():   # doors: brown when shut
                col = (150, 95, 45) if st["open"] < 0.95 else (70, 60, 50)
                pygame.draw.rect(screen, col, (10 + cx_ * 6 + 2, 10 + cy_ * 6,
                                               2, 6))
            for p in potions:
                if p.gone <= 0 and not (getattr(p, "secret", False)
                                        and secret["state"] == "closed"):
                    pygame.draw.rect(screen, POTION_COLORS[p.kind],
                                     (int(8 + p.x * 6), int(8 + p.y * 6), 4, 4))
            for g in goblins:
                pygame.draw.circle(screen, g.stats["map"],
                                   (int(10 + g.x * 6), int(10 + g.y * 6)),
                                   4 if g.kind == "minotaur" else 3)
        fps_t -= dt
        if fps_t <= 0 or fps_text is None:        # refresh 4 times a second
            fps_t = 0.25
            fts = [f for _, f in frame_times if f > 0]
            span = frame_times[-1][0] - frame_times[0][0] if fts else 0
            if fts:
                avg = len(fts) / sum(fts)
                low, high = 1 / max(fts), 1 / min(fts)
                cur = 1 / (sum(fts[-10:]) / len(fts[-10:]))
                stats = (f"{cur:.0f} FPS  avg {avg:.0f} low {low:.0f} "
                         f"high {high:.0f} ({min(span, FPS_WINDOW):.0f}s)")
            else:
                stats = "--- FPS"
            fps_text = (font.render(stats, True, (255, 255, 0)),
                        font.render(
                            f"{'FULL' if detail == 1 else 'HALF'} (Q)  "
                            f"{'GPU' if gpu else 'CPU'}  "
                            f"{'NUMBA' if renderers[1].use_numba else 'NUMPY'}"
                            " (N)", True, (255, 255, 0)))
        for i, line in enumerate(fps_text):
            screen.blit(line, (SCREEN_W - line.get_width() - 10, 10 + 20 * i))
        if step_mode:
            label = f"STEP MODE  facing {'ESWN'[facing]}"
        else:
            label = "FREE MODE"
        mode = text(font, label + "  (T to toggle)", (255, 255, 0))
        screen.blit(mode, (SCREEN_W - mode.get_width() - 10, 50))
        diff = text(font, f"DIFFICULTY: {DIFFICULTIES[difficulty][0]}  (L)",
                    (255, 255, 0))
        screen.blit(diff, (SCREEN_W - diff.get_width() - 10, 70))
        tbar = "#" * torch_level + "-" * (PLAYER_TORCH_LEVELS - torch_level)
        tl = text(font, f"TORCH [{tbar}] {torch_level * 10}%  (Y/U)",
                  (255, 190, 90) if torch_level else (150, 150, 150))
        screen.blit(tl, (SCREEN_W - tl.get_width() - 10, 90))
        mk = text(font, f"MINOTAURS SLAIN: {minotaur_kills}/{WIN_MINOTAURS}",
                  (255, 90, 70))
        screen.blit(mk, (SCREEN_W - mk.get_width() - 10, 110))

        if hurt_t > 0:                           # red flash when hit
            tint_view((200, 0, 0), int(110 * hurt_t / HIT_FLASH))
        if dead_t > 0:
            tint_view((200, 0, 0), 120)
            sub = text(font_big, f"Final score: {score}", (255, 230, 200))
            screen.blit(sub, ((SCREEN_W - sub.get_width()) // 2, 300))

        if won:                                  # victory screen
            tint_view((40, 30, 0), 150)
            glow = round(4 + 4 * math.sin(now * 4)) / 8     # 9 shades (cached)
            title = text(font_huge, "YOU WON!",
                         (255, int(200 + 55 * glow), int(60 + 120 * glow)))
            screen.blit(title, ((SCREEN_W - title.get_width()) // 2, 130))
            lines = [(font_big, f"All {WIN_MINOTAURS} minotaurs slain!",
                      (255, 230, 200)),
                     (font_big, f"Final score: {score}", (255, 230, 200)),
                     (font, "Press ENTER to play again", (255, 255, 120))]
            y = 230
            for f_, line, col in lines:
                img = text(f_, line, col)
                screen.blit(img, ((SCREEN_W - img.get_width()) // 2, y))
                y += 44

        if message_t > 0:
            msg = text(font_big, message, (255, 80, 40))
            screen.blit(msg, ((SCREEN_W - msg.get_width()) // 2, 140))

        if aiming_at_lever():                    # secret torch hint
            h = text(font, "This torch looks loose...  (click or E)",
                     (255, 230, 150))
            screen.blit(h, ((SCREEN_W - h.get_width()) // 2, VIEW_H // 2 + 40))
        elif dead_t <= 0:                        # door hint
            c = door_ahead()
            if c is not None and doors[c]["target"] == 0:
                h = text(font, "E: OPEN DOOR", (255, 230, 150))
                screen.blit(h, ((SCREEN_W - h.get_width()) // 2,
                                VIEW_H // 2 + 40))

        # simple crosshair so you can aim
        cxh, cyh = SCREEN_W // 2, VIEW_H // 2
        pygame.draw.line(screen, (255, 255, 255), (cxh - 8, cyh), (cxh - 3, cyh))
        pygame.draw.line(screen, (255, 255, 255), (cxh + 3, cyh), (cxh + 8, cyh))
        pygame.draw.line(screen, (255, 255, 255), (cxh, cyh - 8), (cxh, cyh - 3))
        pygame.draw.line(screen, (255, 255, 255), (cxh, cyh + 3), (cxh, cyh + 8))

        # status bar
        if dead_t > 0:
            expr = "dead"
        elif ouch_t > 0:
            expr = "ouch"
        elif invuln > 0:
            expr = "god"
        elif grin_t > 0:
            expr = "grin"
        else:
            expr = "normal"
        bar.draw(screen, dt, score, health, mana, invuln, expr, now)

        if gpu:
            gl.present(screen, tints)
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
