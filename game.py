import pygame
import random
from collections import namedtuple, deque
import numpy as np

pygame.init()
font = pygame.font.SysFont('arial', 25)

Point = namedtuple('Point', 'x, y')

WHITE  = (255, 255, 255)
GREEN  = (0, 200, 0)
BLACK  = (0, 0, 0)
ORANGE = (255, 140, 0)
RED    = (200, 0, 0)

BLOCK_SIZE = 10
SPEED = 50000

# ------------------------------------------------------------------
# Fire parameters
# ------------------------------------------------------------------
FIRE_SPREAD_CHANCE   = 0.4
FIRE_SPREAD_INTERVAL = 3

FIRE_CELL_DAMAGE     = -30.0          # make stepping on fire catastrophic
FIRE_DEATH_THRESHOLD = 2

# Distance‑graded heat penalty – strong enough to push agents away
HEAT_PENALTY = {1: -15.0, 2: -10.0, 3: -8.0, 4: -3.0}
HEAT_RADIUS  = 4

# Timeout settings
BASE_TIMEOUT = 500
MAX_TIMEOUT  = 600

# Smoke parameters
SMOKE_SPREAD_INTERVAL = 2
SMOKE_DEATH_THRESHOLD = 15

# Layer properties: (spread_chance, spread_interval, damage_per_step)
SMOKE_LAYERS = {
    1: {'chance': 0.7, 'interval': 2,  'damage': -1.0},  # thin, spreads fast
    2: {'chance': 0.4, 'interval': 5,  'damage': -3.0},  # medium, delayed
    3: {'chance': 0.2, 'interval': 10, 'damage': -8.0},  # dense, slow but lethal
}

AGENT_COLORS = [
    (0,   0,   255),
    (255, 0,   0  ),
    (0,   255, 255),
    (255, 0,   255),
    (100, 200, 255),
    (0,   255, 0  ),
    (255, 255, 0  ),
    (255, 255, 255),
]


class FireExitAI:

    def __init__(self, w=900, h=600):
        self.walls        = set()
        self.exits        = []
        self.spawns       = []
        self._open_cells  = []
        self._fire_zones  = []

        self._load_map('map.txt')

        self.w = w
        self.h = h
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('FireExit')
        self.clock = pygame.time.Clock()

        self._precompute_static_bfs()
        self.reset()
        # allow external control of simulation speed (1.0 = normal)
        self.time_scale = 1.0
        self._time_accumulator = 0.0

    # ------------------------------------------------------------------
    # MAP LOADING
    # (unchanged)
    # ------------------------------------------------------------------

    def _load_map(self, filepath):
        with open(filepath, 'r') as f:
            lines = f.readlines()

        all_open   = []
        room_cells = set()
        door_cells = set()

        for row, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            cells = line.split()
            for col, cell in enumerate(cells):
                x  = col * BLOCK_SIZE
                y  = row * BLOCK_SIZE
                pt = Point(x, y)
                if cell == '1':
                    self.walls.add(pt)
                elif cell == '2':
                    self.exits.append(pt)
                elif cell == '6':
                    self.spawns.append(pt)
                    all_open.append(pt)
                    room_cells.add(pt)
                elif cell == '3':
                    all_open.append(pt)
                    self._fire_zones.append(pt)
                    room_cells.add(pt)
                elif cell == '4':
                    all_open.append(pt)
                    door_cells.add(pt)
                elif cell == '5':
                    all_open.append(pt)
                    room_cells.add(pt)
                elif cell == '0':
                    all_open.append(pt)

        spawn_set        = set(self.spawns)
        exit_set         = set(self.exits)
        self._open_cells = [p for p in all_open
                            if p not in spawn_set and p not in exit_set]

        if not self._fire_zones:
            self._fire_zones = list(self._open_cells)

        self._room_of    = {}
        self._room_doors = {}
        self._door_cells = door_cells

        room_id   = 0
        unvisited = set(room_cells)

        while unvisited:
            seed      = next(iter(unvisited))
            queue     = deque([seed])
            this_room = []
            visited   = {seed}

            while queue:
                pos = queue.popleft()
                this_room.append(pos)
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nxt = Point(pos.x + dc * BLOCK_SIZE,
                                pos.y + dr * BLOCK_SIZE)
                    if nxt in unvisited and nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

            for pt in this_room:
                self._room_of[pt] = room_id
            unvisited -= visited

            doors_here = []
            for pt in this_room:
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    neighbor = Point(pt.x + dc * BLOCK_SIZE,
                                     pt.y + dr * BLOCK_SIZE)
                    if neighbor in door_cells:
                        doors_here.append(neighbor)

            self._room_doors[room_id] = list(set(doors_here))
            room_id += 1

    # ------------------------------------------------------------------
    # WALL / BOUNDARY / DANGER
    # ------------------------------------------------------------------
    def _is_wall_or_boundary(self, pt):
        if pt.x >= self.w or pt.x < 0 or pt.y >= self.h or pt.y < 0:
            return True
        return pt in self.walls

    def _is_danger(self, pt):
        if self._is_wall_or_boundary(pt):
            return True
        return pt in self.fire_cells

    def _fire_adjacent(self, pt):
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            if Point(pt.x + dc * BLOCK_SIZE, pt.y + dr * BLOCK_SIZE) in self.fire_cells:
                return True
        return False

    def _heat_penalty(self, pt):
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (-1, 1), (1, -1), (1, 1)]
        min_fire_dist = float('inf')
        for dr, dc in directions:
            for steps in range(1, HEAT_RADIUS + 1):
                check = Point(pt.x + dc * BLOCK_SIZE * steps,
                              pt.y + dr * BLOCK_SIZE * steps)
                if self._is_wall_or_boundary(check):
                    break
                if check in self.fire_cells:
                    min_fire_dist = min(min_fire_dist, steps)
                    break
        return HEAT_PENALTY.get(min_fire_dist, 0.0)

    # ------------------------------------------------------------------
    # STATIC BFS
    # ------------------------------------------------------------------
    def _precompute_static_bfs(self):
        self._static_bfs_cache = {}
        queue = deque()
        for exit_pt in self.exits:
            queue.append((exit_pt, 0))
            self._static_bfs_cache[exit_pt] = 0
        while queue:
            pos, dist = queue.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = Point(pos.x + dc * BLOCK_SIZE, pos.y + dr * BLOCK_SIZE)
                if nxt not in self._static_bfs_cache and not self._is_wall_or_boundary(nxt):
                    self._static_bfs_cache[nxt] = dist + 1
                    queue.append((nxt, dist + 1))

        self._static_exit_distances = {}
        for exit_pt in self.exits:
            distances = {exit_pt: 0}
            q         = deque([(exit_pt, 0)])
            while q:
                pos, dist = q.popleft()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nxt = Point(pos.x + dc * BLOCK_SIZE, pos.y + dr * BLOCK_SIZE)
                    if nxt not in distances and not self._is_wall_or_boundary(nxt):
                        distances[nxt] = dist + 1
                        q.append((nxt, dist + 1))
            self._static_exit_distances[exit_pt] = distances

    # ------------------------------------------------------------------
    # DYNAMIC BFS
    # ------------------------------------------------------------------
    def _recompute_dynamic_bfs(self):
        self._bfs_cache = {}
        queue = deque()
        for exit_pt in self.exits:
            queue.append((exit_pt, 0))
            self._bfs_cache[exit_pt] = 0
        while queue:
            pos, dist = queue.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = Point(pos.x + dc * BLOCK_SIZE, pos.y + dr * BLOCK_SIZE)
                if nxt not in self._bfs_cache:
                    if not self._is_wall_or_boundary(nxt) and nxt not in self.fire_cells:
                        self._bfs_cache[nxt] = dist + 1
                        queue.append((nxt, dist + 1))

        self._exit_distances = {}
        for exit_pt in self.exits:
            distances = {exit_pt: 0}
            q         = deque([(exit_pt, 0)])
            while q:
                pos, dist = q.popleft()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nxt = Point(pos.x + dc * BLOCK_SIZE, pos.y + dr * BLOCK_SIZE)
                    if nxt not in distances:
                        if not self._is_wall_or_boundary(nxt) and nxt not in self.fire_cells:
                            distances[nxt] = dist + 1
                            q.append((nxt, dist + 1))
            self._exit_distances[exit_pt] = distances

        self._exit_score_cache = {}

    def bfs_distance(self, pos):
        return self._bfs_cache.get(pos, float('inf'))

    # ------------------------------------------------------------------
    # EXIT SCORING (unchanged)
    # ------------------------------------------------------------------
    def _score_exit(self, start, exit_pt):
        cache_key = (start, exit_pt)
        if cache_key in self._exit_score_cache:
            return self._exit_score_cache[cache_key]

        dist_map     = self._exit_distances.get(exit_pt, {})
        dist_to_exit = dist_map.get(start, None)
        if dist_to_exit is None:
            self._exit_score_cache[cache_key] = (float('inf'), float('inf'))
            return (float('inf'), float('inf'))

        path_hazard = 0
        current     = start
        visited     = {current}
        steps       = 0
        max_steps   = dist_to_exit + 5

        while current != exit_pt and steps < max_steps:
            best_next = None
            best_d    = float('inf')

            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = Point(current.x + dc * BLOCK_SIZE,
                            current.y + dr * BLOCK_SIZE)
                if nxt in visited:
                    continue
                nd = dist_map.get(nxt, float('inf'))
                if nd < best_d:
                    best_d    = nd
                    best_next = nxt

            if best_next is None:
                break

            if best_next != exit_pt and self._fire_adjacent(best_next):
                path_hazard += 1

            visited.add(best_next)
            current = best_next
            steps  += 1

        result = (path_hazard, dist_to_exit)
        self._exit_score_cache[cache_key] = result
        return result

    def get_nearest_exit(self, pos):
        return min(
            self.exits,
            key=lambda e: self._exit_distances.get(e, {}).get(pos, float('inf'))
        )

    def get_safest_exit(self, pos):
        scored = [(self._score_exit(pos, e), e) for e in self.exits]
        scored.sort(key=lambda x: (x[0][0], x[0][1]))

        best_hazard, best_dist = scored[0][0]
        if best_dist < float('inf'):
            return scored[0][1]

        return min(
            self.exits,
            key=lambda e: self._static_exit_distances.get(e, {}).get(pos, float('inf'))
        )

    # ------------------------------------------------------------------
    # ROOM SYSTEM
    # ------------------------------------------------------------------
    def in_room(self, pt):
        return pt in self._room_of

    def get_room_doors(self, pt):
        room_id = self._room_of.get(pt, None)
        if room_id is None:
            return []
        return self._room_doors.get(room_id, [])

    def get_nearest_unblocked_door(self, pt):
        doors = self.get_room_doors(pt)
        if not doors:
            return (None, float('inf'), None, float('inf'))

        visited  = {pt: 0}
        queue    = deque([(pt, 0)])
        door_set = set(doors)
        found    = {}   # door -> distance

        while queue and len(found) < len(doors):
            pos, dist = queue.popleft()
            if pos in door_set:
                found[pos] = dist
                continue
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = Point(pos.x + dc * BLOCK_SIZE,
                            pos.y + dr * BLOCK_SIZE)
                if nxt not in visited:
                    if not self._is_wall_or_boundary(nxt) and nxt not in self.fire_cells:
                        visited[nxt] = dist + 1
                        queue.append((nxt, dist + 1))

        if not found:
            return (None, float('inf'), None, float('inf'))

        # Score doors: distance - heat_penalty(door)
        scored = []
        for door, dist in found.items():
            door_heat = self._heat_penalty(door)
            score = dist - door_heat   # lower is better
            scored.append((score, door, dist))
        scored.sort(key=lambda x: x[0])

        best = scored[0]
        best_door, best_dist = best[1], best[2]
        second_door, second_dist = None, float('inf')
        if len(scored) > 1:
            second_door, second_dist = scored[1][1], scored[1][2]

        return (best_door, best_dist, second_door, second_dist)

    # ------------------------------------------------------------------
    # RESET
    # ------------------------------------------------------------------
    def reset(self):
        self.persons          = [Point(s.x, s.y) for s in self.spawns]
        self.escaped          = [False] * len(self.persons)
        self.dead             = [False] * len(self.persons)
        self.last_actions     = [[0, 0, 0, 0] for _ in range(len(self.spawns))]
        self.recent_positions = [deque(maxlen=6) for _ in range(len(self.spawns))]
        self.fire_exposure    = [0] * len(self.spawns)
        self.smoke_cells = {} # Point -> layer (1, 2, or 3)
        self.smoke_exposure = [0] * len(self.spawns)

        self.score           = 0
        self.frame_iteration = 0

        fire_start             = random.choice(self._fire_zones)
        self.fire_cells        = {fire_start}
        self._exit_score_cache = {}
        self._recompute_dynamic_bfs()

    # ------------------------------------------------------------------
    # FIRE SPREADING
    # ------------------------------------------------------------------
    def _spread_fire(self):
        new_fire = set()
        for cell in self.fire_cells:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = Point(cell.x + dc * BLOCK_SIZE,
                                 cell.y + dr * BLOCK_SIZE)
                if self._is_wall_or_boundary(neighbor):
                    continue
                if neighbor in self.exits:
                    continue
                if neighbor not in self.fire_cells:
                    if random.random() < FIRE_SPREAD_CHANCE:
                        new_fire.add(neighbor)
        if new_fire:
            self.fire_cells |= new_fire
            return True
        return False
    
    def _spread_smoke(self):
        new_smoke = dict(self.smoke_cells)

        for cell, layer in self.smoke_cells.items():
            if layer < 3 and self.frame_iteration % SMOKE_LAYERS[layer + 1]['interval'] == 0:
                new_smoke[cell] = layer + 1

            props = SMOKE_LAYERS[layer]
            if self.frame_iteration % props['interval'] == 0:
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    neighbor = Point(cell.x + dc * BLOCK_SIZE,
                                     cell.y + dr * BLOCK_SIZE)
                    if self._is_wall_or_boundary(neighbor):
                        continue
                    if neighbor in self.fire_cells:
                        continue
                    if random.random() < props['chance']:
                        existing = new_smoke.get(neighbor, 0)
                        if existing < layer:
                            new_smoke[neighbor] = layer

        # fire cells seed layer 1 smoke to neighbors
        if self.frame_iteration % SMOKE_LAYERS[1]['interval'] == 0:
            for cell in self.fire_cells:
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1),
                               (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                    neighbor = Point(cell.x + dc * BLOCK_SIZE,
                                     cell.y + dr * BLOCK_SIZE)
                    if self._is_wall_or_boundary(neighbor):
                        continue
                    if neighbor in self.fire_cells:
                        continue
                    if random.random() < SMOKE_LAYERS[1]['chance']:
                        existing = new_smoke.get(neighbor, 0)
                        if existing < 1:
                            new_smoke[neighbor] = 1
        
        self.smoke_cells = new_smoke

    # ------------------------------------------------------------------
    # PLAY STEP
    # ------------------------------------------------------------------
    def play_step(self, actions):
        # Process window events once per play_step
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); quit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                pygame.quit(); quit()

        # Determine how many internal simulation steps to run this frame
        # Use a fractional accumulator so fractional time_scale values
        # are handled smoothly (avoids losing fractional steps and
        # skipping important intermediate tiles at non-integer FPS).
        ts = float(getattr(self, 'time_scale', 1.0))
        self._time_accumulator += ts
        steps = int(self._time_accumulator)
        if steps <= 0:
            steps = 1
        # Cap to avoid runaway loops if time_scale is extreme
        MAX_SUBSTEPS = 20
        if steps > MAX_SUBSTEPS:
            steps = MAX_SUBSTEPS
        self._time_accumulator -= steps

        # If `actions` is callable, call it to obtain fresh actions each substep.
        actions_callable = callable(actions)

        total_rewards = [0.0] * len(self.persons)
        all_done = False

        for _ in range(steps):
            # obtain actions for this substep (callable support)
            if actions_callable:
                current_actions = actions()
            else:
                current_actions = actions
            self.frame_iteration += 1

            if self.frame_iteration % FIRE_SPREAD_INTERVAL == 0:
                if self._spread_fire():
                    self._recompute_dynamic_bfs()
            self._spread_smoke()

            for i in range(len(self.persons)):
                if self.escaped[i] or self.dead[i]:
                    continue
                old_pos = self.persons[i]
                self._move_person(i, current_actions[i])
                self.last_actions[i] = current_actions[i]
                current_pos = self.persons[i]

                # ---------- EXIT ----------
                if current_pos in self.exits:
                    self.escaped[i] = True
                    self.score      += 1
                    time_bonus      = max(0, (BASE_TIMEOUT - self.frame_iteration) / 20)
                    total_rewards[i] += 10 + time_bonus
                    continue

                # ---------- FIRE CELL ----------
                if current_pos in self.fire_cells:
                    self.fire_exposure[i] += 1
                    total_rewards[i] += FIRE_CELL_DAMAGE
                    if self.fire_exposure[i] >= FIRE_DEATH_THRESHOLD:
                        self.dead[i] = True
                        total_rewards[i]   += -50
                    continue
                else:
                    self.fire_exposure[i] = max(0, self.fire_exposure[i] - 1)

                # ---------- SMOKE DAMAGE ----------
                if current_pos in self.smoke_cells:
                    layer = self.smoke_cells[current_pos]
                    damage = SMOKE_LAYERS[layer]['damage']
                    self.smoke_exposure[i] += layer
                    total_rewards[i] += damage
                    if self.smoke_exposure[i] >= SMOKE_DEATH_THRESHOLD:
                        self.dead[i] = True
                        total_rewards[i] += -50
                        continue
                
                else:
                    self.smoke_exposure[i] = max(0, self.smoke_exposure[i] - 1)

                # ---------- HEAT PENALTY ----------
                heat = self._heat_penalty(current_pos)
                total_rewards[i] += heat

                # ---------- PROGRESS REWARD (with danger‑zone override) ----------
                self.recent_positions[i].append(current_pos)
                recent = list(self.recent_positions[i])

                if heat < 0:   # agent is in a heat‑affected cell
                    old_heat = self._heat_penalty(old_pos)
                    if heat > old_heat:
                        reward = 2.0
                    elif heat < old_heat:
                        reward = -2.0
                    else:
                        reward = 0.0
                else:
                    # SAFE zone – original progress reward (encourages speed)
                    if self.in_room(old_pos):
                        best_door, door_dist_new, _, _ = self.get_nearest_unblocked_door(current_pos)
                        _, door_dist_old, _, _         = self.get_nearest_unblocked_door(old_pos)

                        if best_door is not None:
                            if door_dist_new < door_dist_old:
                                reward = 1.0
                            elif door_dist_new == door_dist_old:
                                reward = -1.5
                            else:
                                reward = -1.0
                            if current_pos in self._door_cells:
                                # make door cells more attractive to encourage leaving rooms
                                reward += 6.0
                        else:
                            safest   = self.get_safest_exit(old_pos)
                            old_dist = self._exit_distances.get(safest, {}).get(old_pos, float('inf'))
                            new_dist = self._exit_distances.get(safest, {}).get(current_pos, float('inf'))
                            if new_dist < old_dist:
                                reward = 2.0
                            elif new_dist == old_dist:
                                reward = -2.0
                            else:
                                reward = -1.5
                    else:
                        safest   = self.get_safest_exit(old_pos)
                        old_dist = self._exit_distances.get(safest, {}).get(old_pos, float('inf'))
                        new_dist = self._exit_distances.get(safest, {}).get(current_pos, float('inf'))
                        if new_dist < old_dist:
                            reward = 1.0
                        elif new_dist == old_dist:
                            reward = -1.5
                        else:
                            reward = -1.0

                    if self.last_actions[i] == current_actions[i]: # Smoothen direction
                        reward += 0.2

                # small per-step time penalty to encourage speed (pure reward shaping)
                reward += -0.1

                # Stagnation penalty – increased to stop dithering
                if len(recent) >= 2 and recent.count(current_pos) >= 2:
                    reward -= 10.0

                total_rewards[i] += reward

            # ---------- TIMEOUT ----------
            fire_ratio      = len(self.fire_cells) / max(len(self._open_cells), 1)
            dynamic_timeout = min(int(BASE_TIMEOUT * (1 + fire_ratio)), MAX_TIMEOUT)

            if self.frame_iteration > dynamic_timeout:
                for i in range(len(self.persons)):
                    if not self.escaped[i] and not self.dead[i]:
                        self.dead[i] = True
                        total_rewards[i]  += -10

            all_done = all(self.escaped[i] or self.dead[i]
                           for i in range(len(self.persons)))

            if all_done:
                break

        # Single UI update per play_step call
        self._update_ui()
        self.clock.tick(SPEED)
        return total_rewards, all_done, self.score

    # ------------------------------------------------------------------
    # COLLISION & RENDERING & MOVEMENT (unchanged)
    # ------------------------------------------------------------------
    def is_collision(self, pt=None, ignore_index=None):
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        if pt in self.walls:
            return True
        for i, person in enumerate(self.persons):
            if ignore_index is not None and i == ignore_index:
                continue
            if self.escaped[i] or self.dead[i]:
                continue
            if pt == person:
                return True
        return False

    def _update_ui(self):
        self.display.fill(BLACK)
        for ep in self.exits:
            pygame.draw.rect(self.display, GREEN, pygame.Rect(ep.x, ep.y, BLOCK_SIZE, BLOCK_SIZE))
        for w in self.walls:
            pygame.draw.rect(self.display, WHITE, pygame.Rect(w.x, w.y, BLOCK_SIZE, BLOCK_SIZE))
        for d in self._door_cells:
            pygame.draw.rect(self.display, (0, 100, 255), pygame.Rect(d.x, d.y, BLOCK_SIZE, BLOCK_SIZE))
        SMOKE_COLORS = {
            1: (180, 180, 180),
            2: (120, 120, 120),
            3: (60, 60, 60),
        }
        for cell, layer in self.smoke_cells.items():
            pygame.draw.rect(self.display, SMOKE_COLORS[layer],
                             pygame.Rect(cell.x, cell.y, BLOCK_SIZE, BLOCK_SIZE))
        for cell in self.fire_cells:
            pygame.draw.rect(self.display, ORANGE, pygame.Rect(cell.x, cell.y, BLOCK_SIZE, BLOCK_SIZE))
        for i, person in enumerate(self.persons):
            if self.escaped[i]: continue
            if self.dead[i]: color = (128, 128, 128)
            elif person in self.fire_cells: color = RED
            else: color = AGENT_COLORS[i % len(AGENT_COLORS)]
            pygame.draw.rect(self.display, color, pygame.Rect(person.x, person.y, BLOCK_SIZE, BLOCK_SIZE))
            label = font.render(str(i), True, (250, 0, 0))
            self.display.blit(label, [person.x, person.y])
        active = sum(1 for i in range(len(self.persons)) if not self.escaped[i] and not self.dead[i])
        text = font.render(f"Score:{self.score}  Fire:{len(self.fire_cells)}  Frame:{self.frame_iteration}  Active:{active}", True, WHITE)
        self.display.blit(text, [0, 0])
        pygame.display.flip()

    def _move_person(self, index, action):
        head = self.persons[index]
        x, y = head.x, head.y
        if   np.array_equal(action, [1,0,0,0]): y -= BLOCK_SIZE
        elif np.array_equal(action, [0,1,0,0]): y += BLOCK_SIZE
        elif np.array_equal(action, [0,0,1,0]): x -= BLOCK_SIZE
        elif np.array_equal(action, [0,0,0,1]): x += BLOCK_SIZE
        new_pos = Point(x, y)
        if not self.is_collision(new_pos, ignore_index=index):
            self.persons[index] = new_pos