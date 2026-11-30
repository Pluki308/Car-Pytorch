"""
car_sim.py - 2D top-down simulatie van een afstandbestuurbare auto met 3 afstandssensoren.
 
Installeren:   pip install numpy pygame
Menselijk:     python car_sim.py            (pijltjes of WASD, R = reset, T = spoor aan/uit, ESC = stop)
Demo-AI:       python car_sim.py --demo     (simpel regel-gebaseerd voorbeeld van een agent)
 
Gebruik voor training (zonder venster):
 
    from car_sim import CarEnv
    env = CarEnv()
    obs, info = env.reset()
    for _ in range(1000):
        action = [1.0, 0.0]            # [gas, sturen]
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()
 
Conventies
- Wereldcoordinaten in meters, x naar rechts, y naar boven (bovenaanzicht).
- Hoek van de auto (heading) in radialen, 0 = naar +x, tegen de klok in positief.
- Sensorhoeken: graden t.o.v. vooruit, POSITIEF = RECHTS, negatief = links.
- Observatie: [links, vooruit, rechts], elk genormaliseerd naar 0..1 (afstand / max bereik).
- Actie: [gas, sturen]; gas -1..1 (achteruit..vooruit), sturen -1..1 (links..rechts).
  Of een geheel getal 0..6 (zie CarEnv.DISCRETE_ACTIONS).
"""
from __future__ import annotations
 
import argparse
import math
from dataclasses import dataclass

import random
 
import numpy as np
 
 
# --------------------------------------------------------------------------- #
# Configuratie van de auto
# --------------------------------------------------------------------------- #
@dataclass
class CarConfig:
    length: float = 0.28            # m
    width: float = 0.10             # m
    max_speed: float = 0.40         # m/s
    accel_time: float = 0.30        # s om van 0 naar max_speed te gaan
    turn_time_360: float = 1.5      # s voor een volledige 360 graden draai
    # Volgorde: links, vooruit, rechts (positief = rechts)
    sensor_angles_deg: tuple = (-47.0, 0.0, 30.0)
    sensor_names: tuple = ("links", "vooruit", "rechts")
    sensor_forward_offset: float = 0.14   # sensoren zitten op de voorkant (lengte / 2)
    sensor_lateral_offset: float = 0.0    # + = rechts van het midden
    sensor_max_range: float = 2.0         # m (pas aan aan jouw echte sensor)
    sensor_noise_std: float = 0        # m, ruis op de metingen (0 = geen)
 
 
# --------------------------------------------------------------------------- #
# Geometrie
# --------------------------------------------------------------------------- #
def cast_ray(origin, angle, walls: np.ndarray, max_range: float) -> float:
    """Afstand van origin langs richting 'angle' tot de dichtstbijzijnde muur."""
    dx, dy = math.cos(angle), math.sin(angle)
    ax, ay, bx, by = walls[:, 0], walls[:, 1], walls[:, 2], walls[:, 3]
    ex, ey = bx - ax, by - ay
    denom = dx * ey - dy * ex
    ox, oy = ax - origin[0], ay - origin[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ox * ey - oy * ex) / denom
        u = (ox * dy - oy * dx) / denom
    valid = (np.abs(denom) > 1e-12) & (t >= 0) & (u >= 0) & (u <= 1)
    if valid.any():
        return float(min(t[valid].min(), max_range))
    return float(max_range)
 
 
def polygon_hits_walls(poly, walls: np.ndarray) -> bool:
    """True als de (convexe) polygoon een muursegment kruist of raakt."""
    ax, ay, bx, by = walls[:, 0], walls[:, 1], walls[:, 2], walls[:, 3]
    n = len(poly)
    crosses_a = np.empty((n, len(walls)))
    for i in range(n):
        px, py = poly[i]
        qx, qy = poly[(i + 1) % n]
        d1 = (ay - py) * (qx - px) - (qy - py) * (ax - px)
        d2 = (by - py) * (qx - px) - (qy - py) * (bx - px)
        d3 = (py - ay) * (bx - ax) - (by - ay) * (px - ax)
        d4 = (qy - ay) * (bx - ax) - (by - ay) * (qx - ax)
        if np.any((d1 * d2 < 0) & (d3 * d4 < 0)):
            return True
        crosses_a[i] = (qx - px) * (ay - py) - (qy - py) * (ax - px)
    # muureinde binnen de auto
    inside = np.all(crosses_a <= 0, axis=0) | np.all(crosses_a >= 0, axis=0)
    return bool(inside.any())
 
 
def rect_walls(x0, y0, x1, y1):
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]
 
 
def make_default_walls() -> np.ndarray:
    """Standaardomgeving: 4 x 3 m arena met twee tussenmuren en een blok.
    Pas dit aan (of geef je eigen lijst segmenten (x1, y1, x2, y2) mee aan CarEnv)."""
    w = []
    w += rect_walls(0.0, 0.0, 4.0, 3.0)
    w += [(1.4, 0.0, 1.4, 1.7)]
    w += [(2.6, 3.0, 2.6, 1.3)]
    w += rect_walls(3.0, 0.5, 3.4, 0.9)
    return np.array(w, dtype=float)
 
def min_dist_to_walls(p, walls: np.ndarray) -> float:
    """Kleinste afstand van punt p tot een van de muursegmenten."""
    ax, ay, bx, by = walls[:, 0], walls[:, 1], walls[:, 2], walls[:, 3]
    ex, ey = bx - ax, by - ay
    L2 = np.maximum(ex * ex + ey * ey, 1e-12)
    t = np.clip(((p[0] - ax) * ex + (p[1] - ay) * ey) / L2, 0.0, 1.0)
    return float(np.min(np.hypot(p[0] - (ax + t * ex), p[1] - (ay + t * ey))))


def seg_seg_dist(s1, s2) -> float:
    """Kleinste afstand tussen twee segmenten (0 bij kruisen of raken)."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])
    a, b, c, d = s1[:2], s1[2:], s2[:2], s2[2:]
    if ccw(a, b, c) * ccw(a, b, d) < 0 and ccw(c, d, a) * ccw(c, d, b) < 0:
        return 0.0
    seg1 = np.array([s1], dtype=float)
    seg2 = np.array([s2], dtype=float)
    return min(min_dist_to_walls(c, seg1), min_dist_to_walls(d, seg1),
               min_dist_to_walls(a, seg2), min_dist_to_walls(b, seg2))


def groups_ok(kind_a, segs_a, kind_b, segs_b, gap) -> bool:
    """True als alle segmenten van twee obstakels minstens 'gap' uit elkaar liggen.
    Uitzondering: een tussenmuur mag de buitenmuur raken (daar zit hij aan vast)."""
    for sa in segs_a:
        for sb in segs_b:
            d = seg_seg_dist(sa, sb)
            if d >= gap:
                continue
            if d < 1e-9 and {kind_a, kind_b} == {"outer", "stub"}:
                continue
            return False
    return True


def make_random_walls(rng, arena=(4.0, 3.0), min_gap=0.25) -> np.ndarray:
    """Willekeurige arena. Elke doorgang is minstens 'min_gap' breed."""
    W, H = arena
    groups = [("outer", rect_walls(0.0, 0.0, W, H))]

    def try_add(kind, segs):
        if all(groups_ok(kind, segs, k, g, min_gap) for k, g in groups):
            groups.append((kind, segs))
            return True
        return False

    # tussenmuren die vanaf een buitenmuur naar binnen steken
    for _ in range(int(rng.integers(2, 5))):
        for _try in range(30):
            length = rng.uniform(0.6, 1.8)
            if rng.random() < 0.5:                       # verticaal
                x = rng.uniform(0.5, W - 0.5)
                seg = (x, 0, x, length) if rng.random() < 0.5 else (x, H, x, H - length)
            else:                                        # horizontaal
                y = rng.uniform(0.5, H - 0.5)
                seg = (0, y, length, y) if rng.random() < 0.5 else (W, y, W - length, y)
            if try_add("stub", [seg]):
                break

    # losse blokken
    for _ in range(int(rng.integers(0, 4))):
        for _try in range(30):
            bw, bh = rng.uniform(0.2, 0.5, size=2)
            x0 = rng.uniform(min_gap, W - min_gap - bw)
            y0 = rng.uniform(min_gap, H - min_gap - bh)
            if try_add("block", rect_walls(x0, y0, x0 + bw, y0 + bh)):
                break

    return np.array([s for _, g in groups for s in g], dtype=float)

 
# --------------------------------------------------------------------------- #
# De auto
# --------------------------------------------------------------------------- #
class Car:
    def __init__(self, cfg: CarConfig):
        self.cfg = cfg
        self.x = self.y = self.heading = self.v = 0.0
 
    def set_pose(self, x, y, heading):
        self.x, self.y, self.heading, self.v = x, y, heading, 0.0
 
    def get_state(self):
        return (self.x, self.y, self.heading, self.v)
 
    def set_state(self, s):
        self.x, self.y, self.heading, self.v = s
 
    # lokaal assenstelsel: f = vooruit, r = rechts
    def local_to_world(self, f, r):
        c, s = math.cos(self.heading), math.sin(self.heading)
        return (self.x + c * f + s * r, self.y + s * f - c * r)
 
    def corners(self):
        L, W = self.cfg.length / 2, self.cfg.width / 2
        return [self.local_to_world(L, -W), self.local_to_world(L, W),
                self.local_to_world(-L, W), self.local_to_world(-L, -W)]
 
    def front_wheel(self, side):
        """side = +1 rechtervoorwiel, -1 linkervoorwiel."""
        return self.local_to_world(self.cfg.length / 2, side * self.cfg.width / 2)
 
    def sensor_origin(self):
        return self.local_to_world(self.cfg.sensor_forward_offset, self.cfg.sensor_lateral_offset)
 
    def dynamics(self, throttle, steer, dt):
        c = self.cfg
        throttle = max(-1.0, min(1.0, throttle))
        steer = max(-1.0, min(1.0, steer))
 
        # snelheid: lineaire versnelling richting doelsnelheid
        max_dv = c.max_speed / c.accel_time * dt
        self.v += max(-max_dv, min(max_dv, throttle * c.max_speed - self.v))
 
        # draaien om het voorwiel aan de kant waar je heen stuurt
        if abs(steer) > 1e-9:
            side = 1 if steer > 0 else -1
            px, py = self.front_wheel(side)
            dth = -steer * (2 * math.pi / c.turn_time_360) * dt   # rechts = met de klok mee
            cs, sn = math.cos(dth), math.sin(dth)
            dx, dy = self.x - px, self.y - py
            self.x = px + dx * cs - dy * sn
            self.y = py + dx * sn + dy * cs
            self.heading += dth
 
        # vooruit/achteruit rijden langs de (nieuwe) richting
        self.x += self.v * math.cos(self.heading) * dt
        self.y += self.v * math.sin(self.heading) * dt
        self.heading = (self.heading + math.pi) % (2 * math.pi) - math.pi
 
 
# --------------------------------------------------------------------------- #
# De omgeving (Gymnasium-achtige API)
# --------------------------------------------------------------------------- #
class CarEnv:
    # actie-id: (gas, sturen)
    DISCRETE_ACTIONS = {0: (1, 0), 1: (1, -1), 2: (1, 1),
                        3: (0, -1), 4: (0, 1), 5: (-1, 0)}
    PHYSICS_DT = 0.01
 
    def __init__(self, config: CarConfig | None = None, walls=None,
                start_pose=(0.5, 0.5, 0.0), randomize_start=False,
                dt=0.05, max_steps=600, terminate_on_collision=True, seed=None,
                random_walls=False, arena=(4.0, 3.0)):          # <-- nieuw
        self.cfg = config or CarConfig()
        self.car = Car(self.cfg)
        self.walls = np.asarray(walls if walls is not None else make_default_walls(), dtype=float)
        self.start_pose = start_pose            # (x, y, heading in radialen)
        self.randomize_start = randomize_start
        self.dt = dt                            # tijd per env.step()
        self.max_steps = max_steps
        self.terminate_on_collision = terminate_on_collision
        self.rng = np.random.default_rng(seed)
        self.n_sensors = len(self.cfg.sensor_angles_deg)
        self.steps = 0
        self.last_collided = False
        self.last_dist = np.full(self.n_sensors, self.cfg.sensor_max_range)
        self.last_origin = (0.0, 0.0)
        self.last_hits = []
        self.renderer = None
        self.window_closed = False
        self.last_steer = 0.0  
        self.last_throttle = 0.0
        self.random_walls = random_walls                          # <-- nieuw
        self.arena = arena                                        # <-- nieuw
 
    # ---- API ---------------------------------------------------------------
    def _place_car(self) -> bool:
        """Zet de auto neer en geef True als de startplek vrij is."""
        if self.randomize_start:
            lo = self.walls[:, :2].min(axis=0) + 0.25
            hi = self.walls[:, :2].max(axis=0) - 0.25
            x, y = self.rng.uniform(lo, hi)
            h = self.rng.uniform(-math.pi, math.pi)
            self.car.set_pose(x, y, h)
        else:
            self.car.set_pose(*self.start_pose)
        return (not polygon_hits_walls(self.car.corners(), self.walls)
                and min_dist_to_walls((self.car.x, self.car.y), self.walls) > 0.25)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for _ in range(500):
            if self.random_walls:
                self.walls = make_random_walls(self.rng, self.arena)
            if self._place_car():
                break
        self.steps = 0
        self.last_collided = False
        if self.renderer:
            self.renderer.trail.clear()
        obs = self._sense()
        return obs, self._info()
 
    def step(self, action):
        if isinstance(action, (int, np.integer)):
            throttle, steer = self.DISCRETE_ACTIONS[int(action)]
        else:
            throttle, steer = float(action[0]), float(action[1])

        self.last_steer = steer 
        self.last_throttle = throttle
 
        n_sub = max(1, math.ceil(self.dt / self.PHYSICS_DT - 1e-9))
        h = self.dt / n_sub
        collided = False
        for _ in range(n_sub):
            prev = self.car.get_state()
            self.car.dynamics(throttle, steer, h)
            if polygon_hits_walls(self.car.corners(), self.walls):
                self.car.set_state(prev)    # blijf voor de muur staan
                self.car.v = 0.0
                collided = True
                break
 
        self.steps += 1
        self.last_collided = collided
        obs = self._sense()
        reward = self.compute_reward(collided)
        terminated = collided and self.terminate_on_collision
        truncated = self.steps >= self.max_steps

        return obs, reward, terminated, truncated, self._info()
 
    def compute_reward(self, collided: bool) -> float:
        r = self.car.v * self.dt                      # vooruitgang
        if collided:
            r -= 1.0
        # straf om dichter dan ~15 cm bij een muur te komen
        min_d = self.last_dist.min() / self.cfg.sensor_max_range
        if min_d < 0.1:
            r -= 0.05 * (0.1 - min_d) * 10
        # beloon recht vooruit rijden licht
        r += 0.01 * self.last_dist[1] / self.cfg.sensor_max_range
        # minpunten voor bochten
        r -= 0.005 * abs(self.last_steer)
        #minpunten voor achteruit
        if self.last_throttle<0:
            r += 0.01 * self.last_throttle
        

        return r
    # ---- intern ------------------------------------------------------------
    def _sense(self):
        cfg = self.cfg
        origin = self.car.sensor_origin()
        dists, hits = [], []
        for a in cfg.sensor_angles_deg:
            ang = self.car.heading - math.radians(a)    # positief = rechts = met de klok mee
            d = cast_ray(origin, ang, self.walls, cfg.sensor_max_range)
            hits.append((origin[0] + math.cos(ang) * d, origin[1] + math.sin(ang) * d))
            if cfg.sensor_noise_std > 0:
                d = float(np.clip(d + self.rng.normal(0, cfg.sensor_noise_std), 0, cfg.sensor_max_range))
            dists.append(d)
        self.last_origin, self.last_hits = origin, hits
        self.last_dist = np.array(dists)
        return (self.last_dist / cfg.sensor_max_range).astype(np.float32)
 
    def _info(self):
        return {"distances_m": self.last_dist.copy(),
                "pose": (self.car.x, self.car.y, self.car.heading),
                "speed": self.car.v,
                "collided": self.last_collided,
                "steps": self.steps}
 
    # ---- weergave ----------------------------------------------------------
    def render(self, fps=20):
        """Teken de omgeving. fps=0 betekent zo snel mogelijk. Geeft False als het venster is gesloten."""
        if self.renderer is None:
            self.renderer = Renderer(self)
        return self.renderer.draw(fps)
 
    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None
 
 
# --------------------------------------------------------------------------- #
# Weergave met pygame
# --------------------------------------------------------------------------- #
class Renderer:
    PANEL_W = 250
 
    def __init__(self, env: CarEnv, px_per_m=180):
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.display.set_caption("Auto-simulatie")
        self.env = env
        w = env.walls
        margin = 0.1
        self.minx = min(w[:, 0].min(), w[:, 2].min()) - margin
        self.maxx = max(w[:, 0].max(), w[:, 2].max()) + margin
        self.miny = min(w[:, 1].min(), w[:, 3].min()) - margin
        self.maxy = max(w[:, 1].max(), w[:, 3].max()) + margin
        self.scale = px_per_m
        self.w = int((self.maxx - self.minx) * self.scale)
        self.h = int((self.maxy - self.miny) * self.scale)
        self.screen = pygame.display.set_mode((self.w + self.PANEL_W, self.h))
        self.font = pygame.font.SysFont("consolas,menlo,monospace", 16)
        self.big = pygame.font.SysFont("consolas,menlo,monospace", 22, bold=True)
        self.clock = pygame.time.Clock()
        self.trail = []
        self.show_trail = True
 
    def P(self, x, y):
        return (int((x - self.minx) * self.scale), int(self.h - (y - self.miny) * self.scale))
 
    def text(self, s, x, y, color=(220, 220, 220), font=None):
        self.screen.blit((font or self.font).render(s, True, color), (x, y))
 
    def draw(self, fps):
        pg, env, car, cfg = self.pg, self.env, self.env.car, self.env.cfg
        for _ in pg.event.get(pg.QUIT):
            env.window_closed = True
        s = self.screen
        s.fill((22, 24, 30))
 
        # raster elke 0.5 m
        gx = math.ceil(self.minx * 2) / 2
        while gx < self.maxx:
            pg.draw.line(s, (40, 43, 52), self.P(gx, self.miny), self.P(gx, self.maxy))
            gx += 0.5
        gy = math.ceil(self.miny * 2) / 2
        while gy < self.maxy:
            pg.draw.line(s, (40, 43, 52), self.P(self.minx, gy), self.P(self.maxx, gy))
            gy += 0.5
 
        # muren
        for x1, y1, x2, y2 in env.walls:
            pg.draw.line(s, (235, 235, 235), self.P(x1, y1), self.P(x2, y2), 4)
 
        # spoor
        self.trail.append(self.P(car.x, car.y))
        if len(self.trail) > 3000:
            self.trail = self.trail[-3000:]
        if self.show_trail and len(self.trail) > 1:
            pg.draw.lines(s, (60, 80, 120), False, self.trail, 2)
 
        # sensorstralen
        o = self.P(*env.last_origin)
        for d, hit in zip(env.last_dist, env.last_hits):
            frac = d / cfg.sensor_max_range
            color = (int(255 * (1 - frac)), int(255 * min(1, frac * 1.5)), 60)
            pg.draw.line(s, color, o, self.P(*hit), 2)
            pg.draw.circle(s, color, self.P(*hit), 5)
 
        # auto: body, wielen, voorkant
        corners = [self.P(*c) for c in car.corners()]
        pg.draw.polygon(s, (230, 70, 70) if env.last_collided else (70, 130, 230), corners)
        pg.draw.line(s, (255, 220, 60), corners[0], corners[1], 4)
        for f in (cfg.length * 0.32, -cfg.length * 0.32):
            for r in (-cfg.width / 2, cfg.width / 2):
                a = car.local_to_world(f + 0.03, r)
                b = car.local_to_world(f - 0.03, r)
                pg.draw.line(s, (15, 15, 15), self.P(*a), self.P(*b), 5)
        pg.draw.circle(s, (255, 255, 255), o, 3)
 
        # zijpaneel
        px = self.w + 12
        pg.draw.rect(s, (30, 32, 40), (self.w, 0, self.PANEL_W, self.h))
        self.text("SENSOREN", px, 10, font=self.big)
        for i, (name, d) in enumerate(zip(cfg.sensor_names, env.last_dist)):
            y = 46 + i * 44
            self.text(f"{name:8s} {d * 100:6.1f} cm", px, y)
            frac = d / cfg.sensor_max_range
            pg.draw.rect(s, (60, 60, 70), (px, y + 20, 200, 10))
            pg.draw.rect(s, (int(255 * (1 - frac)), int(255 * min(1, frac * 1.5)), 60),
                         (px, y + 20, int(200 * frac), 10))
        y = 46 + len(cfg.sensor_names) * 44 + 10
        self.text(f"snelheid {car.v:5.2f} m/s", px, y)
        self.text(f"hoek     {math.degrees(car.heading):6.1f} gr", px, y + 22)
        self.text(f"x, y   {car.x:5.2f}, {car.y:5.2f} m", px, y + 44)
        self.text(f"stap     {env.steps}", px, y + 66)
        if env.last_collided:
            self.text("BOTSING!", px, y + 100, (255, 90, 90), self.big)
        help_lines = ["W/S of omhoog/omlaag: gas", "A/D of links/rechts: sturen",
                      "R: reset   T: spoor", "ESC: stoppen"]
        for i, line in enumerate(help_lines):
            self.text(line, px, self.h - 100 + i * 22, (150, 150, 160))
 
        pg.display.flip()
        if fps and fps > 0:
            self.clock.tick(fps)
        return not env.window_closed
 
    def close(self):
        self.pg.quit()
 
 
# --------------------------------------------------------------------------- #
# Menselijke besturing
# --------------------------------------------------------------------------- #
def play_human():
    import pygame
    env = CarEnv(dt=1 / 60, terminate_on_collision=False, max_steps=10 ** 9)
    env.reset()
    env.render(fps=60)
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_r:
                    env.reset()
                elif e.key == pygame.K_t:
                    env.renderer.show_trail = not env.renderer.show_trail
        k = pygame.key.get_pressed()
        throttle = (k[pygame.K_w] or k[pygame.K_UP]) - (k[pygame.K_s] or k[pygame.K_DOWN])
        steer = (k[pygame.K_d] or k[pygame.K_RIGHT]) - (k[pygame.K_a] or k[pygame.K_LEFT])
        env.step([throttle, steer])
        if not env.render(fps=60):
            running = False
    env.close()
 
 
# --------------------------------------------------------------------------- #
# AI-besturing: voorbeeld-agent en loop
# --------------------------------------------------------------------------- #
class SimpleAgent:
    """Voorbeeld van de interface: een agent heeft act(obs) -> actie.
    Vervang dit later door je eigen model (bijv. een neuraal netwerk)."""
 
    def act(self, obs):
        left, front, right = obs
        if front < 0.2:                       # muur heel dicht voor je: naar achteren
            return [-1.0, 0.0]
        elif front < 0.5:                       # muur voor je: draai naar de ruimste kant
            return [0.0, 1.0 if right > left else -1.0]
        elif left < 0.2:
            return [0.0, 1.0]
        elif right < 0.2:
            return [0.0, -1.0]
        elif random.randint(1,100)<10:
            return [0.0,random.choice([-1.0, 1.0])]
        return [1.0, 0.0]
 
 
def run_agent(agent, episodes=5, render=True, fps=20, **env_kwargs):
    env = CarEnv(**env_kwargs)
    for ep in range(episodes):
        obs, info = env.reset()
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs))
            total += reward
            done = terminated or truncated
            if render and not env.render(fps=fps):
                env.close()
                return
        print(f"episode {ep + 1}: beloning {total:.2f}, stappen {info['steps']}")
    env.close()
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        from agent import PytorchAgent          # <-- hier
        agent = PytorchAgent("models/car_agent_ep0204_r5.31.pt", epsilon=0.0)
        run_agent(agent, episodes=5, max_steps=2000, fps=240, random_walls=True)
    else:
        play_human()
 