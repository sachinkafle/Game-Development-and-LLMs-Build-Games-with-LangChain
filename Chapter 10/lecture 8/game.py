# pip install --upgrade openai pygame pydantic python-dotenv

import os, sys, json, time, math, queue, random, threading
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any

import pygame
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv

load_dotenv()

# ---- OpenAI client (optional at runtime; fallback AI always works) ------------
USE_OPENAI = True
try:
    from openai import OpenAI
except Exception:
    USE_OPENAI = False

OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
API_KEY = os.environ.get("OPENAI_API_KEY")
client = None
if USE_OPENAI and API_KEY:
    try:
        client = OpenAI(api_key=API_KEY)
    except Exception:
        USE_OPENAI = False
else:
    USE_OPENAI = False

# ---- Game constants -----------------------------------------------------------
WIDTH, HEIGHT = 900, 600
FPS = 60
TILE = 30
WORLD_W, WORLD_H = WIDTH // TILE, HEIGHT // TILE

PLAYER_COLOR = (60, 170, 255)
NPC_COLOR = (255, 120, 80)
WALL_COLOR = (50, 50, 60)
FLOOR_COLOR = (18, 18, 22)
TEXT_COLOR = (230, 230, 240)
HUD_BG = (0, 0, 0, 150)

NPC_TICK_S = 0.20  # NPC acts every 200 ms (fixed cadence)

# ---- Structured outputs -------------------------------------------------------

# lecture 2 ###############################################################################
class NPCAction(BaseModel):
    action: str = Field(description="One of: move, wait, speak, pursue, flee.")
    dx: int = Field(0, description="-1, 0, or 1")
    dy: int = Field(0, description="-1, 0, or 1")
    say: str = Field("", description="If 'speak', text (<=60 chars).")
    note: str = Field("", description="Short rationale (<15 words).")

################################################################################################

class Quest(BaseModel):
    title: str
    objective: str
    reward_hint: str
    hint: str

# # ---- Basic types --------------------------------------------------------------
@dataclass
class Entity:
    x: int
    y: int
    color: Tuple[int, int, int]
    name: str = "entity"
    def pos(self) -> Tuple[int, int]:
        return (self.x, self.y)

@dataclass
class QuestProgress:
    label: str = "Collect orbs"
    goal: int = 0
    count: int = 0
    done: bool = False

# ---- World helpers ------------------------------------------------------------
def generate_walls(seed=7, density=0.10):
    random.seed(seed)
    walls = set()
    for gx in range(WORLD_W):
        for gy in range(WORLD_H):
            if gx in (0, WORLD_W-1) or gy in (0, WORLD_H-1):
                walls.add((gx, gy))
            elif random.random() < density:
                walls.add((gx, gy))
    cx, cy = WORLD_W // 2, WORLD_H // 2
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            walls.discard((cx + dx, cy + dy))
    return walls

def clamp_to_walkable(x, y, walls):
    x = max(1, min(WORLD_W-2, x))
    y = max(1, min(WORLD_H-2, y))
    if (x, y) in walls:
        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]:
            if (x+dx, y+dy) not in walls:
                return (x+dx, y+dy)
    return (x, y)

def dist(a: Tuple[int,int], b: Tuple[int,int]) -> float:
    return math.hypot(a[0]-b[0], a[1]-b[1])

# # ---- Agent thread (model calls only; runs slow, non-blocking) -----------------

### lecture 3 ############################################################
# worker: LLM 

# stack: LIFO 

# stack: 1,2,3,4 
# 4, 3, 2, 1
# # queue : FIFO 

# 1,2,3,4

# queue: 1, 2, 3, 4
class AgentThread(threading.Thread):
    daemon = True
    def __init__(self, in_q: "queue.Queue[Dict[str, Any]]",
                 out_action_q: "queue.Queue[NPCAction]",
                 out_quest_q: "queue.Queue[Quest]"):
        super().__init__()
        self.in_q = in_q
        self.action_q = out_action_q
        self.quest_q = out_quest_q
        self._stop = threading.Event()

    def stop(self): self._stop.set()

    def run(self):
        while not self._stop.is_set():
            try:
                msg = self.in_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if msg["type"] == "state":
                    action = self.call_agent_for_action(msg["payload"])
                    if action:
                        self.action_q.put(action)
                elif msg["type"] == "new_quest":
                    q = self.call_agent_for_quest(msg["payload"])
                    if q:
                        self.quest_q.put(q)
            except Exception:
                # Never crash thread; just ignore this tick
                pass

##################################################################################


###########lecture 4 #############################################################

    def call_agent_for_action(self, payload: Dict[str, Any]) -> Optional[NPCAction]:
        if not USE_OPENAI or client is None:
            return None
        npc_schema = NPCAction.model_json_schema()
        try:
            resp = client.chat.completions.create(
                model=OPENAI_MODEL, 
                timeout=8,  # hard timeout for poor networks
                messages=[
                    {"role": "system", "content":
                     "You are a cautious NPC in a tile game.\n"
                     "- Stay within bounds; avoid walls and the player's tile.\n"
                     "- One step per turn: dx,dy in {-1,0,1}.\n"
                     "- Choose from: move, wait, speak, pursue, flee.\n"
                     "- Keep 'speak'<=60 chars, 'note'<=15 words."},
                    {"role": "user", "content":
                     f"State JSON:\n{json.dumps(payload)}\nReturn one NPCAction object."}
                ],
                temperature=0.3,
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "NPCAction", "schema": npc_schema, "strict": True}}
            )
            data = json.loads(resp.choices[0].message.content)
            return NPCAction(**data)
        except Exception:
            # Any failure -> let local AI handle that tick
            return None

            

    def call_agent_for_quest(self, payload: Dict[str, Any]) -> Optional[Quest]:
        if not USE_OPENAI or client is None:
            return Quest(title="Backup: Collect 4 Orbs",
                         objective="Gather 4 glowing orbs scattered in the arena.",
                         reward_hint="Completing restores +2 HP.",
                         hint="Orbs often spawn near walls.")
        quest_schema = Quest.model_json_schema()
        try:
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                timeout=12,
                messages=[
                    {"role": "system", "content":
                     "You design short quests for a tiny top-down arcade. Be concise."},
                    {"role": "user", "content":
                     f"World summary: {json.dumps(payload)}\nReturn one Quest object."}
                ],
                temperature=0.8,
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "Quest", "schema": quest_schema, "strict": True}}
            )
            return Quest(**json.loads(resp.choices[0].message.content))
        except Exception:
            return None

####################################################################################################

# ---- Game Loop --------------------------------------------------------------------
class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Agentic Pygame + OpenAI NPC (stable)")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)
        self.big = pygame.font.SysFont("consolas", 24)
        self.small = pygame.font.SysFont("consolas", 14)

        self.walls = generate_walls(seed=random.randint(0,9999), density=0.10)
        cx, cy = WORLD_W // 2, WORLD_H // 2
        self.player = Entity(cx-2, cy, PLAYER_COLOR, name="You")
        self.npc = Entity(cx+2, cy, NPC_COLOR, name="NPC")
        self.player_hp, self.npc_hp = 5, 5

        self.orbs = set(); self.spawn_orbs(6)
        self.info_banner = "Move: Arrows/WASD | Q:new quest | R:respawn orbs | Esc:quit"
        self.npc_last_speech = ""; self.npc_last_note = ""

        self.current_quest: Optional[Quest] = None
        self.qprogress: Optional[QuestProgress] = None

        # Model thread & queues

        # todo: ######################## lecture 1 ######################
        self.to_agent: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.from_action: "queue.Queue[NPCAction]" = queue.Queue()
        self.from_quest: "queue.Queue[Quest]" = queue.Queue()

        #############################################################

        #### lecture 3 ######################################################################
        self.agent = AgentThread(self.to_agent, self.from_action, self.from_quest)
        self.agent.start()
    
        ########################################################################################

        # Fixed NPC tick
        self._npc_timer = 0.0
        self._last_state_sent = 0.0
        self._state_interval = 0.4  # reduce spam

        # To reduce “ping-pong”, remember last move
        self._npc_last_step = (0, 0)

    # -- world helpers
    def spawn_orbs(self, n=3):
        while len(self.orbs) < n:
            x = random.randint(1, WORLD_W-2); y = random.randint(1, WORLD_H-2)
            if (x, y) not in self.walls and (x, y) not in (self.player.pos(), self.npc.pos()):
                self.orbs.add((x, y))

    def collect_orb(self, e: Entity) -> bool:
        if e.pos() in self.orbs:
            self.orbs.remove(e.pos()); return True
        return False

    # -- input
    def handle_input(self):
        keys = pygame.key.get_pressed()
        dx = dy = 0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]: dx -= 1
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]: dx += 1
        if keys[pygame.K_UP] or keys[pygame.K_w]: dy -= 1
        if keys[pygame.K_DOWN] or keys[pygame.K_s]: dy += 1

        if dx or dy:
            nx, ny = self.player.x + dx, self.player.y + dy
            # prevent stepping into walls or onto NPC tile (anti-stick)
            if (nx, ny) not in self.walls and (nx, ny) != self.npc.pos():
                self.player.x, self.player.y = clamp_to_walkable(nx, ny, self.walls)
                if self.collect_orb(self.player):
                    self.player_hp = min(10, self.player_hp + 1)
                    if self.qprogress and not self.qprogress.done:
                        self.qprogress.count += 1
                        if self.qprogress.count >= self.qprogress.goal:
                            self.qprogress.done = True
                            self.player_hp = min(10, self.player_hp + 2)
                            self.info_banner = "Quest complete! +2 HP."
                        else:
                            self.info_banner = "Orb collected! +1 HP."



#### lecture 6 ##########################################################################

    # -- agent cadence & state pushing
    def maybe_send_state(self, now: float):
        if now - self._last_state_sent < self._state_interval:
            return
        self._last_state_sent = now
        summary = {
            "player": {"x": self.player.x, "y": self.player.y, "hp": self.player_hp},
            "npc": {"x": self.npc.x, "y": self.npc.y, "hp": self.npc_hp},
            "world": {"w": WORLD_W, "h": WORLD_H, "orbs": len(self.orbs)},
            "distance": round(dist(self.player.pos(), self.npc.pos()), 2)
        }
        self.to_agent.put({"type": "state", "payload": summary}) # put: queue : inserting

    def request_new_quest(self):
        self.to_agent.put({"type": "new_quest",
                           "payload": {"player_hp": self.player_hp, "npc_hp": self.npc_hp, "orbs": len(self.orbs)}})
        self.qprogress = QuestProgress(label="Collect orbs", goal=random.randint(3,5), count=0, done=False)

  
################################################################################################################################

    # -- NPC control
    def apply_npc_action(self, act: NPCAction):
        self.npc_last_note = act.note
        dx, dy = max(-1,min(1,act.dx)), max(-1,min(1,act.dy))
        if act.action in ("move","pursue","flee"):
            nx, ny = self.npc.x + dx, self.npc.y + dy
            # don’t walk into walls or onto player (anti-stick)
            if (nx, ny) not in self.walls and (nx, ny) != self.player.pos():
                self.npc.x, self.npc.y = clamp_to_walkable(nx, ny, self.walls)
                self._npc_last_step = (dx, dy)
                if self.collect_orb(self.npc):
                    self.npc_hp = min(10, self.npc_hp + 1)
                    self.info_banner = "NPC collected an orb."
        elif act.action == "speak":
            self.npc_last_speech = act.say[:60]


#### lecture 7 ##############################################################
    
    def local_ai_step(self):
        # random AI : fallbacks 
        # Pursue if healthy; flee if weak; patrol if far.
        px, py = self.player.pos(); nx, ny = self.npc.pos() # 1. one player: user, 2. NPC: AI player
        d = dist((px,py),(nx,ny))
        pursue = (self.npc_hp >= max(2, self.player_hp)) and d < 10
        flee = (self.npc_hp <= 2) and d < 8
        target = (px, py) if pursue else (nx - (px - nx), ny - (py - ny)) if flee else (nx + random.randint(-5,5), ny + random.randint(-5,5))

        # Candidate steps, avoid backtracking when possible
        candidates = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1),(0,0)]
        if self._npc_last_step != (0,0) and (-self._npc_last_step[0], -self._npc_last_step[1]) in candidates:
            candidates.remove((-self._npc_last_step[0], -self._npc_last_step[1]))
        # Sort by distance to target (asc for pursue, desc for flee), patrol tries to reduce distance to pseudo target
        rev = flee
        candidates.sort(key=lambda dxy: dist((nx + dxy[0], ny + dxy[1]), target), reverse=rev)
        for dx, dy in candidates:
            cx, cy = nx + dx, ny + dy
            if (cx, cy) not in self.walls and (cx, cy) != self.player.pos() and 1 <= cx < WORLD_W-1 and 1 <= cy < WORLD_H-1:
                self.apply_npc_action(NPCAction(action="move", dx=dx, dy=dy, say="", note="fallback"))
                return
        # If stuck, wait
        self._npc_last_step = (0,0)


##################################################################################################

# dt : frame delta 
# dt = clock.tick(FPS) / 1000
    def npc_fixed_tick(self, dt: float):
            self._npc_timer += dt
            if self._npc_timer < NPC_TICK_S:
                return
            self._npc_timer -= NPC_TICK_S

            # 1) Prefer a model action if available this tick
            try:
                act = self.from_action.get_nowait()
            except queue.Empty:
                act = None

            if act:
                # Validate it won't cause overlap or wall bump
                nx, ny = self.npc.x + int(max(-1,min(1,act.dx))), self.npc.y + int(max(-1,min(1,act.dy)))
                if (nx, ny) in self.walls or (nx, ny) == self.player.pos():
                    self.local_ai_step()
                else:
                    self.apply_npc_action(act)
            else:
                # 2) No model action -> local AI
                self.local_ai_step()

###### lecture 8 ############################################

 


###########################################################################################################
    # -- update & collisions
    def resolve_collision(self):
        if self.player.pos() == self.npc.pos():
            # knock both back away from each other to avoid sticking
            px, py = self.player.pos(); nx, ny = self.npc.pos()
            dx = 1 if px <= WORLD_W//2 else -1
            dy = 1 if py <= WORLD_H//2 else -1
            # try to push player
            pnx, pny = clamp_to_walkable(self.player.x + dx, self.player.y + dy, self.walls)
            if (pnx, pny) != self.npc.pos() and (pnx, pny) not in self.walls:
                self.player.x, self.player.y = pnx, pny
            # push npc opposite
            nnx, nny = clamp_to_walkable(self.npc.x - dx, self.npc.y - dy, self.walls)
            if (nnx, nny) != self.player.pos() and (nnx, nny) not in self.walls:
                self.npc.x, self.npc.y = nnx, nny
            self.player_hp = max(0, self.player_hp - 1)
            self.npc_hp = max(0, self.npc_hp - 1)
            self.info_banner = "Bump! Both lose 1 HP."

    def update(self, dt: float):
        now = time.time()
        self.handle_input()

        # lecture 8 #############################################################
        
        self.npc_fixed_tick(dt) # ai step
        self.maybe_send_state(now) # sending state so that LLM return action NPCAction
        self.resolve_collision()
        if not self.orbs: self.spawn_orbs(6)

        # integrate new quest if any
        try:
            q = self.from_quest.get_nowait()
            if q: self.current_quest = q; self.info_banner = f"New quest: {q.title}"
        except queue.Empty:
            pass
        


    # -- drawing
    def draw_hp_bar(self, x, y, hp, color):
        w = TILE-2; pct = max(0, min(1, hp/10))
        bg = pygame.Rect(x*TILE, y*TILE-6, w, 4)
        fg = pygame.Rect(x*TILE, y*TILE-6, int(w*pct), 4)
        pygame.draw.rect(self.screen, (40,40,50), bg)
        pygame.draw.rect(self.screen, color, fg)

    def draw_speech(self, x, y, text):
        if not text: return
        bubble = self.small.render(text, True, (10,10,10), (240,240,240))
        rect = bubble.get_rect(); rect.topleft = (x*TILE-2, y*TILE-20)
        self.screen.blit(bubble, rect)

    def draw_grid(self):
        self.screen.fill(FLOOR_COLOR)
        for x in range(WORLD_W):
            for y in range(WORLD_H):
                if (x, y) in self.walls:
                    pygame.draw.rect(self.screen, WALL_COLOR, pygame.Rect(x*TILE, y*TILE, TILE-1, TILE-1))
        for (ox, oy) in self.orbs:
            pygame.draw.ellipse(self.screen, (240, 220, 80), pygame.Rect(ox*TILE+8, oy*TILE+8, TILE-16, TILE-16))
        pygame.draw.rect(self.screen, PLAYER_COLOR, pygame.Rect(self.player.x*TILE, self.player.y*TILE, TILE-2, TILE-2))
        pygame.draw.rect(self.screen, NPC_COLOR, pygame.Rect(self.npc.x*TILE, self.npc.y*TILE, TILE-2, TILE-2))
        self.draw_hp_bar(self.player.x, self.player.y, self.player_hp, (80,200,255))
        self.draw_hp_bar(self.npc.x, self.npc.y, self.npc_hp, (255,150,120))
        self.draw_speech(self.npc.x, self.npc.y, self.npc_last_speech)

    def draw_hud(self):
        hud = pygame.Surface((WIDTH, 110), pygame.SRCALPHA); hud.fill(HUD_BG); self.screen.blit(hud,(0,0))
        lines = [
            self.info_banner,
            f"Player HP: {self.player_hp}   NPC HP: {self.npc_hp}   Orbs: {len(self.orbs)}",
            f"NPC note: {self.npc_last_note}",
            f"NPC says: {self.npc_last_speech}",
            "Controls: Arrows/WASD | Q: new quest | R: respawn orbs | Esc: quit",
        ]
        y=6
        for ln in lines:
            self.screen.blit(self.font.render(ln, True, TEXT_COLOR),(10,y)); y+=20

        if self.current_quest:
            block = pygame.Surface((WIDTH, 120), pygame.SRCALPHA); block.fill((0,0,0,120))
            self.screen.blit(block,(0,HEIGHT-120))
            self.screen.blit(self.big.render(f"Quest: {self.current_quest.title}", True, (255,240,180)), (10, HEIGHT-118+6))
            self.screen.blit(self.font.render(f"Objective: {self.current_quest.objective}", True, TEXT_COLOR), (10, HEIGHT-118+40))
            self.screen.blit(self.font.render(f"Reward hint: {self.current_quest.reward_hint}", True, TEXT_COLOR), (10, HEIGHT-118+62))
            self.screen.blit(self.font.render(f"Hint: {self.current_quest.hint}", True, (200,220,255)), (10, HEIGHT-118+84))
            if self.qprogress:
                done = " ✓" if self.qprogress.done else ""
                self.screen.blit(self.font.render(f"Progress: {self.qprogress.count}/{self.qprogress.goal}{done}", True,
                                                  (180,255,180) if self.qprogress.done else (255,255,200)),
                                 (WIDTH-250, HEIGHT-118+40))

    def run(self):
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT: running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE: running = False
                    elif event.key == pygame.K_q:
                        self.request_new_quest(); self.info_banner = "Requesting a new quest..."
                    elif event.key == pygame.K_r:
                        self.orbs.clear(); self.spawn_orbs(6); self.info_banner = "Respawned orbs."
            self.update(dt)
            self.draw_grid(); self.draw_hud(); pygame.display.flip()

        try: self.agent.stop()
        except Exception: pass
        pygame.quit()

if __name__ == "__main__":
    Game().run()
