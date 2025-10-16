
# Install:
#   pip install --upgrade pygame pydantic python-dotenv langchain langchain-openai langchain-community faiss-cpu
#
# .env:
#   OPENAI_API_KEY=sk-...
#   OPENAI_MODEL=gpt-4o-mini

import os, sys, json, time, math, queue, random, threading, heapq
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List, Set

import pygame
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv

# ---------- Env ----------
load_dotenv()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    print("ERROR: Please set OPENAI_API_KEY in a .env file.")
    sys.exit(1)

# ---------- LangChain (LLM, Tools, RAG) ----------
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LLM (tool-calling capable)
LLM = ChatOpenAI(model=OPENAI_MODEL, temperature=0.2, api_key=OPENAI_API_KEY)



##### lecture 1 ###########################################################

# # --- RAG: seed a tiny knowledge base (FAISS VECTOR STORE) ---
# RAW_DOCS = [
#     "Tactic: If NPC HP <= 2 and player distance < 4, FLEE diagonally to open space before healing.",
#     "Tactic: When low HP and orbs exist, prioritize FORAGE_NEAREST_ORB using pathfinding rather than chasing the player.",
#     "Tip: Patrol is useful when player is far (>10 tiles); pick a corner or edge lane and loop.",
#     "Tip: Do not step onto the player's tile; avoid walls; prefer diagonal detours to reduce collisions.",
#     "Quest design: short and verifiable goals (collect N orbs, reach waypoint, patrol loop). Reward: +2 HP or speed buff.",
#     "Intercept: If healthier (NPC HP >= player HP) and within 6 tiles, PURSUE via intercept, not tailing exact position.",
#     "Safe tiles are those with 5+ free neighbors in Moore neighborhood; flee toward such tiles.",
# ]
# _splitter = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=32)
# _docs = _splitter.create_documents(RAW_DOCS)
# _embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
# VECTORSTORE: FAISS = FAISS.from_documents(_docs, _embeddings)  # <-- FAISS VECTOR STORE CREATED
# RETRIEVER = VECTORSTORE.as_retriever(search_kwargs={"k": 4})   # <-- RETRIEVER USED BY TOOLS & QUESTS




#######################################################################


# ---------- Game constants ----------
WIDTH, HEIGHT = 900, 600
FPS = 60
TILE = 30
WORLD_W, WORLD_H = WIDTH // TILE, HEIGHT // TILE

PLAYER_COLOR = (60, 170, 255)
NPC_COLOR    = (255, 120, 80)
WALL_COLOR   = (50, 50, 60)
FLOOR_COLOR  = (18, 18, 22)
TEXT_COLOR   = (230, 230, 240)
HUD_BG       = (0, 0, 0, 150)

NPC_TICK_S = 0.25  # agent decides every 250ms

# ---------- Schemas ----------
class NPCAction(BaseModel):
    action: str = Field(description="move|wait|speak|pursue|flee|forage|patrol")
    dx: int = Field(0, description="-1,0,1 immediate step suggestion")
    dy: int = Field(0, description="-1,0,1 immediate step suggestion")
    say: str = Field("", description="Short speech (<60 chars) if 'speak'.")
    note: str = Field("", description="Short rationale (<15 words).")
    # optional target for tools
    target: Tuple[int,int] | None = None

class Quest(BaseModel):
    title: str
    objective: str
    reward_hint: str
    hint: str

@dataclass
class Entity:
    x: int
    y: int
    color: Tuple[int, int, int]
    name: str = "entity"
    def pos(self) -> Tuple[int,int]:
        return (self.x, self.y)

@dataclass
class QuestProgress:
    label: str = "Collect orbs"
    goal: int = 0
    count: int = 0
    done: bool = False

# ---------- World helpers ----------
def generate_walls(seed=7, density=0.10) -> Set[Tuple[int,int]]:
    random.seed(seed)
    walls = set()
    for gx in range(WORLD_W):
        for gy in range(WORLD_H):
            if gx in (0, WORLD_W-1) or gy in (0, WORLD_H-1):
                walls.add((gx, gy))
            elif random.random() < density:
                walls.add((gx, gy))
    cx, cy = WORLD_W//2, WORLD_H//2
    for dx in range(-3,4):
        for dy in range(-3,4):
            walls.discard((cx+dx, cy+dy))
    return walls

def clamp_to_walkable(x, y, walls):
    x = max(1, min(WORLD_W-2, x))
    y = max(1, min(WORLD_H-2, y))
    if (x, y) in walls:
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]:
            if (x+dx,y+dy) not in walls:
                return (x+dx,y+dy)
    return (x, y)

def dist(a,b): return math.hypot(a[0]-b[0], a[1]-b[1])

################### lecture 2 #######################################################

# ---------- A* pathfinding ----------
def a_star(start, goal, walls: Set[Tuple[int,int]]):
    sx,sy = start; gx,gy = goal
    if (gx,gy) in walls: return []
    def h(p): return abs(p[0]-gx) + abs(p[1]-gy)
    openh = []
    heapq.heappush(openh,(h(start),0,start,None))
    came, g = {}, {start:0}
    dirs = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]
    while openh:
        _, cost, cur, par = heapq.heappop(openh)
        if cur in came: continue
        came[cur]=par
        if cur==goal: break
        for dx,dy in dirs:
            nx,ny = cur[0]+dx, cur[1]+dy
            if not (1 <= nx < WORLD_W-1 and 1 <= ny < WORLD_H-1): continue
            if (nx,ny) in walls: continue
            ng = cost+1
            if (nx,ny) not in g or ng < g[(nx,ny)]:
                g[(nx,ny)] = ng
                heapq.heappush(openh,(ng+h((nx,ny)),ng,(nx,ny),cur))
    if goal not in came: return []
    path=[goal]; cur=goal
    while cur!=start:
        cur=came[cur]; path.append(cur)
    path.reverse()
    return path



############################################################################

def nearest_orb(orbs: Set[Tuple[int,int]], pos: Tuple[int,int]) -> Optional[Tuple[int,int]]:
    if not orbs: return None
    return min(orbs, key=lambda o: dist(o, pos))

def safe_score(tile: Tuple[int,int], walls: Set[Tuple[int,int]]) -> int:
    x,y = tile
    nbrs = [(x+dx,y+dy) for dx in (-1,0,1) for dy in (-1,0,1) if not (dx==0 and dy==0)]
    return sum(1 for n in nbrs if 1<=n[0]<WORLD_W-1 and 1<=n[1]<WORLD_H-1 and n not in walls)

def safest_tile_around(pos: Tuple[int,int], walls: Set[Tuple[int,int]], radius: int = 6) -> Tuple[int,int]:
    x0,y0 = pos
    best = (pos, -1)
    for x in range(max(1,x0-radius), min(WORLD_W-1,x0+radius+1)):
        for y in range(max(1,y0-radius), min(WORLD_H-1,y0+radius+1)):
            if (x,y) in walls: continue
            s = safe_score((x,y), walls)
            if s > best[1]:
                best = ((x,y), s)
    return best[0]

# ---------- LangChain Tools ----------


###################### lecture 3 ####################################################

# @tool
# def retrieve_lore(question: str) -> str:
#     """Retrieve strategy/tactics from the FAISS vector store (RAG)."""
#     docs = RETRIEVER.get_relevant_documents(question)
#     return "\n".join([d.page_content.strip() for d in docs])

# class PathArgs(BaseModel):
#     start_x: int; start_y: int
#     goal_x: int; goal_y: int
#     walls: List[Tuple[int,int]]

# @tool(args_schema=PathArgs)
# def pathfind_to(start_x: int, start_y: int, goal_x: int, goal_y: int, walls: List[Tuple[int,int]]) -> str:
#     """Compute path from start to goal avoiding walls. Returns JSON: {"path":[[x,y],...]}."""
#     ws = set(map(tuple, walls))
#     path = a_star((start_x,start_y), (goal_x,goal_y), ws)
#     return json.dumps({"path": path})

# class ScanArgs(BaseModel):
#     player_x: int; player_y: int
#     npc_x: int; npc_y: int
#     orbs: List[Tuple[int,int]]

# @tool(args_schema=ScanArgs)
# def scan_world(player_x: int, player_y: int, npc_x: int, npc_y: int, orbs: List[Tuple[int,int]]) -> str:
#     """Return JSON with distances and nearest orb to guide tactics."""
#     import math as _m
#     def _dist(a,b): return _m.hypot(a[0]-b[0], a[1]-b[1])
#     px,py=(player_x,player_y); nx,ny=(npc_x,npc_y)
#     nearest = None
#     if orbs:
#         nearest = min(orbs, key=lambda o: _dist(o,(nx,ny)))
#     return json.dumps({
#         "distance_to_player": _dist((px,py),(nx,ny)),
#         "nearest_orb": nearest
#     })

# TOOLS = [retrieve_lore, pathfind_to, scan_world]
# LLM_TOOLS = LLM.bind_tools(TOOLS)


############################################################################################################


####################### lecture 4 #######################################

# ---------- LangChain-driven agent step ----------
# AGENT_SYSTEM = (
#     "You control an NPC in a 2D grid arena (top-down, tile-based).\n"
#     "TOOLS available: retrieve_lore(question), scan_world(player_x,player_y,npc_x,npc_y,orbs), "
#     "pathfind_to(start_x,start_y,goal_x,goal_y,walls).\n"
#     "Use retrieve_lore to recall tactics, scan_world to understand environment, "
#     "and pathfind_to for safe movement to a goal.\n"
#     "VALID final JSON format (return at end):\n"
#     '{"action":"move|wait|speak|pursue|flee|forage|patrol","dx":-1|0|1,"dy":-1|0|1,"say":"","note":"","target":[x,y]|null}\n'
#     "HARD RULES: stay in bounds, avoid walls, NEVER step on the player's tile. "
#     "Prefer: FLEE when low HP and close; FORAGE when low HP and orbs exist; "
#     "PATROL when far and healthy; PURSUE only if healthier and within 6.\n"
# )

# def langchain_npc_decide(state: Dict[str,Any], walls: Set[Tuple[int,int]], orbs: Set[Tuple[int,int]]) -> Optional[NPCAction]:
#     """
#     Tool-calling loop (up to 3 calls) then final action.
#     This **actively uses FAISS** via retrieve_lore, and includes scan_world + pathfind_to.
#     """
#     messages = [SystemMessage(content=AGENT_SYSTEM)]
#     obs = {
#         "player": state["player"], "npc": state["npc"],
#         "orbs_count": state["world"]["orbs"], "distance": state["distance"],
#         "bounds": {"w": state["world"]["width"], "h": state["world"]["height"]},
#         "hint": "Consider tactics; use tools; return final JSON."
#     }
#     messages.append(HumanMessage(content=(
#         f"Observation:\n{json.dumps(obs)}\n"
#         f"Orbs: {list(orbs)}\n"
#         f"Walls count: {len(walls)}\n"
#         "Call tools first if helpful, then return FINAL JSON."
#     )))

#     # up to 3 tool calls (retrieve -> scan -> pathfind)
#     for _ in range(3):
#         ai = LLM_TOOLS.invoke(messages)
#         messages.append(ai)
#         if not getattr(ai, "tool_calls", None):
#             # model decided to answer directly
#             try:
#                 return NPCAction(**json.loads(ai.content))
#             except Exception:
#                 return None
#         for call in ai.tool_calls:
#             name = call["name"]; args = call["args"]
#             if name == "retrieve_lore":
#                 res = retrieve_lore.invoke(args)  # <-- FAISS RETRIEVAL USED HERE
#                 messages.append(ToolMessage(tool_call_id=call["id"], name=name, content=res))
#             elif name == "scan_world":
#                 args = {**args, "orbs": list(map(list, orbs))}
#                 res = scan_world.invoke(args)
#                 messages.append(ToolMessage(tool_call_id=call["id"], name=name, content=res))
#             elif name == "pathfind_to":
#                 args = {**args, "walls": list(map(list, walls))}
#                 res = pathfind_to.invoke(args)
#                 messages.append(ToolMessage(tool_call_id=call["id"], name=name, content=res))

#     # Force final
#     ai_final = LLM_TOOLS.invoke(messages)
#     try:
#         return NPCAction(**json.loads(ai_final.content))
#     except Exception:
#         return None


#####################################################################################################


# ---------- Agent thread ----------
class AgentThread(threading.Thread):
    daemon = True
    def __init__(self, in_q: "queue.Queue[Dict[str, Any]]",
                 out_action_q: "queue.Queue[NPCAction]",
                 out_quest_q: "queue.Queue[Quest]"):
        super().__init__()
        self.in_q = in_q; self.aq = out_action_q; self.qq = out_quest_q
        self._stop = threading.Event()

    def stop(self): self._stop.set()

    ### lecture 5 #################################################################################

    # def run(self):
    #     while not self._stop.is_set():
    #         try:
    #             msg = self.in_q.get(timeout=0.1)
    #         except queue.Empty:
    #             continue
    #         if msg["type"] == "state":
    #             state = msg["payload"]
    #             walls = set(map(tuple, msg["walls"]))
    #             orbs = set(map(tuple, msg["orbs"]))
    #             try:
    #                 act = langchain_npc_decide(state, walls, orbs)
    #                 if act: self.aq.put(act)
    #             except Exception:
    #                 pass
    #         elif msg["type"] == "new_quest":
    #             try:
    #                 quest = self.generate_quest_with_rag(msg["payload"])
    #                 self.qq.put(quest)
    #             except Exception:
    #                 self.qq.put(Quest(
    #                     title="Backup: Collect 4 Orbs",
    #                     objective="Gather 4 orbs quickly.",
    #                     reward_hint="+2 HP on completion.",
    #                     hint="Edges often have open lanes."
    #                 ))

    # def generate_quest_with_rag(self, payload: Dict[str,Any]) -> Quest:
    #     """Use FAISS retrieval + LLM to craft a concise quest grounded in tips."""
    #     ctx = RETRIEVER.get_relevant_documents("short quest with clear objective and useful hint")
    #     tips = "\n".join([d.page_content for d in ctx])
    #     prompt = (
    #         "Create a compact quest JSON with keys: title, objective, reward_hint, hint. "
    #         "Use these world stats and the retrieved tips.\n"
    #         f"World: {json.dumps(payload)}\nTips:\n{tips}\nReturn ONLY JSON."
    #     )
    #     resp = ChatOpenAI(model=OPENAI_MODEL, temperature=0.5, api_key=OPENAI_API_KEY).invoke(prompt)
    #     try:
    #         data = json.loads(resp.content)
    #         return Quest(**data)
    #     except Exception:
    #         return Quest(title="Mini Hunt", objective="Collect 3 orbs near the center.",
    #                      reward_hint="+2 HP", hint="Skirt walls; diagonal moves help.")



    ###################################################################################################

# ---------- Game ----------
class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Pygame + LangChain Agent (FAISS RAG + Tools)")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)
        self.big  = pygame.font.SysFont("consolas", 24)
        self.small= pygame.font.SysFont("consolas", 14)

        self.walls = generate_walls(seed=random.randint(0,9999), density=0.10)
        cx, cy = WORLD_W//2, WORLD_H//2
        self.player = Entity(cx-2, cy, PLAYER_COLOR, "You")
        self.npc    = Entity(cx+2, cy, NPC_COLOR, "NPC")
        self.player_hp, self.npc_hp = 5, 5

        self.orbs = set(); self.spawn_orbs(6)
        self.info_banner = "Move: Arrows/WASD | Q:new quest | R:respawn orbs | Esc:quit"
        self.npc_last_speech = ""; self.npc_last_note = ""
        self.current_quest: Optional[Quest] = None
        self.qprogress: Optional[QuestProgress] = None

        # agent comms
        self.to_agent: "queue.Queue[Dict[str,Any]]" = queue.Queue()
        self.from_action: "queue.Queue[NPCAction]" = queue.Queue()
        self.from_quest: "queue.Queue[Quest]" = queue.Queue()
        self.agent = AgentThread(self.to_agent, self.from_action, self.from_quest)
        self.agent.start()

        self._npc_timer = 0.0
        self._last_state_sent = 0.0
        self._state_interval = 0.5
        self._npc_last_step = (0,0)

    # ----- helpers -----
    def spawn_orbs(self, n=3):
        while len(self.orbs) < n:
            x=random.randint(1,WORLD_W-2); y=random.randint(1,WORLD_H-2)
            if (x,y) not in self.walls and (x,y) not in (self.player.pos(), self.npc.pos()):
                self.orbs.add((x,y))

    def collect_orb(self, e: Entity) -> bool:
        if e.pos() in self.orbs:
            self.orbs.remove(e.pos()); return True
        return False

    # ----- input -----
    def handle_input(self):
        keys = pygame.key.get_pressed()
        dx=dy=0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]: dx -= 1
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]: dx += 1
        if keys[pygame.K_UP] or keys[pygame.K_w]: dy -= 1
        if keys[pygame.K_DOWN] or keys[pygame.K_s]: dy += 1
        if dx or dy:
            nx, ny = self.player.x + dx, self.player.y + dy
            # anti-stick: block stepping onto NPC tile
            if (nx,ny) not in self.walls and (nx,ny) != self.npc.pos():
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

    # ----- agent state push -----
    def maybe_send_state(self, now: float):
        if now - self._last_state_sent < self._state_interval: return
        self._last_state_sent = now
        summary = {
            "player": {"x": self.player.x, "y": self.player.y, "hp": self.player_hp},
            "npc":    {"x": self.npc.x, "y": self.npc.y, "hp": self.npc_hp},
            "world":  {"width": WORLD_W, "height": WORLD_H, "orbs": len(self.orbs)},
            "distance": round(dist(self.player.pos(), self.npc.pos()), 2)
        }
        self.to_agent.put({"type":"state", "payload": summary,
                           "walls": list(self.walls), "orbs": list(self.orbs)})

    def request_new_quest(self):
        self.to_agent.put({"type":"new_quest", "payload":{
            "player_hp": self.player_hp, "npc_hp": self.npc_hp, "orbs": len(self.orbs)
        }})
        self.qprogress = QuestProgress(label="Collect orbs", goal=random.randint(3,5), count=0, done=False)

    # ----- NPC control -----
    def apply_npc_action(self, act: NPCAction):
        self.npc_last_note = act.note
        if act.action in ("move","pursue","flee","forage","patrol"):
            dx = max(-1,min(1,int(act.dx))); dy = max(-1,min(1,int(act.dy)))
            nx, ny = self.npc.x + dx, self.npc.y + dy
            # anti-stick: block stepping into player tile
            if (nx,ny) not in self.walls and (nx,ny) != self.player.pos():
                self.npc.x, self.npc.y = clamp_to_walkable(nx, ny, self.walls)
                self._npc_last_step = (dx,dy)
                if self.collect_orb(self.npc):
                    self.npc_hp = min(10, self.npc_hp + 1); self.info_banner = "NPC collected an orb."
        elif act.action == "speak":
            self.npc_last_speech = str(act.say)[:60]

    def local_ai_step(self):
        # Non-sticky local policy: choose behavior by HP/distance/orbs
        px,py = self.player.pos(); nx,ny = self.npc.pos()
        d = dist((px,py),(nx,ny))
        if self.npc_hp <= 2 and d < 5:
            # flee toward safe tile
            tgt = safest_tile_around((nx,ny), self.walls, radius=6)
        elif self.npc_hp < 8 and self.orbs:
            # forage nearest orb
            orb = nearest_orb(self.orbs, (nx,ny))
            tgt = orb if orb else (nx,ny)
        elif d <= 6 and self.npc_hp >= self.player_hp:
            # pursue intercept point (simple)
            vx,vy = px-nx, py-ny
            tgt = (px + (1 if vx>0 else -1 if vx<0 else 0),
                   py + (1 if vy>0 else -1 if vy<0 else 0))
        else:
            # patrol: drift toward a corner/edge
            corners = [(2,2),(2,WORLD_H-3),(WORLD_W-3,2),(WORLD_W-3,WORLD_H-3)]
            tgt = random.choice(corners)

        path = a_star((nx,ny), tgt, self.walls)
        step = (0,0)
        if len(path) >= 2:
            sx,sy = path[1]
            step = (max(-1,min(1,sx-nx)), max(-1,min(1,sy-ny)))
        else:
            # greedy neighbor if path not found
            cand = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1),(0,0)]
            cand.sort(key=lambda dxy: dist((nx+dxy[0],ny+dxy[1]), tgt))
            for dx,dy in cand:
                cx,cy = nx+dx, ny+dy
                if (cx,cy) not in self.walls and (cx,cy)!=self.player.pos():
                    step = (dx,dy); break
        self.apply_npc_action(NPCAction(action="move", dx=step[0], dy=step[1], say="", note="fallback"))

    def npc_fixed_tick(self, dt: float):
        self._npc_timer += dt
        if self._npc_timer < NPC_TICK_S: return
        self._npc_timer -= NPC_TICK_S

        # consume any LC action if ready
        try:
            act = self.from_action.get_nowait()
        except queue.Empty:
            act = None

        if act:
            nx,ny = self.npc.x + int(act.dx), self.npc.y + int(act.dy)
            if (nx,ny) in self.walls or (nx,ny)==self.player.pos():
                self.local_ai_step()
            else:
                self.apply_npc_action(act)
        else:
            self.local_ai_step()

    # ----- collisions & update -----
    def resolve_collision(self):
        if self.player.pos() == self.npc.pos():
            # knock-back both
            px,py = self.player.pos()
            dx = 1 if px < WORLD_W//2 else -1
            dy = 1 if py < WORLD_H//2 else -1
            pnx,pny = clamp_to_walkable(self.player.x+dx, self.player.y+dy, self.walls)
            nnx,nny = clamp_to_walkable(self.npc.x-dx, self.npc.y-dy, self.walls)
            if (pnx,pny) != self.npc.pos(): self.player.x,self.player.y = pnx,pny
            if (nnx,nny) != self.player.pos(): self.npc.x,self.npc.y = nnx,nny
            self.player_hp = max(0,self.player_hp-1); self.npc_hp = max(0,self.npc_hp-1)
            self.info_banner = "Bump! Both -1 HP."

    def update(self, dt):
        now = time.time()
        self.handle_input()

        ### lecture 5 ####################################################
        # self.npc_fixed_tick(dt)
        # self.maybe_send_state(now)
        # self.resolve_collision()
        # if not self.orbs: self.spawn_orbs(6)
        # # integrate new quest
        # try:
        #     q = self.from_quest.get_nowait()
        #     self.current_quest = q; self.info_banner = f"New quest: {q.title}"
        # except queue.Empty:
        #     pass

    # ----- drawing -----
    def draw_hp_bar(self, x,y,hp,color):
        w=TILE-2; pct=max(0,min(1,hp/10)); bg=pygame.Rect(x*TILE,y*TILE-6,w,4); fg=pygame.Rect(x*TILE,y*TILE-6,int(w*pct),4)
        pygame.draw.rect(self.screen,(40,40,50),bg); pygame.draw.rect(self.screen,color,fg)

    def draw_speech(self, x,y,text):
        if not text: return
        bubble=self.small.render(text,True,(10,10,10),(240,240,240)); rect=bubble.get_rect(); rect.topleft=(x*TILE-2,y*TILE-20)
        self.screen.blit(bubble,rect)

    def draw_grid(self):
        self.screen.fill(FLOOR_COLOR)
        for x in range(WORLD_W):
            for y in range(WORLD_H):
                if (x,y) in self.walls:
                    pygame.draw.rect(self.screen, WALL_COLOR, pygame.Rect(x*TILE,y*TILE,TILE-1,TILE-1))
        for (ox,oy) in self.orbs:
            pygame.draw.ellipse(self.screen,(240,220,80),pygame.Rect(ox*TILE+8,oy*TILE+8,TILE-16,TILE-16))
        pygame.draw.rect(self.screen, PLAYER_COLOR, pygame.Rect(self.player.x*TILE,self.player.y*TILE,TILE-2,TILE-2))
        pygame.draw.rect(self.screen, NPC_COLOR, pygame.Rect(self.npc.x*TILE,self.npc.y*TILE,TILE-2,TILE-2))
        self.draw_hp_bar(self.player.x,self.player.y,self.player_hp,(80,200,255))
        self.draw_hp_bar(self.npc.x,self.npc.y,self.npc_hp,(255,150,120))
        self.draw_speech(self.npc.x,self.npc.y,self.npc_last_speech)

    def draw_hud(self):
        hud=pygame.Surface((WIDTH,110),pygame.SRCALPHA); hud.fill(HUD_BG); self.screen.blit(hud,(0,0))
        lines=[
            self.info_banner,
            f"Player HP: {self.player_hp}   NPC HP: {self.npc_hp}   Orbs: {len(self.orbs)}",
            f"NPC note: {self.npc_last_note}",
            f"NPC says: {self.npc_last_speech}",
            "Controls: Arrows/WASD | Q: new quest | R: respawn orbs | Esc: quit",
        ]
        y=6
        for ln in lines:
            self.screen.blit(self.font.render(ln,True,TEXT_COLOR),(10,y)); y+=20

        if self.current_quest:
            block=pygame.Surface((WIDTH,120),pygame.SRCALPHA); block.fill((0,0,0,120)); self.screen.blit(block,(0,HEIGHT-120))
            self.screen.blit(self.big.render(f"Quest: {self.current_quest.title}",True,(255,240,180)),(10,HEIGHT-118+6))
            self.screen.blit(self.font.render(f"Objective: {self.current_quest.objective}",True,TEXT_COLOR),(10,HEIGHT-118+40))
            self.screen.blit(self.font.render(f"Reward hint: {self.current_quest.reward_hint}",True,TEXT_COLOR),(10,HEIGHT-118+62))
            self.screen.blit(self.font.render(f"Hint: {self.current_quest.hint}",True,(200,220,255)),(10,HEIGHT-118+84))
            if self.qprogress:
                done=" ✓" if self.qprogress.done else ""
                self.screen.blit(self.font.render(f"Progress: {self.qprogress.count}/{self.qprogress.goal}{done}",True,
                                                  (180,255,180) if self.qprogress.done else (255,255,200)),
                                 (WIDTH-250,HEIGHT-118+40))

    def run(self):
        running=True
        while running:
            dt=self.clock.tick(FPS)/1000.0
            for event in pygame.event.get():
                if event.type==pygame.QUIT: running=False
                elif event.type==pygame.KEYDOWN:
                    if event.key==pygame.K_ESCAPE: running=False
                    elif event.key==pygame.K_q:
                        self.request_new_quest(); self.info_banner="Requesting a new quest..."
                    elif event.key==pygame.K_r:
                        self.orbs.clear(); self.spawn_orbs(6); self.info_banner="Respawned orbs."
            # pull any model action (non-blocking) and apply immediately to feel responsive
            try:
                act = self.from_action.get_nowait()
                if act: self.apply_npc_action(act)
            except queue.Empty:
                pass

            self.update(dt)
            self.draw_grid(); self.draw_hud(); pygame.display.flip()

        try: self.agent.stop()
        except Exception: pass
        pygame.quit()

if __name__ == "__main__":
    Game().run()
