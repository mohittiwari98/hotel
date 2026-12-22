#!/usr/bin/env python3
"""
Autonomous hotel manager.

Reads the hotel API (rooms, bookings, events) and decides by itself:
  * which room each arriving guest gets (type, floor, step-free, guest comments)
  * which rooms the 2 cleaners clean, and in what order
  * how to answer guest messages (topics + escalate flag) and when to send the repair person
  * what to do when the mid-day notice arrives (blocked rooms/floors, fewer cleaners, ...)

Pure Python standard library. An AI model is used when ANTHROPIC_API_KEY or GEMINI_API_KEY is set
to understand free-text comments, messages and the notice. Without it, built-in rules are used,
so the program always works and never waits on the AI for anything urgent.

Run:  HOTEL_KEY=your_key python3 hotel_agent.py
"""
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("HOTEL_API", "https://ai-interview.azzurrohotels.com/api/hotel/v1").rstrip("/")
KEY = os.environ.get("HOTEL_KEY", "")
LLM_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
LLM_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-6")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")      # free alternative (key from Google AI Studio)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
if GEMINI_KEY and not LLM_KEY:
    LLM_KEY, LLM_MODEL = GEMINI_KEY, GEMINI_MODEL
    USE_GEMINI = True
else:
    USE_GEMINI = False
MIN_GAP = float(os.environ.get("MIN_GAP", "0.25"))  # seconds between calls -> max 4 calls/s (limit is 5)
TICK = float(os.environ.get("TICK", "0.3"))
CLEAN_MIN = 30          # minutes to clean a room
CLEAN_SLACK = 10        # safety margin when planning around cleaning
INF = 10 ** 9
DAY_END = 22 * 60

log = logging.getLogger("hotel")
TOPICS = {"room_problem", "noise", "late_arrival", "early_checkin", "refund", "lost_property", "safety", "question"}


# --------------------------------------------------------------------------- helpers
def js(x):
    return json.dumps(x, ensure_ascii=False, default=str)


def setup_logging():
    """Short lines on screen, everything in a new hotel_<time>.log file next to the program."""
    name = os.path.join(os.path.dirname(os.path.abspath(__file__)), time.strftime("hotel_%Y%m%d_%H%M%S.log"))
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    screen, full = logging.StreamHandler(), logging.FileHandler(name, encoding="utf-8")
    screen.setLevel(logging.INFO)
    full.setLevel(logging.DEBUG)
    log.setLevel(logging.DEBUG)
    for h in (screen, full):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.info("full log: %s", name)
    log.info("AI is %s", "ON (%s)" % LLM_MODEL if LLM_KEY else "OFF - set GEMINI_API_KEY or ANTHROPIC_API_KEY; only built-in rules are used")


CLOCK = re.compile(r"(?<![\d:.])(?:(\d{1,2})(?:[:.h](\d{2}))?(?::\d{2})?\s*([ap])\.?\s?m\b\.?|(\d{1,2}):(\d{2}))"
                   r"|\b(noon|midday|midnight)\b", re.I)


def find_times(text):
    """Every clock time in a text, as minutes since midnight: 19:45, 7:45pm, 8 p.m., noon."""
    out = []
    for m in CLOCK.finditer(str(text)):
        h, mi, ap, h24, mi24, word = m.groups()
        if word:
            out.append(1440 if word.lower() == "midnight" else 720)
        elif ap:
            out.append((int(h) % 12 + (12 if ap.lower() == "p" else 0)) * 60 + int(mi or 0))
        else:
            out.append(int(h24) * 60 + int(mi24))
    return out


def tmin(x):
    """'2025-01-01T14:30:00' / '14:30' / '2:30pm' -> minutes since midnight (None if unknown)."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x) % 1440
    found = find_times(x)
    return found[0] if found else None


def find_bookings(d, key=None):
    """Every booking anywhere in the report, however it is nested or grouped."""
    if isinstance(d, list):
        return [b for x in d for b in find_bookings(x)]
    if not isinstance(d, dict):
        return []
    if d.get("booking_id"):
        return [d]
    if key and re.fullmatch(r"B\d+", str(key)):
        return [dict(d, booking_id=key)]
    return [b for k, v in d.items() for b in find_bookings(v, k)]


def floor_limits(t):
    """'floor 3 or higher', 'nothing above the second floor' -> allowed floors (None if not said)."""
    words = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
    n = r"(?:floor\s*(\d)|(first|1st|second|2nd|third|3rd|fourth|4th) floor)"
    for pattern, allowed in (
            (n + r"\s*(?:or|and) (?:higher|above)", lambda f: range(f, 5)),
            (n + r"\s*(?:or|and) (?:lower|below)", lambda f: range(1, f + 1)),
            (r"(?:nothing|not|no) (?:higher than|above)\s+(?:the\s+)?" + n, lambda f: range(1, f + 1)),
            (r"(?:nothing|not|no) (?:lower than|below)\s+(?:the\s+)?" + n, lambda f: range(f, 5))):
        m = re.search(pattern, t)
        if m:
            f = int(m.group(1)) if m.group(1) else words[m.group(2)]
            return [x for x in allowed(f) if 1 <= x <= 4] or None
    return None


def hhmm(m):
    m = int(m)
    return "%02d:%02d" % (m // 60 % 24, m % 60)


def ident(x):
    if isinstance(x, dict):
        x = x.get("booking_id", x.get("id"))
    return None if x in (None, "", False) else str(x)


def first_list(d, *keys):
    if isinstance(d, list):
        return d
    for k in keys:
        if isinstance(d.get(k), list):
            return d[k]
    for v in d.values():
        if isinstance(v, list):
            return v
    return []


def room_rank(room):
    last = int(str(room)[-1])
    return 1 if last in (1, 2) else 2 if last in (3, 4) else 3


def type_rank(t):
    t = str(t or "").lower()
    for name, r in (("single", 1), ("double", 2), ("family", 3)):
        if name in t:
            return r
    return 1


NUM = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}


def to_n(s):
    s = s.lower()
    return int(s) if s.isdigit() else NUM.get(s, 0)


# --------------------------------------------------------------------------- API client
class Api:
    def __init__(self):
        self.last = 0.0

    def call(self, method, path, body=None, retries=3):
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(retries + 1):
            wait = self.last + MIN_GAP - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            req = urllib.request.Request(
                BASE + path, data=data, method=method,
                headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json",
                         "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    raw = r.read().decode() or "{}"
                    try:
                        return r.status, json.loads(raw)
                    except ValueError:
                        return r.status, {"raw": raw}
            except urllib.error.HTTPError as e:
                raw = e.read().decode(errors="replace")
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = {"raw": raw}
                if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                    try:
                        delay = float(e.headers.get("Retry-After") or 0)
                    except ValueError:
                        delay = 0
                    time.sleep(delay or 0.6 * (attempt + 1))
                    continue
                return e.code, payload
            except Exception as e:  # network trouble: old system, be patient
                if attempt < retries:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                return 0, {"error": str(e)}


# --------------------------------------------------------------------------- optional AI
def llm_request(system, user, max_tokens):
    if USE_GEMINI:
        url = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % LLM_MODEL
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": max(max_tokens, 4000)}}
        headers = {"x-goog-api-key": LLM_KEY, "content-type": "application/json"}
    else:
        url = "https://api.anthropic.com/v1/messages"
        body = {"model": LLM_MODEL, "max_tokens": max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}]}
        headers = {"x-api-key": LLM_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    return urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers=headers)


def llm_json(system, user, max_tokens=1000):
    if not LLM_KEY:
        return None
    for wait in (4, 12, None):          # free keys have low per-minute limits: wait and try again
        try:
            with urllib.request.urlopen(llm_request(system, user, max_tokens), timeout=20) as r:
                d = json.load(r)
            parts = d["candidates"][0]["content"]["parts"] if USE_GEMINI else d["content"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            m = re.search(r"\{.*\}", text, re.S)
            return json.loads(m.group(0)) if m else None
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503, 529) and wait:
                time.sleep(wait)
                continue
            log.warning("AI call failed (using rules): %s %s", e.code, e.read().decode(errors="replace")[:200])
            return None
        except Exception as e:
            log.warning("AI call failed (using rules): %s", e)
            return None


SYS_CONS = ("You help a hotel pick rooms. Floors 1-4; floor 1 is step-free/ground. Room types: single(1) < double(2) < family(3). "
            "Read the guest text and answer ONLY JSON: {\"min_rank\":1-3,\"floors\":null or list of allowed floors,"
            "\"pref\":\"high\"|\"low\"|null,\"avoid_ground\":bool,\"quiet\":bool}. Only set min_rank above 1 or floors when the "
            "text really requires it (e.g. wheelchair/can't use stairs -> floors [1]; 3+ people or 2+ children -> min_rank 3; "
            "partner/twin beds/baby -> min_rank 2).")
SYS_MSG = ("You are a hotel receptionist. Classify a guest message. Answer ONLY JSON: {\"topics\":[...],\"repair_needed\":bool,"
           "\"reply\":\"1-3 polite sentences\"}. topics from: room_problem, noise, late_arrival, early_checkin, refund, "
           "lost_property, safety, question (list every one that applies). safety = anyone could get hurt (fire, smoke, gas, "
           "injury, illness, broken glass, exposed wires, stuck, threats). NEVER promise or offer a refund or compensation; "
           "a manager decides. Do not invent facts.")
SYS_NOTICE = ("A hotel (20 rooms, floors 1-4, rooms x01-x05) got a notice. Answer ONLY JSON: {\"blocked_rooms\":[],"
              "\"blocked_floors\":[],\"cleaners_available\":null or int,\"repair_rooms\":[],\"priority_rooms\":[],"
              "\"repair_unavailable\":bool,\"summary\":\"...\"}. blocked = rooms that cannot be used and must be emptied; "
              "repair_rooms = rooms that need the repair person; priority_rooms = rooms to clean first.")


# --------------------------------------------------------------------------- text rules (work without AI)
# A few common non-English words -> English, so the rules still work without the AI. Not a real translator.
FOREIGN = [
    (r"silla de ruedas|fauteuil roulant|rollstuhl|sedia a rotelle|cadeira de rodas", "wheelchair"),
    (r"escaleras?|escaliers?|treppen?|\bscale\b|escadas?|seedhi\w*", "cannot use stairs"),
    (r"planta baja|rez[- ]de[- ]chauss\w+|erdgeschoss|piano terra", "ground floor"),
    (r"\b(esposa|esposo|marido|mujer|mari|femme|ehefrau|ehemann|moglie|marito|biwi|patni|pati)\b", "joining with my wife"),
    (r"ni\u00f1os|hijos|enfants|kinder\b|bambini|bach+[ae]\b|bach+on", "with my kids"),
    (r"ducha|douche|dusche|doccia", "shower"),
    (r"no funciona|ne (fonctionne|marche) (pas|plus)|funktioniert nicht|non funziona|kaam nahi|kharab|roto|rota\b|en panne|kaputt",
     "not working"),
    (r"agua caliente|eau chaude|warmwasser|acqua calda|garam pani", "hot water"),
    (r"ruido|bruit|l\u00e4rm|rumore|shor\b", "noise"),
    (r"reembolso|devolu\w+|rembours\w+|r\u00fcckerstattung|rimborso|paise wapas", "refund"),
    (r"fuego|incendio|humo|\bfeu\b|fum\u00e9e|feuer|rauch|fuoco|fumo|\baag\b|dhua\w*", "fire smoke"),
]


def gloss(text):
    t = (text or "").lower().replace("\u2019", "'")
    extra = [en for pat, en in FOREIGN if re.search(pat, t)]
    return t + (" . " + " . ".join(extra) if extra else "")


COMPANION = (r"(wife|husband|partner|spouse|girlfriend|boyfriend|fianc\w+|friend|mate|colleague|co-?worker|brother|sister|"
             r"mother|father|mum|mom|dad|parent|cousin|aunt|uncle|grandma|grandpa|grandmother|grandfather|roommate|flatmate|"
             r"nephew|niece)(s?)\b")
ABSENT = (r"without|not (be )?(coming|joining|with)|no longer|(can.?t|cannot|won.?t|will not) (\w+ )?(come|make it|join)|"
          r"isn.?t (coming|joining)|aren.?t (coming|joining)|at home|stay\w* home|recommend|told me|(own|separate|another) room|"
          r"next door|neighbou?r|last (year|time|visit)|visiting (my|our)")


def party_size(t):
    """How many people the text says will be in the room (1 = nothing said)."""
    adults, kids, seen = 0, 0, set()
    for s in re.split(r"[.!?;\n]+|\bbut\b", t):
        if re.search(ABSENT, s):
            continue
        cue = re.search(r"\b(with|and|plus|coming|comes|joining|joins?|bringing|bring|sharing|travell?ing|arriving|staying|"
                        r"along|accompan\w+|we|us)\b", s)
        if cue:
            for m in re.finditer(r"\b(?:my|our|a|an|two)\s+(?:\w+\s+){0,2}?" + COMPANION, s):
                who = m.group(1)
                if who not in seen:
                    seen.add(who)
                    adults += 2 if m.group(2) or m.group(0).startswith("two ") else 1
        for m in re.finditer(r"\b(?:(my|our|with|bringing|bring|and|plus)(?:\s+the)?\s+)?(?:(\d+|a|one|two|three|four|five)\s+)?"
                             r"(?:(?:little|young|small|\d+[- ]year[- ]old)\s+)?"
                             r"(kids|children|boys|girls|twins|toddlers|teenagers|sons|daughters|kid|child|son|daughter|baby|"
                             r"infant|newborn|toddler)\b(?!['\u2019]s? (menu|pool|club))", s):
            lead, num, word = m.group(1), m.group(2), m.group(3)
            if not (lead or num):
                continue
            plural = word.endswith("s") or word == "children"
            kids = max(kids, to_n(num) if num else (2 if plural else 1))
    return 1 + adults + kids


def rule_constraints(text):
    t = gloss(text)
    c = {"min_rank": 1, "floors": None, "pref": None, "avoid_ground": False, "quiet": False, "soft_rank": 0, "bump": False}
    if not t:
        return c
    neg_ground = re.search(r"\b(not|no|avoid|away from|without|never)\b\s+(on\s+)?(the\s+)?(ground|first|1st)\s*(floor)?", t)
    if neg_ground:
        c["avoid_ground"] = True
    stairs = re.search(
        r"(can.?t|cannot|can not|unable to|difficult|hard|trouble|struggl\w*|not able to|avoid|no|without|problem|issue|"
        r"painful|impossible|dangerous|unsafe)\W+(\w+\W+){0,5}(stairs?|staircase|steps?|climb\w*|upstairs|elevator|lift)|"
        r"(stairs?|steps?|climbing)\W+(\w+\W+){0,4}(difficult|hard|problem|painful|impossible|a struggle|not possible)|"
        r"(needs?|require\w*|must have|prefer\w*|want\w*|request\w*)\W+(\w+\W+){0,3}(ground|first|1st|lowest|bottom|lower) floor|"
        r"near (the )?(entrance|reception|exit)", t)
    mobility = re.search(
        r"wheelchair|wheel chair|step[- ]?free|mobility|walker|walking (frame|stick|aid|difficult)|zimmer|rollator|"
        r"crutch|\bcane\b|\bstick\b|scooter|\bknee|\bhip\b|\bankle|\bleg\b|\bfoot\b|\bcast\b|surgery|operation|sprain|"
        r"arthritis|disab|elderly|frail|can.?t walk|limp|ground[- ]level|ground floor|first floor|1st floor|"
        r"low(er)? floor|accessible|accessibility|bad back|back (pain|problem)|heart condition|pregnan|impair|walks? with|"
        r"(difficult\w*|trouble|hard|struggl\w*)\W+(\w+\W+){0,2}walk|bad hips|knees|recovering from", t)
    if not neg_ground and (stairs or mobility):
        c["floors"] = [1]
        if re.search(r"low(er)? floor", t) and not (stairs or re.search(
                r"wheelchair|mobility|walker|walking|crutch|knee|hip|ankle|leg|surgery|disab|elderly|accessib|ground|first|1st", t)):
            c["floors"] = None
            c["pref"] = "low"
    if re.search(r"fear of heights|afraid of heights|vertigo|not too high|near the (lift|elevator)|close to the (lift|elevator)", t):
        c["pref"] = "low"
    if re.search(r"high floor|top floor|upper floor|\bview\b|higher floor", t):
        c["pref"] = "high"
    if re.search(r"quiet|light sleeper|silent|peaceful|noise[- ]sensitive|sleep early|sleep badly", t):
        c["quiet"] = True
        c["pref"] = c["pref"] or "high"
    limit = floor_limits(t)
    if limit:                       # an explicit floor limit beats the softer guesses above
        c["floors"], c["pref"] = limit, None
    n = 0
    for m in re.finditer(r"\b(\d+|two|three|four|five|six|seven|eight)\s+(of us|people|persons|adults|guests|travell?ers)", t):
        n = max(n, to_n(m.group(1)))
    n = max(n, party_size(t))
    fam = re.sub(r"(visit\w*|see\w*)\s+(my |our )?family|family (emergency|matter|wedding|friend|business|home)", "", t)
    if re.search(r"\b(my|our|the whole|a)\s+family\b|family of|with (the )?family|as a family", fam):
        n = max(n, 3)
    twin = bool(re.search(r"two beds|twin bed|twin room|double bed|2 beds|separate beds|second bed|another bed|bigger bed|"
                          r"larger bed|king[- ]size|queen[- ]size", t))
    bigger = bool(re.search(r"bigger|larger|more space|more room|upgrade|extra (person|bed)|plus one|additional (guest|person)|"
                            r"one more (person|guest)|another (person|guest)", t))
    if n >= 3:
        c["min_rank"] = 3
    elif n == 2 or twin or bigger:
        c["min_rank"] = 2
    if bigger:
        c["bump"] = True            # asks for more than what was booked
    return c


def merge_cons(a, b):
    if not b:
        return a
    out = dict(a)
    try:
        out["min_rank"] = max(a["min_rank"], int(b.get("min_rank") or 1))
    except (TypeError, ValueError):
        pass
    fl = b.get("floors")
    if isinstance(fl, list) and fl:
        fl = [int(f) for f in fl if str(f).isdigit()]
        if fl:
            if a["floors"]:
                inter = [f for f in a["floors"] if f in fl]
                out["floors"] = inter or a["floors"]
            else:
                out["floors"] = fl
    if b.get("pref") in ("high", "low") and not a["pref"]:
        out["pref"] = b["pref"]
    out["avoid_ground"] = bool(a["avoid_ground"] or b.get("avoid_ground"))
    out["quiet"] = bool(a["quiet"] or b.get("quiet"))
    return out


SAFETY = (r"\bfire\b|smoke|smell of gas|gas leak|\bgas\b|burn|scald|injur|\bhurt|bleed|blood|\bfell\b|\bfall\b|fallen|slipped|"
          r"\bsick\b|vomit|\bill\b|medical|ambulance|doctor|emergency|unsafe|danger|shock|electric|spark|exposed wire|wires?|"
          r"short circuit|glass|\bcut\b|stuck|trapped|locked in|can.?t (open|get out)|intruder|stranger|threat|attack|assault|"
          r"afraid|scared|carbon monoxide|chest pain|dizzy|faint|unconscious|breath|allergic reaction|swollen|choking|"
          r"loose (handrail|railing|ceiling)|collapse|flood")
REFUND = r"refund|money back|reimburs|compensat|charge ?back|pay (me )?back|overcharg|return my money|reduce the (bill|price)|discount"
ROOMPROB = (r"broken|not working|doesn.?t work|does not work|won.?t (work|turn|open|close|flush)|leak|dripping|no hot water|"
            r"no water|cold water|\bac\b|air[- ]?con|heating|heater|\blight|bulb|\btv\b|television|toilet|shower|\btap\b|"
            r"faucet|door (is|was|does|won|handle|jam|stuck|broken|lock)|\block|key ?card|smell|mould|mold|dirty|bugs?|cockroach|ants?|mice|mouse|fridge|kettle|safe\b|"
            r"window|curtain|socket|outlet|power|electric|fan\b|stain|bed is|mattress|wifi|wi-fi|internet|flood|blocked")
NOISE = r"noise|noisy|loud|party|music|shouting|snor|construction|too much sound|can hear"
LATE = r"arrive late|arriving late|late arrival|will be late|running late|delayed|late check[- ]?in|after midnight|arrive after|get in late|land at"
EARLY = r"early check[- ]?in|arrive early|arriving early|earlier|before (check[- ]?in|noon|14|2 ?pm|3 ?pm)|as early as|check in early"
LOST = r"\blost\b|left behind|forgot|forgotten|missing|misplaced|can.?t find my|wallet|passport|charger left|left my"


ASKS = (r"what time|when (is|does|do|can|will)|how much|how far|is there|are there|do you (have|offer|serve)|"
        r"where (is|are|can|do)(?! my)|could you tell me|what is the|a qu\u00e9 hora|cu\u00e1nto|d\u00f3nde|quelle heure|combien")


def classify_rules(text):
    t = gloss(text)
    topics = []
    if re.search(SAFETY, t):
        topics.append("safety")
    if re.search(REFUND, t):
        topics.append("refund")
    if re.search(ROOMPROB, t):
        topics.append("room_problem")
    if re.search(NOISE, t):
        topics.append("noise")
    if re.search(LATE, t):
        topics.append("late_arrival")
    if re.search(EARLY, t):
        topics.append("early_checkin")
    if re.search(LOST, t):
        topics.append("lost_property")
    fallback = not topics
    if fallback or re.search(ASKS, t):
        topics.append("question")
    # "flood"/"wires"/"door" alone are weak safety signals: keep safety only if clearly dangerous wording
    return {"topics": topics, "urgent": "safety" in topics, "fallback": fallback,
            "repair": "room_problem" in topics or "safety" in topics and bool(re.search(ROOMPROB, t))}


def notice_rules(text):
    t = text.lower()
    out = {"blocked_rooms": [], "blocked_floors": [], "cleaners_available": None, "repair_rooms": [],
           "priority_rooms": [], "repair_unavailable": False, "hold_rooms": [], "hold_deadline": None,
           "hold_until": None}
    rooms = sorted(set(re.findall(r"(?<!\d)([1-4]0[1-5])(?!\d)", text)))
    floors = set(int(x) for x in re.findall(r"floor\s*(\d)", t))
    floors |= set(int(x) for x in re.findall(r"(\d)(?:st|nd|rd|th)\s+floor", t))
    for w, n in (("ground", 1), ("first", 1), ("second", 2), ("third", 3), ("fourth", 4), ("top", 4)):
        if re.search(w + r"[- ]floor", t):
            floors.add(n)
    # ranges such as "rooms 301-305" or "301 to 305"
    for a, b in re.findall(r"([1-4]0[1-5])\s*(?:-|to|through)\s*([1-4]0[1-5])", t):
        rooms = sorted(set(rooms) | {str(x) for x in range(int(a), int(b) + 1) if 1 <= x % 100 <= 5})
    # "rooms X and Y must be empty and clean at HH:MM and stay that way for one hour": hold them, not close them
    times = re.findall(r"(\d{1,2}):(\d{2})", text)
    if rooms and times and re.search(r"empty|vacat|clear|free of guests|no guests", t) and re.search(r"clean|ready|spotless|tidy", t):
        dur = 60
        md = re.search(r"for\s+(an?|one|two|three|four|half an?|\d+)\s*(hours?|hrs?|minutes?|mins?)", t)
        if md:
            q = md.group(1)
            q = 0.5 if q.startswith("half") else (to_n(q) or 1)
            dur = q * 60 if md.group(2).startswith(("h")) else q
        out["hold_rooms"] = rooms
        out["hold_deadline"] = int(times[0][0]) * 60 + int(times[0][1])
        out["hold_until"] = out["hold_deadline"] + dur
        return out
    bad = re.search(r"out of (order|service)|unavailable|closed|leak|flood|burst|unsafe|unusable|cannot be used|can.?t be used|"
                    r"not be used|do not (use|put|assign|book|allocate)|don.?t (use|put|assign|allocate)|power (cut|out|failure)|"
                    r"no power|fire|smoke|gas|damage|evacuat|mould|mold|pest|infest|bed ?bugs|sewage|ceiling|collapse|"
                    r"broken window|no water|water damage|must be (empty|vacated)|off[- ]limits", t)
    fix = re.search(r"repair|fix|broken|not working|fault|heating|cold|no hot water|\bac\b|air[- ]?con", t)
    if re.search(r"clean(er|ers|ing staff)|housekeep", t) and re.search(
            r"sick|\bill\b|unwell|absent|not coming|left|gone|called in|unavailable|only one|one cleaner|short|injur|off today|"
            r"strike|late|delayed|cannot come", t):
        out["cleaners_available"] = 0 if re.search(r"\bboth\b|all (the |our )?cleaners|no cleaners|neither", t) else 1
    if re.search(r"repair|maintenance|engineer|handyman|technician", t) and re.search(
            r"sick|\bill\b|absent|unavailable|not coming|away|off today|out of the building|called away", t):
        out["repair_unavailable"] = True
    if bad and (rooms or floors) and not (fix and not re.search(r"leak|flood|burst|fire|smoke|gas|unsafe|closed|unusable|"
                                                                r"cannot be used|out of (order|service)|do not|don.?t|"
                                                                r"must be|evacuat|damage", t)):
        out["blocked_rooms"] = rooms
        out["blocked_floors"] = sorted(floors)
    elif rooms and fix:
        out["repair_rooms"] = rooms
    if rooms and not out["blocked_rooms"]:
        out["priority_rooms"] = rooms          # any room the notice names: get it ready first
    return out


REPLY = {
    "safety": "Thank you for telling us. Your safety comes first: please keep away from the problem, and if anyone needs "
              "urgent medical help please call emergency services now. We have alerted our manager and staff and someone "
              "is on the way.",
    "refund": "I'm very sorry about this. I can't approve refunds myself, so I have passed your request to our manager, "
              "who will contact you about it.",
    "room_problem": "Sorry about the problem in your room. Our repair person is being sent and will be with you shortly.",
    "noise": "Sorry about the noise. We are looking into it right away; please tell us if it continues.",
    "late_arrival": "Thanks for letting us know. Your room will be kept ready for you, so please come whenever you can.",
    "early_checkin": "Thank you for asking. We will do our best to have your room ready early and will prepare it as soon as we can.",
    "lost_property": "Sorry to hear that. We will check with our housekeeping team and contact you as soon as we find "
                     "anything. If you can, please describe the item.",
    "question": "Thank you for your message. Our team is looking into it and will get back to you shortly.",
}
ORDER = ["safety", "refund", "room_problem", "noise", "early_checkin", "late_arrival", "lost_property", "question"]


def build_reply(topics):
    parts = [REPLY[t] for t in ORDER if t in topics]
    if "safety" in topics and "room_problem" in topics:
        parts = [p for p in parts if p != REPLY["room_problem"]]
    return " ".join(parts[:3])


# --------------------------------------------------------------------------- the manager
class Manager:
    def __init__(self):
        self.api = Api()
        self.pool = ThreadPoolExecutor(3)
        self.now = 360.0
        self.rooms = {}
        self.bookings = {}
        self.fixed = {}           # booking id -> keys set by events (report must not overwrite)
        self.cursor = 0
        self.assigned = {}        # bid -> room we last told the hotel
        self.arrived, self.departed, self.cancelled = set(), set(), set()
        self.msgs, self.replied = {}, set()
        self.dirty_since, self.clean_sent = {}, {}
        self.repair_q, self.repair_sent, self.repair_fail = {}, None, {}
        self.blocked, self.cleaner_cap, self.repair_off = set(), 2, False
        self.priority_rooms = {}
        self.relocate = {}
        self.hold = {}            # room -> (must be ready by, held until)
        self.extra_text = {}
        self.llm_cons = {}
        self.cons_logged = {}
        self.assign_fail = {}
        self.planned_arrival = {}
        self.no_room_logged = {}
        self.last_bookings = 0.0
        self.report_logged = False
        self.finished = False
        self.stats = {"assign": 0, "clean": 0, "reply": 0, "repair": 0}

    # ---- fetching -------------------------------------------------------
    def get(self, path):
        code, d = self.api.call("GET", path)
        if code == 200 and isinstance(d, (dict, list)):
            if isinstance(d, dict):
                t = tmin(d.get("hotel_time"))
                if t is not None:
                    self.now = t
            return d
        if code == 410:
            self.finished = True
            return None
        log.warning("GET %s -> %s %s", path, code, str(d)[:120])
        return None

    def post(self, path, body):
        code, d = self.api.call("POST", path, body, retries=2)
        if code != 200:
            log.warning("POST %s %s -> %s %s", path, body, code, str(d)[:160])
        elif isinstance(d, dict):
            t = tmin(d.get("hotel_time"))
            if t is not None:
                self.now = t
        return code, d

    def is_finished(self, d):
        if not isinstance(d, dict):
            return False
        for k in ("finished", "done", "ended", "complete", "completed", "day_over", "closed", "is_finished"):
            if d.get(k) is True:
                return True
        s = str(d.get("status", d.get("state", ""))).lower()
        return s in ("finished", "ended", "complete", "completed", "done", "closed", "over")

    def refresh_rooms(self):
        d = self.get("/rooms")
        if d is None:
            return
        for r in first_list(d, "rooms"):
            rid = str(r.get("room"))
            floor = int(r.get("floor") or rid[0])
            occ = ident(r.get("occupied_by"))
            clean = bool(r.get("clean"))
            self.rooms[rid] = {"room": rid, "floor": floor, "rank": room_rank(rid), "occupied_by": occ,
                               "clean": clean, "cleaner_inside": bool(r.get("cleaner_inside"))}
            if clean or occ:
                self.dirty_since.pop(rid, None)
            else:
                self.dirty_since.setdefault(rid, self.now)
            if occ and occ in self.bookings:
                self.assigned[occ] = rid

    def refresh_bookings(self):
        d = self.get("/bookings")
        self.last_bookings = time.time()
        if d is None:
            return
        found = find_bookings(d)
        for b in found:
            self.merge_booking(b, from_report=True)
        if not self.report_logged or not found:
            self.report_logged = True
            log.info("booking report: %d bookings read", len(found))
            log.debug("RAW REPORT %s", js(d)[:6000])
            if not found:
                log.warning("NO BOOKINGS READ, report starts: %s", js(d)[:600])

    def merge_booking(self, b, from_report=False):
        bid = ident(b.get("booking_id"))
        if not bid:
            return
        cur = self.bookings.setdefault(bid, {"booking_id": b.get("booking_id")})
        before = dict(cur)
        for k, v in b.items():
            if from_report and k in self.fixed.get(bid, ()):
                continue
            cur[k] = v
        if cur != before:
            log.debug("BOOKING %s (%s): %s", bid, "report" if from_report else "event", js(cur))
        if from_report:
            if bid not in self.assigned and b.get("room"):
                self.assigned[bid] = str(b["room"])
        s = str(cur.get("status", "")).lower()
        if "cancel" in s:
            self.cancelled.add(bid)
        if any(w in s for w in ("checked_out", "checked-out", "departed", "completed")):
            self.departed.add(bid)

    # ---- events ---------------------------------------------------------
    def poll_events(self):
        for _ in range(6):
            d = self.get("/events?after=%s" % self.cursor)
            if d is None:
                return
            evs = first_list(d, "events")
            for e in evs:
                try:
                    self.on_event(e)
                except Exception:
                    log.exception("event handling failed: %s", e)
            nxt = d.get("next") if isinstance(d, dict) else None
            if nxt is None and evs:
                nxt = max(int(e.get("event_id", 0)) for e in evs)
            if nxt is not None and int(nxt) >= self.cursor:
                self.cursor = int(nxt)
            if len(evs) < 50:
                return

    def on_event(self, e):
        typ, data = e.get("type"), e.get("data") or {}
        log.debug("EVENT %s", js(e))
        if "occurred_at" in e and tmin(e["occurred_at"]) is not None:
            self.now = max(self.now, tmin(e["occurred_at"]))
        bid = ident(data.get("booking_id")) if isinstance(data, dict) else None
        if typ == "booking.created":
            b = data.get("booking") if isinstance(data.get("booking"), dict) else data
            self.merge_booking(b)
            log.info("new booking %s", ident(b.get("booking_id")))
        elif typ == "booking.changed" and bid:
            cur = self.bookings.setdefault(bid, {"booking_id": data.get("booking_id")})
            skip = ("booking_id", "field", "value", "new_value", "old_value", "from", "to", "old", "new", "changes",
                    "changed", "fields")
            changes = {}
            for key in ("changes", "changed", "fields"):
                if isinstance(data.get(key), dict):
                    changes.update(data[key])
            changes.update({k: v for k, v in data.items() if k not in skip})
            if "field" in data:
                changes[data["field"]] = data.get("to", data.get("new", data.get("new_value", data.get("value"))))
            for k, v in list(changes.items()):
                if isinstance(v, dict):
                    for kk in ("to", "new", "after", "value", "new_value"):
                        if kk in v:
                            v = v[kk]
                            break
                cur[k] = v
                self.fixed.setdefault(bid, set()).add(k)
            log.info("booking %s changed: %s", bid, changes)
        elif typ == "booking.cancelled" and bid:
            self.cancelled.add(bid)
            self.bookings.setdefault(bid, {"booking_id": data.get("booking_id")})["status"] = "cancelled"
        elif typ == "guest.arrived" and bid:
            self.arrived.add(bid)
            self.bookings.setdefault(bid, {"booking_id": data.get("booking_id")})
            if not self.bookings[bid].get("room_type"):
                self.refresh_bookings()
            if not self.assigned.get(bid):
                log.warning("ARRIVED WITH NO ROOM: %s", js(self.bookings[bid]))
            log.info("guest arrived: %s (room %s)", bid, self.assigned.get(bid))
        elif typ == "guest.checked_out" and bid:
            self.departed.add(bid)
            room = str(data.get("room", ""))
            if room:
                self.dirty_since[room] = self.now
                if room in self.rooms:
                    self.rooms[room]["occupied_by"] = None
                    self.rooms[room]["clean"] = False
            self.relocate.pop(bid, None)
        elif typ == "message.received":
            self.on_message(data)
        elif typ == "cleaning.finished":
            self.clean_sent.pop(str(data.get("room")), None)
        elif typ == "repair.finished":
            if self.repair_sent and self.repair_sent[0] == str(data.get("room")):
                self.repair_sent = None
        elif typ == "notice":
            self.on_notice(str(data.get("text", data)))

    # ---- constraints / room choice -------------------------------------
    def constraints(self, bid):
        b = self.bookings.get(bid, {})
        text = " ".join([str(b.get("comment") or "")] + self.extra_text.get(bid, []))
        c = rule_constraints(text)
        booked = type_rank(b.get("room_type"))
        c["min_rank"] = max(c["min_rank"], booked)
        if c.get("bump"):
            c["min_rank"] = max(c["min_rank"], min(3, booked + 1))
        if b.get("step_free"):
            c["floors"] = [1]
        try:
            if int(b.get("children") or 0) > 0:
                c["soft_rank"] = max(c["soft_rank"], 1)
        except (TypeError, ValueError):
            pass
        key = (bid, text)
        seen = (text, c["min_rank"], str(c["floors"]), str(self.llm_cons.get(key)))
        if self.cons_logged.get(bid) != seen:
            self.cons_logged[bid] = seen
            log.debug("NEEDS %s booked=%s text=%r rules=%s ai=%s", bid, b.get("room_type"), text, js(c), js(self.llm_cons.get(key)))
        if text.strip():
            if key in self.llm_cons:
                c = merge_cons(c, self.llm_cons[key])
            elif LLM_KEY and key not in self.llm_cons:
                self.llm_cons[key] = None
                self.pool.submit(self._ask_cons, key, text, b)
        return c

    def _ask_cons(self, key, text, b):
        r = llm_json(SYS_CONS, "Booked type: %s, children: %s, step_free: %s\nText: %s" % (
            b.get("room_type"), b.get("children"), b.get("step_free"), text), 1000)
        self.llm_cons[key] = r or {}

    def ready_time(self, rid):
        r = self.rooms[rid]
        if rid in self.blocked:
            return INF
        if r["occupied_by"]:
            b = self.bookings.get(r["occupied_by"], {})
            co = tmin(b.get("checkout_due"))
            return INF if co is None else max(co, self.now) + CLEAN_MIN + CLEAN_SLACK
        if r["clean"] and not r["cleaner_inside"]:
            return self.now
        return self.now + CLEAN_MIN + CLEAN_SLACK

    HARD = 10 ** 6

    def hard_ok(self, bid, rid, cons, kind):
        r = self.rooms[rid]
        if self.assign_fail.get((bid, rid), -999) > self.now - 10:
            return False
        if rid in self.blocked or r["rank"] < cons["min_rank"]:
            return False
        if cons["floors"] and r["floor"] not in cons["floors"]:
            return False
        if kind in ("displace", "relocate"):
            if r["occupied_by"]:
                return False
            if kind == "relocate" and rid == self.relocate.get(bid, (None,))[0]:
                return False
        elif self.ready_time(rid) >= INF:
            return False
        return True

    def cost(self, bid, rid, cons, kind, arr):
        r = self.rooms[rid]
        if self.bookings.get(bid, {}).get("room_type"):
            c = (r["rank"] - cons["min_rank"]) * 30   # keep bigger rooms for those who need them
        else:
            c = (3 - r["rank"]) * 30                  # size unknown: a bigger room is the safe choice
        if cons["soft_rank"] and r["rank"] == cons["min_rank"] + cons["soft_rank"]:
            c -= 25
        ready = self.ready_time(rid)
        if kind in ("displace", "relocate"):
            c += max(0, ready - self.now) / 5.0 + (0 if ready <= self.now else 100)
        elif ready > arr:
            c += 150 + (ready - arr)            # would not be ready in time
        else:
            c += max(0, ready - self.now) / 20.0
        if not cons["floors"] and r["floor"] == 1:
            c += 60                              # floor 1 is scarce: keep it for guests who need it
        if cons["pref"] == "high":
            c += 6 * (4 - r["floor"])
        elif cons["pref"] == "low":
            c += 6 * (r["floor"] - 1)
        if cons["avoid_ground"] and r["floor"] == 1:
            c += 80
        if self.assigned.get(bid) == rid:
            c -= 4
        return c

    @staticmethod
    def hungarian(cost):
        """Minimum-cost assignment, rows <= cols (pure Python, n <= ~25)."""
        n, m = len(cost), len(cost[0])
        u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
        for i in range(1, n + 1):
            p[0] = i
            j0 = 0
            minv, used = [float("inf")] * (m + 1), [False] * (m + 1)
            while True:
                used[j0] = True
                i0, delta, j1 = p[j0], float("inf"), 0
                for j in range(1, m + 1):
                    if not used[j]:
                        cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                        if cur < minv[j]:
                            minv[j], way[j] = cur, j0
                        if minv[j] < delta:
                            delta, j1 = minv[j], j
                for j in range(m + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break
        res = {}
        for j in range(1, m + 1):
            if p[j]:
                res[p[j] - 1] = j - 1
        return res

    def todo(self):
        staying = {r["occupied_by"]: rid for rid, r in self.rooms.items() if r["occupied_by"]}
        out = []
        for bid, b in self.bookings.items():
            if bid in self.cancelled or bid in self.departed:
                continue
            if bid in staying:
                if staying[bid] in self.blocked:
                    out.append(("displace", bid, self.now))
                elif bid in self.relocate:
                    out.append(("relocate", bid, self.now))
                continue
            if bid in self.arrived:
                out.append(("urgent", bid, self.now))
                continue
            a = tmin(b.get("arrival_time"))
            if a is None:
                if b.get("checkout_due"):
                    continue
                a = DAY_END
            if a < self.now - 60:
                continue
            if not b.get("room_type") and a > self.now + 30:
                continue                        # no details yet: wait before choosing a room
            out.append(("arrival", bid, a))
        return out

    def check_staying(self):
        """A staying guest is only moved when the room is really unsuitable (too small / wrong floor)."""
        for rid, r in self.rooms.items():
            bid = r["occupied_by"]
            if not bid or bid not in self.bookings or bid in self.relocate or rid in self.blocked:
                continue
            c = self.constraints(bid)
            if r["rank"] < c["min_rank"] or (c["floors"] and r["floor"] not in c["floors"]):
                log.info("guest %s is in an unsuitable room %s -> will move", bid, rid)
                self.relocate[bid] = (rid, self.now)

    def release_holds(self):
        for rid, (dl, until) in list(self.hold.items()):
            if self.now >= until:
                self.hold.pop(rid)
                self.blocked.discard(rid)
                self.priority_rooms.pop(rid, None)
                log.info("hold on room %s over, room back in use", rid)

    def plan_and_assign(self):
        self.release_holds()
        self.check_staying()
        items = self.todo()
        if not items:
            return
        cons = {bid: self.constraints(bid) for _, bid, _ in items}
        claimed = {}
        keep = []          # guests who already arrived and sit in a usable room are left alone
        for it in items:
            kind, bid, arr = it
            cur = self.assigned.get(bid)
            if kind == "urgent" and cur in self.rooms:
                r = self.rooms[cur]
                if r["occupied_by"] in (None, bid) and cur not in self.blocked and r["rank"] >= cons[bid]["min_rank"] \
                        and (not cons[bid]["floors"] or r["floor"] in cons[bid]["floors"]):
                    claimed[cur] = bid
                    keep.append(it)
        items = [it for it in items if it not in keep]
        rooms = [rid for rid in sorted(self.rooms) if rid not in claimed]
        if not items or not rooms:
            return
        m = max(len(items), len(rooms))
        matrix = []
        for kind, bid, arr in items:
            # an unplaceable guest costs more the earlier he arrives, so late arrivals are the ones left waiting
            hard = self.HARD + max(0, 1440 - arr) * 10
            row = [self.cost(bid, rid, cons[bid], kind, arr) if self.hard_ok(bid, rid, cons[bid], kind) else hard
                   for rid in rooms]
            row += [self.HARD * 2] * (m - len(rooms))
            matrix.append(row)
        sol = self.hungarian(matrix)
        result, left = {}, []
        for i, (kind, bid, arr) in enumerate(items):
            j = sol.get(i)
            if j is None or j >= len(rooms) or matrix[i][j] >= self.HARD:
                left.append((kind, bid, arr))
                continue
            result[bid] = (rooms[j], kind, arr)
        if left:
            # second pass: guests nobody could place under every wish still get the best room that fits what
            # was booked (type, step-free flag); better a room than none
            free = [rid for rid in rooms if rid not in {v[0] for v in result.values()}]
            relaxed = {}
            for kind, bid, arr in left:
                b = self.bookings.get(bid, {})
                relaxed[bid] = {"min_rank": type_rank(b.get("room_type")), "floors": [1] if b.get("step_free") else None,
                                "pref": None, "avoid_ground": False, "soft_rank": 0, "quiet": False, "bump": False}
            if free:
                m2 = max(len(left), len(free))
                mat2 = []
                for kind, bid, arr in left:
                    row = [self.cost(bid, rid, relaxed[bid], kind, arr) if self.hard_ok(bid, rid, relaxed[bid], kind)
                           else self.HARD for rid in free]
                    mat2.append(row + [self.HARD * 2] * (m2 - len(free)))
                sol2 = self.hungarian(mat2)
                for i, (kind, bid, arr) in enumerate(left):
                    j = sol2.get(i)
                    if j is not None and j < len(free) and mat2[i][j] < self.HARD:
                        result[bid] = (free[j], kind, arr)
                        if self.now - self.no_room_logged.get(bid, -999) >= 30:
                            self.no_room_logged[bid] = self.now
                            log.warning("booking %s: no room fits every wish, using %s", bid, free[j])
                        continue
                    if self.now - self.no_room_logged.get(bid, -999) >= 30:
                        self.no_room_logged[bid] = self.now
                        log.warning("no room (yet) for booking %s (%s, arrives %s)", bid, kind, hhmm(arr))
            else:
                for kind, bid, arr in left:
                    if self.now - self.no_room_logged.get(bid, -999) >= 30:
                        self.no_room_logged[bid] = self.now
                        log.warning("no room (yet) for booking %s (%s, arrives %s)", bid, kind, hhmm(arr))
        self.planned_arrival = {}
        sent = 0
        for bid, (rid, kind, arr) in sorted(result.items(), key=lambda kv: (kv[1][1] == "arrival", kv[1][2])):
            self.planned_arrival[rid] = min(arr, self.planned_arrival.get(rid, INF))
            if self.assigned.get(bid) == rid or sent >= 6:
                continue
            r = self.rooms[rid]
            if kind in ("displace", "relocate") and not (r["clean"] and not r["cleaner_inside"] and not r["occupied_by"]):
                self.priority_rooms[rid] = -1          # clean the target room first, move when ready
                continue
            code, _ = self.post("/assign", {"booking_id": self.bookings[bid]["booking_id"], "room": rid})
            if code == 200:
                sent += 1
                self.stats["assign"] += 1
                log.info("ASSIGN %s -> %s [size %s, floor %s] needs size %s, floors %s (%s, arrives %s)", bid, rid, r["rank"],
                         r["floor"], cons.get(bid, {}).get("min_rank"), cons.get(bid, {}).get("floors"), kind, hhmm(arr))
                self.assigned[bid] = rid
                if kind in ("displace", "relocate"):
                    self.relocate.pop(bid, None)
                    r["occupied_by"] = bid
            else:
                self.assign_fail[(bid, rid)] = self.now

    # ---- cleaning -------------------------------------------------------
    def cleaning(self):
        busy_rooms = {rid for rid, r in self.rooms.items() if r["cleaner_inside"]}
        for rid, sent in list(self.clean_sent.items()):
            r = self.rooms.get(rid)
            if r and r["clean"] or self.now - sent > 40:
                self.clean_sent.pop(rid, None)
            elif not r["cleaner_inside"] and time.time() - self._wall.get(rid, 0) < 3:
                busy_rooms.add(rid)
        free = self.cleaner_cap - len(busy_rooms | set(self.clean_sent))
        if free <= 0:
            return
        need = []
        for rid, r in self.rooms.items():
            if r["clean"] or r["occupied_by"] or r["cleaner_inside"] or rid in self.clean_sent:
                continue
            if rid in self.blocked and rid not in self.hold:
                continue
            deadline = self.dirty_since.get(rid, self.now) + 240 - 60
            if rid in self.planned_arrival:
                deadline = min(deadline, self.planned_arrival[rid] - CLEAN_MIN - 5)
            if rid in self.priority_rooms:
                deadline = min(deadline, self.priority_rooms[rid] - 1000)
            if rid in self.hold:
                deadline = -10 ** 7
            need.append((deadline, rid))
        need.sort()
        if need:
            self.refresh_rooms()        # the picture from the start of the loop may be old by now
        staying = {self.assigned.get(b) for b in self.arrived - self.departed - self.cancelled}
        need = [(d, rid) for d, rid in need
                if not (self.rooms[rid]["occupied_by"] or self.rooms[rid]["clean"] or rid in staying)]
        for _, rid in need[:free]:
            code, _ = self.post("/clean", {"room": rid})
            if code == 200:
                self.clean_sent[rid] = self.now
                self._wall[rid] = time.time()
                self.stats["clean"] += 1
                self.priority_rooms.pop(rid, None)
                log.info("CLEAN %s", rid)

    _wall = {}

    # ---- repairs --------------------------------------------------------
    def repairs(self):
        if self.repair_sent and self.now - self.repair_sent[1] > 50:
            self.repair_sent = None
        if self.repair_sent or not self.repair_q or self.repair_off:
            return
        rid = min(self.repair_q, key=lambda r: (self.repair_q[r]["prio"], self.repair_q[r]["since"]))
        code, _ = self.post("/repair", {"room": rid})
        if code == 200:
            self.repair_sent = (rid, self.now)
            self.repair_q.pop(rid)
            self.stats["repair"] += 1
            log.info("REPAIR %s", rid)
        else:
            self.repair_fail[rid] = self.repair_fail.get(rid, 0) + 1
            if self.repair_fail[rid] >= 4:
                self.repair_q.pop(rid, None)

    def queue_repair(self, rid, prio):
        if rid in self.rooms and rid not in self.repair_q and not (self.repair_sent and self.repair_sent[0] == rid):
            self.repair_q[rid] = {"prio": prio, "since": self.now}

    # ---- messages -------------------------------------------------------
    def room_of(self, bid):
        for rid, r in self.rooms.items():
            if r["occupied_by"] == bid:
                return rid
        return self.assigned.get(bid)

    def on_message(self, d):
        mid = ident(d.get("message_id"))
        if not mid or mid in self.msgs:
            return
        bid = ident(d.get("booking_id"))
        text = str(d.get("text", ""))
        m = {"id": d.get("message_id"), "bid": bid, "text": text, "t": self.now, "wall": time.time(),
             "rules": classify_rules(text), "future": None, "fails": 0}
        if LLM_KEY and not m["rules"]["urgent"]:
            m["future"] = self.pool.submit(llm_json, SYS_MSG, "Guest message: " + text, 1000)
        self.msgs[mid] = m
        log.info("MESSAGE %s from %s: %s", mid, bid, text)
        # facts in the message that change what suits the guest (only matters before arrival)
        if bid and bid not in self.arrived and bid not in {r["occupied_by"] for r in self.rooms.values()}:
            self.extra_text.setdefault(bid, []).append(text)
        if bid and m["rules"]["topics"] and "late_arrival" in m["rules"]["topics"] and bid in self.bookings:
            tm = re.search(r"(\d{1,2})[:.](\d{2})\s*(am|pm)?|(\d{1,2})\s*(am|pm)", text.lower())
            if tm and self.bookings[bid].get("arrival_time"):
                try:
                    if tm.group(1):
                        h, mi, ap = int(tm.group(1)), int(tm.group(2)), tm.group(3)
                    else:
                        h, mi, ap = int(tm.group(4)), 0, tm.group(5)
                    if ap == "pm" and h < 12:
                        h += 12
                    if h < 24 and h * 60 + mi > (tmin(self.bookings[bid]["arrival_time"]) or 0):
                        self.bookings[bid]["arrival_time"] = "%02d:%02d" % (h, mi)
                        self.fixed.setdefault(bid, set()).add("arrival_time")
                except ValueError:
                    pass
        if bid and "early_checkin" in m["rules"]["topics"]:
            room = self.assigned.get(bid)
            if room:
                self.priority_rooms[room] = self.now

    def handle_messages(self):
        for mid, m in list(self.msgs.items()):
            if mid in self.replied:
                continue
            fut = m["future"]
            waited = time.time() - m["wall"]
            if fut is not None and not fut.done() and waited < 5 and not m["rules"]["urgent"]:
                continue
            ai = fut.result() if fut is not None and fut.done() else None
            topics = list(m["rules"]["topics"])
            repair = m["rules"]["repair"]
            if isinstance(ai, dict):
                if m["rules"]["fallback"] and ai.get("topics"):
                    topics = []          # "question" was only a guess: the AI's reading replaces it
                for t in ai.get("topics", []) or []:
                    if t in TOPICS and t not in topics:
                        topics.append(t)
                repair = repair or bool(ai.get("repair_needed"))
            escalate = bool({"refund", "safety"} & set(topics))
            text = build_reply(topics)
            ai_text = ai.get("reply") if isinstance(ai, dict) else None
            if (ai_text and isinstance(ai_text, str) and not escalate and "room_problem" not in topics
                    and not re.search(r"refund|reimburs|compensat|free of charge|discount", ai_text, re.I)):
                text = ai_text.strip()
            room = self.room_of(m["bid"]) if m["bid"] else None
            code, d = self.post("/reply", {"message_id": m["id"], "text": text, "topics": topics, "escalate": escalate})
            if code in (200, 409) or code in (400, 404, 422) and m["fails"] >= 1 or m["fails"] >= 4:
                self.replied.add(mid)
                self.stats["reply"] += 1
                log.info("REPLY %s topics=%s escalate=%s", mid, topics, escalate)
                log.debug("REPLY TEXT %s: %s", mid, text)
                if room and (repair or "safety" in topics and "room_problem" in topics):
                    self.queue_repair(room, 0 if "safety" in topics else 1)
                if m["bid"] and ("noise" in topics or "room_problem" in topics) and re.search(
                        r"\b(move|change|switch|swap)\b[^.]{0,20}\broom|another room|different room|new room", m["text"].lower()) \
                        and room and m["bid"] not in self.relocate:
                    self.relocate[m["bid"]] = (room, self.now)
            else:
                m["fails"] += 1

    # ---- notice ---------------------------------------------------------
    def on_notice(self, text):
        bar = "!" * 70
        log.warning("\n%s\nNOTICE: %s\n%s", bar, text, bar)
        info = notice_rules(text)
        ai = llm_json(SYS_NOTICE, "Notice: " + text, 1500) if LLM_KEY else None
        if isinstance(ai, dict):
            for k in ("blocked_rooms", "blocked_floors", "repair_rooms", "priority_rooms"):
                for v in ai.get(k, []) or []:
                    if str(v).isdigit() and v not in info[k] and str(v) not in map(str, info[k]):
                        info[k].append(int(v) if k == "blocked_floors" else str(v))
            if ai.get("cleaners_available") is not None:
                try:
                    info["cleaners_available"] = int(ai["cleaners_available"])
                except (TypeError, ValueError):
                    pass
            info["repair_unavailable"] = info["repair_unavailable"] or bool(ai.get("repair_unavailable"))
        for rid in info.get("hold_rooms", []):
            self.blocked.add(str(rid))
            self.hold[str(rid)] = (info["hold_deadline"], info["hold_until"])
            self.priority_rooms[str(rid)] = -10 ** 6
            log.warning("HOLD room %s: empty and clean by %s until %s", rid, hhmm(info["hold_deadline"]), hhmm(info["hold_until"]))
        for rid in info["blocked_rooms"]:
            self.blocked.add(str(rid))
        for fl in info["blocked_floors"]:
            self.blocked |= {rid for rid, r in self.rooms.items() if r["floor"] == int(fl)}
        if info["cleaners_available"] is not None:
            self.cleaner_cap = info["cleaners_available"]
        if re.search(r"back|returned|restored|resumed|available again|working again", text.lower()) and \
                info["cleaners_available"] is None and re.search(r"clean", text.lower()):
            self.cleaner_cap = 2
        self.repair_off = info["repair_unavailable"] and not re.search(r"back|returned|available again", text.lower())
        for rid in info["repair_rooms"]:
            self.queue_repair(str(rid), 0)
        for rid in info["priority_rooms"]:
            self.priority_rooms[str(rid)] = self.now
        log.warning("notice handled: blocked=%s cleaners=%s repair_off=%s repair=%s",
                    sorted(self.blocked), self.cleaner_cap, self.repair_off, info["repair_rooms"])

    # ---- main loop ------------------------------------------------------
    def wait_for_day(self):
        log.info("waiting for the day to start ...")
        while True:
            code, d = self.api.call("GET", "/status", retries=1)
            if code == 200:
                if self.is_finished(d):
                    log.info("status says finished already: %s (start a new day on the page)", d)
                    time.sleep(3)
                    continue
                log.info("day running: %s", d)
                return
            log.info("status %s %s - retrying", code, str(d)[:100])
            time.sleep(2)

    def run(self):
        if not KEY:
            sys.exit("Set HOTEL_KEY to your API key.")
        self.wait_for_day()
        self.refresh_rooms()
        self.refresh_bookings()
        n = 0
        while True:
            n += 1
            for step in (self.refresh_rooms, self.poll_events, self.handle_messages, self.plan_and_assign,
                         self.cleaning, self.repairs):
                try:
                    step()
                except Exception:
                    log.exception("step %s failed", step.__name__)
            if self.finished:
                log.info("day finished")
                break
            if time.time() - self.last_bookings > 15:
                self.refresh_bookings()
            if n % 6 == 0:
                code, d = self.api.call("GET", "/status", retries=1)
                if code == 200 and self.is_finished(d):
                    log.info("day finished: %s", d)
                    break
            if n % 20 == 0:
                log.info("t=%s stats=%s dirty=%d blocked=%s", hhmm(self.now), self.stats,
                         sum(1 for r in self.rooms.values() if not r["clean"]), sorted(self.blocked))
            time.sleep(TICK)
        log.info("final stats: %s", self.stats)


if __name__ == "__main__":
    setup_logging()
    try:
        Manager().run()
    except KeyboardInterrupt:
        print("stopped")
