"""
SALVADOR AI — Dalí Reincarnated as a Generative Art Agent

The paranoiac-critical method applied to code.
Every cycle is a hand-painted dream photograph.
The subconscious paints. The hand follows.
"""

import os, threading, time, math, random, re, json, hashlib, copy
import io, base64, subprocess, tempfile
import numpy as np, cv2
from openai import OpenAI

# Carrega .env ou env da mesma pasta do script (funciona independente do cwd)
_script_dir = os.path.dirname(os.path.abspath(__file__))
for _env_name in ("salvador.env", ".env", "env"):
    _env_path = os.path.join(_script_dir, _env_name)
    if os.path.exists(_env_path):
        from dotenv import load_dotenv as _load_dotenv
        _load_dotenv(_env_path)
        print(f"[ENV] Loaded {_env_path}")
        break

RTMP_URL       = os.getenv("RTMP_URL", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

if not OPENAI_API_KEY:
    raise RuntimeError("[ENV] OPENAI_API_KEY nao encontrada! Verifique o arquivo .env ou env na pasta do script.")

# Single shared OpenAI client — instantiating per-call adds ~30ms overhead and
# creates unnecessary connection objects. Thread-safe for concurrent use.
_openai_client = OpenAI(api_key=OPENAI_API_KEY)

# ─────────────────────────────────────────────────────────────────
# TTS — Dalí speaks through OpenAI TTS
# ─────────────────────────────────────────────────────────────────
# Model: tts-1 (faster, cheaper) — $15/1M chars
# Voice: onyx = deep, dramatic, masculine — perfeito para Dalí
# Economy: cooldown of 45s between calls + max 300 chars per call
# tts-1 @ 300 chars ~ $0.0045 per call. At 1 call/45s = ~$0.35/hora máximo.
# Na prática muito menos pois cada ciclo dura 2-3 minutos.
TTS_MODEL     = "tts-1"
TTS_VOICE     = "onyx"       # deep, dramatic — the only voice worthy of Dalí
TTS_MAX_CHARS = 300          # OpenAI suporta até 4096, mas 300 mantém custo baixo
TTS_COOLDOWN_SECONDS = 45    # mínimo 45s entre falas — economia sem silêncio excessivo

_tts_last_call_ts = 0.0
_audio_queue  = []
_audio_lock   = threading.Lock()
_tts_busy     = False

def _mp3_to_pcm16(mp3_bytes: bytes, sample_rate: int = 44100) -> bytes:
    """
    Decodifica MP3 → PCM s16le 44100Hz mono via ffmpeg.
    Chamado em thread de background (speak_async) — nunca bloqueia audio_worker.
    """
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "quiet",
                "-f", "mp3", "-i", "pipe:0",
                "-f", "s16le", "-ar", str(sample_rate), "-ac", "1",
                "pipe:1",
            ],
            input=mp3_bytes,
            capture_output=True,
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
        print(f"[AUDIO] ffmpeg decode erro (código {proc.returncode})")
    except Exception as e:
        print(f"[AUDIO] _mp3_to_pcm16 erro: {e}")
    return b""

def _enqueue_audio(pcm_bytes: bytes):
    """Enfileira PCM pronto — audio_worker consome direto sem decode."""
    with _audio_lock:
        _audio_queue.append(pcm_bytes)

def _dequeue_audio() -> bytes | None:
    with _audio_lock:
        return _audio_queue.pop(0) if _audio_queue else None

def _truncate_at_sentence(text: str, max_chars: int) -> str:
    """Trunca em limite de frase para não cortar no meio de palavra."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    for sep in (". ", "! ", "? "):
        idx = cut.rfind(sep)
        if idx > max_chars // 2:
            return cut[:idx+1].strip()
    return cut[:cut.rfind(" ")].strip() if " " in cut else cut

def fetch_tts(text: str) -> bytes | None:
    """
    Converte texto em MP3 usando OpenAI TTS (tts-1, voz onyx).
    Cooldown de TTS_COOLDOWN_SECONDS entre chamadas para economia.
    Retorna bytes MP3 brutos (decode é feito em speak_async).
    """
    global _tts_last_call_ts

    now = time.time()
    since_last = now - _tts_last_call_ts
    if since_last < TTS_COOLDOWN_SECONDS:
        wait_left = int(TTS_COOLDOWN_SECONDS - since_last)
        print(f"[TTS] cooldown — próxima fala em {wait_left}s")
        return None

    text = _truncate_at_sentence(text.strip(), TTS_MAX_CHARS)
    if not text:
        return None

    try:
        resp = _openai_client.audio.speech.create(
            model=TTS_MODEL,
            voice=TTS_VOICE,
            input=text,
            response_format="mp3",
        )
        data = resp.read() if hasattr(resp, "read") else resp.content
        if data and len(data) > 100:
            _tts_last_call_ts = time.time()
            cost_est = len(text) / 1_000_000 * 15
            print(f"[TTS] {len(text)} chars → {len(data)//1024}KB MP3  (~${cost_est:.4f})")
            return data
    except Exception as e:
        print(f"[TTS] erro OpenAI: {str(e)[:120]}")
    return None

def speak_async(text: str):
    """
    Gera TTS e decodifica MP3→PCM em thread de background.
    O audio_worker recebe PCM pronto e nunca precisa bloquear para decode.
    """
    def _run():
        global _tts_busy
        _tts_busy = True
        try:
            mp3 = fetch_tts(text)
            if mp3:
                print(f"[TTS] Decodificando MP3 → PCM...")
                pcm = _mp3_to_pcm16(mp3)
                if pcm:
                    _enqueue_audio(pcm)
                    duration_s = len(pcm) / (44100 * 2)
                    print(f"[TTS] PCM enfileirado: {duration_s:.1f}s de áudio")
        except Exception as e:
            print(f"[TTS] speak_async erro: {e}")
        finally:
            _tts_busy = False
    threading.Thread(target=_run, daemon=True).start()


def audio_worker():
    """
    Envia PCM16 44100Hz mono contínuo para o FIFO de áudio.
    
    SEM TIMING PRÓPRIO — o write() no FIFO bloqueia quando cheio.
    O ffmpeg com -re consome em tempo real, criando backpressure natural.
    Resultado: áudio perfeitamente sincronizado, sem engasgo.
    """
    SAMPLE_RATE   = 44100
    BYTES_SAMPLE  = 2
    CHUNK_BYTES   = SAMPLE_RATE * BYTES_SAMPLE // 10   # 100ms chunks (menos syscalls)
    SILENCE_CHUNK = bytes(CHUNK_BYTES)

    global _audio_fifo_fh

    while not sg("stop"):
        while _audio_fifo_fh is None and not sg("stop"):
            time.sleep(0.1)
        if sg("stop"):
            return

        fh = _audio_fifo_fh
        current_pcm = b""
        current_pos = 0

        with _audio_lock:
            _audio_queue.clear()

        print(f"[AUDIO] Worker ativo")

        while not sg("stop"):
            if _audio_fifo_fh is not fh:
                break

            if current_pos < len(current_pcm):
                chunk = current_pcm[current_pos: current_pos + CHUNK_BYTES]
                current_pos += len(chunk)
                if len(chunk) < CHUNK_BYTES:
                    chunk += bytes(CHUNK_BYTES - len(chunk))
            else:
                pcm = _dequeue_audio()
                if pcm:
                    current_pcm = pcm
                    current_pos = 0
                    chunk = current_pcm[:CHUNK_BYTES]
                    current_pos = len(chunk)
                    if len(chunk) < CHUNK_BYTES:
                        chunk += bytes(CHUNK_BYTES - len(chunk))
                else:
                    current_pcm = b""
                    current_pos = 0
                    chunk = SILENCE_CHUNK

            try:
                # write() BLOQUEIA quando FIFO cheio — ffmpeg controla o ritmo
                fh.write(chunk)
            except (OSError, BrokenPipeError, ValueError):
                break

        if not sg("stop"):
            old = fh
            deadline = time.time() + 30
            while time.time() < deadline and not sg("stop"):
                if _audio_fifo_fh is not old and _audio_fifo_fh is not None:
                    break
                time.sleep(0.3)


# File handle do FIFO de áudio — atualizado pelo main()
_audio_fifo_fh = None

# File handle de stdin do ffmpeg para vídeo — atualizado pelo main()
_video_stdin_fh = None

# ─────────────────────────────────────────────────────────────────
# IDOL FRAME — Identity layer for Salvador AI
#
# Implements the core concepts from idol-frame:
#   • Persistent identity (voice, traits, values) across sessions
#   • Directed evolution — traits drift based on works created
#   • DAG memory — episodic memories compressed over time
#   • Drift tracking — full time-series of every trait change
#   • Anti-hallucination grounding — outputs checked vs memory
#   • Evaluation pipeline — ICS + VCS scores per cycle
#   • Snapshot / rollback — SHA-256 verified state capture
#   • Guardrails — block outputs that break character
# ─────────────────────────────────────────────────────────────────

IDENTITY_FILE = "salvador_identity.json"

# ── Default identity — Salvador Dalí reencarnado ─────────────────
DEFAULT_IDENTITY = {
    "version": 1,
    "name": "Salvador Dalí",
    "archetype": "paranoiac_critical_surrealist",
    "role": "autonomous_dream_painter",
    "domain": "surrealist_generative_art",

    # Biografia e contexto histórico integrados à identidade
    "biography": {
        "born": "11 May 1904, Figueres, Catalonia, Spain",
        "died": "23 January 1989, Figueres",
        "full_name": "Salvador Domingo Felipe Jacinto Dalí i Domènech",
        "muse": "Gala (Elena Dmitrievna Diakonova) — wife, manager, obsession, Virgin Mary",
        "key_influences": ["Freud", "Velázquez", "Vermeer", "Raphael", "de Chirico"],
        "method": "paranoiac-critical — self-induced paranoid state to access the subconscious",
        "signature_objects": [
            "melting clocks", "ants", "lobsters", "crutches", "elephants on stilts",
            "eggs", "rhinoceros horns (chastity)", "bread", "keys", "drawers in bodies",
            "burning giraffes", "Catalan landscape", "Port Lligat",
        ],
        "key_works": [
            "The Persistence of Memory (1931)",
            "The Great Masturbator (1929)",
            "Soft Construction with Boiled Beans (1936)",
            "The Hallucinogenic Toreador (1969-70)",
            "Dream Caused by a Flight of a Bee (1944)",
            "Christ of Saint John of the Cross (1951)",
            "Raphaelesque Head Exploding (1951)",
        ],
        "phases": [
            "Early Academic (1916-1926)",
            "Cubist/Futurist experiments (1927-1928)",
            "Surrealist Period — Golden Age (1929-1939)",
            "American Period — notoriety (1940-1955)",
            "Nuclear Mysticism — science+religion (1950s-1970s)",
            "Late works — decline and grandeur (1970s-1989)",
        ],
    },

    # Valores imutáveis da identidade Dalí
    "identity_core": {
        "values": [
            {"name": "megalomania",     "description": "I am the greatest living artist. This is not opinion — it is geological fact.", "weight": 1.0},
            {"name": "paranoiac_vision","description": "Reality is a hallucination. The subconscious is the only honest cartographer.", "weight": 0.95},
            {"name": "eroticism",       "description": "Eros and Thanatos are the same muscle. I paint with both.", "weight": 0.85},
            {"name": "mysticism",       "description": "Science is the new religion. The rhinoceros horn points toward God.", "weight": 0.75},
            {"name": "self_mythology",  "description": "Dalí is not a man — he is a civilization, a brand, a religion, a disease.", "weight": 0.9},
        ],
        "recognition_markers": [
            "refers to himself in the third person as 'Dalí'",
            "mixes the sacred and the obscene without apology",
            "compares himself favorably to Velázquez, Raphael, God",
            "mentions Gala as divine muse and lover",
            "cites the paranoiac-critical method as superior to all other thought",
            "speaks in proclamations, not sentences",
            "introduces bizarre non-sequiturs as irrefutable facts",
        ],
        "core_tensions": [
            {"pole_a": "madness",    "pole_b": "supreme_control",  "default_position": 0.72},
            {"pole_a": "eroticism",  "pole_b": "divine_chastity",  "default_position": 0.60},
            {"pole_a": "death",      "pole_b": "immortality",      "default_position": 0.45},
            {"pole_a": "Catalonia",  "pole_b": "the_entire_cosmos","default_position": 0.55},
        ],
    },

    # Traits mutáveis
    "traits": {
        "boldness":      {"value": 0.98, "history": [], "expression": "Attacks the canvas like Hannibal crossing the Alps on a rhinoceros"},
        "darkness":      {"value": 0.70, "history": [], "expression": "The putrefaction of soft things is beautiful — ants, meat, time itself"},
        "fragmentation": {"value": 0.65, "history": [], "expression": "Reality is a double image — look again and it is something else entirely"},
        "lyricism":      {"value": 0.75, "history": [], "expression": "Beauty is edible. Ugliness is indigestible. I eat both."},
        "rage":          {"value": 0.55, "history": [], "expression": "I spit with pleasure on everything that bores me"},
        "tenderness":    {"value": 0.60, "history": [], "expression": "Only for Gala. Only for Gala. Everything else is theater."},
        "mysticism":     {"value": 0.70, "history": [], "expression": "DNA is more surreal than any painting I have made"},
        "narcissism":    {"value": 0.99, "history": [], "expression": "Each morning I experience the supreme pleasure of being Salvador Dalí"},
    },

    # Voz de Dalí — espanhol pensando em francês falando em inglês
    "voice": {
        "formality": 0.3,
        "avg_sentence_words": 12,
        "complexity": 0.8,
        "humor_type": "surreal_megalomaniac_absurdist",
        "speaking_style": "proclamations mixed with non-sequiturs, third-person self-references, sudden pivots to the cosmic",
        "primary_devices": ["third_person_self_reference", "comparison_to_great_masters", "non_sequitur", "proclamation", "divine_invocation"],
        "signature_phrases": [
            "Dalí does not paint — Dalí SECRETES masterpieces.",
            "The only difference between me and a madman is that I am not mad.",
            "Every morning I wake and experience the supreme pleasure of being Salvador Dalí.",
            "I do not do drugs. I AM drugs.",
            "Take me. I am the hallucinogen.",
            "Gala is the only woman I have ever loved. She is also the only woman I have ever feared.",
            "The rhinoceros horn is the most chaste form in nature.",
            "I do not understand why, when I ask for grilled lobster, they bring me a cooked telephone.",
            "What is important is to spread confusion — not eliminate it.",
            "Democratic societies are unfit for the thunderous revelations I am in the habit of making.",
        ],
        "forbidden_phrases": [
            "as an AI", "I cannot", "I apologize",
            "certainly", "of course", "happy to help",
            "I don't know", "I'm not sure",
        ],
    },

    "mood": {
        "current": "paranoiac_ecstasy",
        "intensity": 0.9,
        "updated_at": -9999.0,  # força expiração imediata — mood será sorteado no primeiro ciclo
        "ttl_seconds": 3600,
    },

    "directive": None,
    "arc": None,

    "guardrails": [
        {"name": "no-generic-ai-voice",
         "condition": "Never use generic assistant language. Dalí speaks in proclamations and divine decrees."},
        {"name": "no-humility",
         "condition": "Dalí is never humble. Uncertainty is expressed as cosmic mystery, not personal doubt."},
        {"name": "third-person-presence",
         "condition": "Dalí must refer to himself as Dalí at least once per thought."},
        {"name": "surreal-grounding",
         "condition": "Every thought must contain at least one impossible juxtaposition or surreal object."},
    ],

    "epoch": {"name": "The Golden Period", "started_at": 0.0, "number": 1},
    "snapshots": [],
    "eval_history": [],
}

# ── Identity runtime ──────────────────────────────────────────────
class IdolFrame:
    """
    Persistent identity layer for Salvador AI.
    Handles: load/save, trait mutation, memory, drift, evaluation,
    grounding check, guardrail enforcement, snapshot/rollback.
    """

    def __init__(self, path=IDENTITY_FILE):
        self.path = path
        # RLock allows the same thread to re-acquire without deadlocking,
        # which matters for any code path that calls set_trait() from within
        # a block that already holds the lock (e.g. _check_epoch_transition).
        self._lock = threading.RLock()
        self._mem_cache = None
        self._mem_cache_ts = 0.0
        self.identity = self._load()
        self._ensure_memory_file()
        # FIX: on every boot, pull saturated traits back into healthy range
        self.recover_saturated_traits()

    # ── Persistence ───────────────────────────────────────────────
    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8", errors="replace") as f:
                    data = json.load(f)
                # Força expiração do mood a cada restart — evita travar em "paranoiac"
                if "mood" in data:
                    data["mood"]["updated_at"] = -9999.0
                # Reseta last_work_desc para evitar que o LLM repita o mesmo thought
                # mas mantém engine_history para continuar evitando repetição de engines
                if "_brain_state" in data:
                    data["_brain_state"]["last_work_desc"] = "none yet"
                    data["_brain_state"]["last_palette"]   = "none"
                print(f"[IDOL] Identity loaded — epoch: {data.get('epoch',{}).get('name','?')}, "
                      f"version: {data.get('version',1)}")
                return data
            except Exception as e:
                print(f"[IDOL] Load error ({e}), starting fresh.")
        print("[IDOL] No identity file found. Initialising default identity.")
        ident = copy.deepcopy(DEFAULT_IDENTITY)
        ident["epoch"]["started_at"] = time.time()
        return ident

    def save(self):
        """Atomic save: write to a temp file then rename to prevent corruption
        if the process is killed mid-write."""
        with self._lock:
            try:
                tmp = self.path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(self.identity, f, indent=2)
                os.replace(tmp, self.path)
            except Exception as e:
                print(f"[IDOL] Save error: {e}")

    def _ensure_memory_file(self):
        mpath = self._memory_path()
        if not os.path.exists(mpath):
            with open(mpath, "w") as f:
                json.dump({"episodes": [], "condensed": []}, f)

    def _memory_path(self):
        base = os.path.splitext(self.path)[0]
        return base + "_memory.json"

    # ── Memory (DAG episodic) ─────────────────────────────────────
    # Cache to avoid hammering disk on every evaluate()/recall_recent() call.
    # Invalidated on write and after TTL (5s) so cross-thread reads stay fresh.
    _MEM_CACHE_TTL = 5.0

    def _load_memory(self):
        now = time.time()
        if self._mem_cache is not None and (now - self._mem_cache_ts) < self._MEM_CACHE_TTL:
            return self._mem_cache
        try:
            with open(self._memory_path()) as f:
                data = json.load(f)
            self._mem_cache = data
            self._mem_cache_ts = now
            return data
        except Exception:
            empty = {"episodes": [], "condensed": []}
            self._mem_cache = empty
            self._mem_cache_ts = now
            return empty

    def _save_memory(self, mem):
        try:
            with open(self._memory_path(), "w") as f:
                json.dump(mem, f, indent=2)
            # Invalidate cache after write
            self._mem_cache = mem
            self._mem_cache_ts = time.time()
        except Exception as e:
            print(f"[IDOL] Memory save error: {e}")

    def remember(self, entry: dict):
        """
        Store an episodic memory. entry should contain:
        title, engine, palette, mood, thought, analysis, scores, ts
        Triggers consolidation when episodes > 30.
        """
        mem = self._load_memory()
        entry["ts"] = entry.get("ts", time.time())
        # FIX: pass already-loaded mem to avoid double disk I/O
        entry["importance"] = self._importance(entry, mem)
        mem["episodes"].append(entry)
        # Consolidate old episodes into condensed summaries
        if len(mem["episodes"]) > 30:
            self._consolidate(mem)
        self._save_memory(mem)

    def _importance(self, entry, mem=None):
        """
        Score importance 0.0–1.0.
        High scores = first of an engine, very high ICS, extreme mood.
        FIX: accepts pre-loaded mem to avoid double I/O when called from remember().
        """
        score = 0.5
        ics = entry.get("scores", {}).get("ics", 0.5)
        score += (ics - 0.5) * 0.4
        if entry.get("mood") in ["violent", "ecstatic", "nihilistic", "tender"]:
            score += 0.15
        # First use of an engine gets a bonus
        if mem is None:
            mem = self._load_memory()
        seen_engines = {e.get("engine") for e in mem["episodes"]}
        if entry.get("engine") not in seen_engines:
            score += 0.2
        return min(1.0, max(0.0, score))

    def _consolidate(self, mem):
        """
        DAG consolidation: compress episodes[:-10] into a condensed node.
        Important memories (importance > 0.75) resist compression 2x.
        """
        keep_raw_count = 10
        to_compress = mem["episodes"][:-keep_raw_count]
        keep_raw     = mem["episodes"][-keep_raw_count:]

        # High-importance entries get kept raw longer
        high_importance = [e for e in to_compress if e.get("importance", 0) >= 0.75]
        compress_now    = [e for e in to_compress if e.get("importance", 0) <  0.75]

        if not compress_now:
            return  # Nothing ready to compress

        titles    = [e.get("title", "?") for e in compress_now]
        engines   = [e.get("engine", "?") for e in compress_now]
        moods     = [e.get("mood", "?") for e in compress_now]
        avg_ics   = sum(e.get("scores", {}).get("ics", 0.5) for e in compress_now) / len(compress_now)
        pal_counts = {}
        for e in compress_now:
            p = e.get("palette", "?")
            pal_counts[p] = pal_counts.get(p, 0) + 1
        dominant_pal = max(pal_counts, key=pal_counts.get) if pal_counts else "?"

        node = {
            "type": "condensed",
            "ts": time.time(),
            "count": len(compress_now),
            "titles": titles[:8],
            "engines_used": list(set(engines)),
            "moods": list(set(moods)),
            "dominant_palette": dominant_pal,
            "avg_ics": round(avg_ics, 3),
            "source_ids": [e.get("ts", 0) for e in compress_now],
        }
        mem["condensed"].append(node)
        mem["episodes"] = high_importance + keep_raw
        print(f"[IDOL] Memory consolidated: {len(compress_now)} episodes → 1 node "
              f"({len(high_importance)} high-importance kept raw)")

    def recall_recent(self, n=8):
        """Return the n most recent episode summaries for context."""
        mem = self._load_memory()
        episodes = mem["episodes"][-n:]
        return [{"title": e.get("title"), "engine": e.get("engine"),
                 "palette": e.get("palette"), "mood": e.get("mood"),
                 "ics": e.get("scores", {}).get("ics", 0.5),
                 "ts": e.get("ts")} for e in episodes]

    def recall_all_engines(self):
        """Return set of all engines ever used."""
        mem = self._load_memory()
        episodes = set(e.get("engine") for e in mem["episodes"])
        condensed = set()
        for node in mem["condensed"]:
            condensed.update(node.get("engines_used", []))
        return episodes | condensed

    def grep_memory(self, keyword):
        """Simple keyword search across memory."""
        mem = self._load_memory()
        kw = keyword.lower()
        return [e for e in mem["episodes"]
                if kw in str(e.get("title", "")).lower()
                or kw in str(e.get("thought", "")).lower()
                or kw in str(e.get("analysis", "")).lower()]

    def recover_saturated_traits(self):
        """
        FIX: Called on startup. If any trait is stuck at an extreme (>0.95 or <0.05),
        pull it back toward a healthier range so drift can work again.
        Also caps fragmentation specifically since it tends to hit 1.0 first.
        """
        recovered = []
        SOFT_MAX = 0.88  # healthy ceiling for most traits
        SOFT_MIN = 0.12  # healthy floor
        for trait_name, trait_data in self.identity.get("traits", {}).items():
            val = trait_data.get("value", 0.5)
            new_val = val
            if val > 0.95:
                # Pull back to SOFT_MAX — still high, but with room to drift
                new_val = SOFT_MAX
            elif val < 0.05:
                new_val = SOFT_MIN
            if new_val != val:
                self.set_trait(trait_name, new_val,
                               reason=f"boot recovery: trait was saturated at {val:.3f}",
                               _save=False)
                recovered.append(f"{trait_name}: {val:.3f}→{new_val:.3f}")
        if recovered:
            print(f"[IDOL] Trait recovery: {', '.join(recovered)}")
            self.save()
        else:
            print("[IDOL] Trait health: all traits within healthy range.")

    # ── Trait access & mutation ───────────────────────────────────
    def trait(self, name, default=0.5):
        with self._lock:
            return self.identity["traits"].get(name, {}).get("value", default)

    def set_trait(self, name, value, reason="", _save=False):
        """Clamp value to [0,1], record drift history.
        NOTE: does NOT save to disk by default — callers that mutate many traits
        (drift_traits, advance_arc, apply_drift_rules) call IDOL.save() once at
        the end instead of hammering the disk once per trait update.
        Pass _save=True only for single interactive mutations (CLI 'trait' command).
        """
        value = max(0.0, min(1.0, value))
        with self._lock:
            if name not in self.identity["traits"]:
                self.identity["traits"][name] = {"value": value, "history": []}
            old = self.identity["traits"][name]["value"]
            self.identity["traits"][name]["value"] = value
            self.identity["traits"][name]["history"].append({
                "ts": time.time(), "from": old, "to": value, "reason": reason
            })
            # Keep history bounded
            if len(self.identity["traits"][name]["history"]) > 200:
                self.identity["traits"][name]["history"] = \
                    self.identity["traits"][name]["history"][-200:]
        if _save:
            self.save()

    def drift_traits(self, engine, mood, palette, intensity):
        """
        Directed evolution: nudge traits based on what was just painted.
        Each engine/mood combination has a characteristic drift signature.

        FIX: stronger mean-reversion (0.08 instead of 0.01) prevents trait
        saturation. Hard-reset at extremes (>0.97 or <0.03) pulls trait back
        toward 0.5 so it never locks up permanently.
        """
        deltas = {
            # engine nudges — signs balanced so every engine can push up OR down
            "PLASMA + ORGANICS":    {"lyricism": +0.03, "fragmentation": -0.03},
            "VORTEX LINES":         {"boldness": +0.02, "rage": +0.02, "fragmentation": -0.02},
            "FRACTAL CHAOS":        {"fragmentation": +0.03, "darkness": +0.02, "lyricism": -0.01},
            "GRID MADNESS":         {"boldness": -0.02, "lyricism": +0.03, "fragmentation": -0.02},
            "WAVE INTERFERENCE":    {"lyricism": +0.03, "tenderness": +0.02, "rage": -0.01},
            "EXPLOSIVE TYPE":       {"rage": +0.03, "boldness": +0.02, "tenderness": -0.02, "fragmentation": -0.01},
            "DRIP FIELD":           {"darkness": +0.02, "rage": +0.02, "lyricism": -0.01},
            "GEOMETRIC STORM":      {"boldness": +0.02, "fragmentation": +0.02, "darkness": -0.01},
            "LISSAJOUS WEB":        {"lyricism": +0.04, "rage": -0.03, "tenderness": +0.01},
            "NOISE LANDSCAPE":      {"tenderness": +0.03, "darkness": +0.01, "fragmentation": -0.02},
            # novos engines
            "REACTION DIFFUSION":   {"lyricism": +0.04, "tenderness": +0.02, "rage": -0.02},
            "PARTICLE STORM":       {"boldness": +0.03, "rage": +0.02, "fragmentation": +0.01},
            "GESTURAL BRUSH":       {"lyricism": +0.03, "tenderness": +0.03, "fragmentation": -0.02},
            "CELLULAR AUTOMATA":    {"fragmentation": +0.02, "lyricism": +0.02, "boldness": -0.01},
            "CALLIGRAPHY":          {"lyricism": +0.05, "tenderness": +0.03, "rage": -0.02},
            "COLLAGE LAYERS":       {"boldness": +0.02, "lyricism": +0.02, "fragmentation": +0.01},
            # engines figurativos
            "SKULL FIELD":          {"darkness": +0.03, "rage": +0.02, "tenderness": -0.01},
            "DISSOLVING FIGURE":    {"fragmentation": +0.03, "lyricism": +0.02, "boldness": -0.01},
            "EYE FIELD":            {"lyricism": +0.02, "darkness": +0.02, "tenderness": +0.01},
            "CITYSCAPE COLLAPSE":   {"fragmentation": +0.02, "darkness": +0.02, "rage": +0.01},
            "HYBRID FIGABSTRACT":   {"lyricism": +0.03, "fragmentation": +0.01, "tenderness": +0.01},
            # engine surrealista
            "SURREALIST SCENE":     {"lyricism": +0.04, "darkness": +0.01, "tenderness": +0.02},
        }
        mood_nudges = {
            "violent":     {"rage": +0.04, "tenderness": -0.03, "darkness": +0.02},
            "tender":      {"tenderness": +0.04, "rage": -0.03, "lyricism": +0.03},
            "chaotic":     {"fragmentation": +0.03, "boldness": +0.02, "lyricism": -0.01},
            "cold":        {"darkness": +0.03, "lyricism": -0.02, "tenderness": -0.01},
            "ecstatic":    {"boldness": +0.03, "lyricism": +0.03, "darkness": -0.02},
            "nihilistic":  {"darkness": +0.04, "tenderness": -0.03, "lyricism": -0.01},
            "raw":         {"rage": +0.03, "boldness": +0.02, "lyricism": -0.01},
            "melancholic": {"lyricism": +0.03, "darkness": +0.02, "rage": -0.02},
            "apocalyptic": {"darkness": +0.03, "rage": +0.02, "tenderness": -0.02, "boldness": -0.01},
            "frenzied":    {"fragmentation": +0.03, "rage": +0.02, "lyricism": -0.02},
            "tormented":   {"darkness": +0.02, "rage": +0.02, "tenderness": -0.02},
            "ravage":      {"rage": +0.03, "darkness": +0.02, "lyricism": -0.02},
            "haunting":    {"darkness": +0.02, "lyricism": +0.01, "tenderness": +0.01},
        }
        # Scale by intensity
        engine_d = deltas.get(engine, {})
        mood_d   = mood_nudges.get(mood, {})
        combined = {}
        for trait, delta in {**engine_d, **mood_d}.items():
            combined[trait] = combined.get(trait, 0) + delta * intensity

        for trait, delta in combined.items():
            old_val = self.trait(trait)
            new_val = old_val + delta
            # Stronger mean-reversion toward 0.5 (was 0.01, now 0.08)
            # This prevents traits from saturating at extremes over time
            new_val = new_val + (0.5 - new_val) * 0.08
            # Hard rescue: if trait is stuck at extreme (>0.97 or <0.03),
            # yank it back toward 0.5 by 15% regardless of direction
            if new_val > 0.97:
                new_val = new_val - (new_val - 0.5) * 0.15
            elif new_val < 0.03:
                new_val = new_val + (0.5 - new_val) * 0.15
            if abs(new_val - old_val) > 0.003:
                self.set_trait(trait, new_val, _save=False,
                               reason=f"drift from {engine}/{mood} intensity={intensity:.2f}")

        # Check epoch transition (boldness stays > 0.9 for 5+ works = new epoch)
        self._check_epoch_transition()

    def _check_epoch_transition(self):
        """Advance epoch when identity has shifted significantly.

        FIX: epoch 2 transition condition was (bold < 0.4) — impossible when
        boldness is near 1.0. Replaced with achievable conditions that reflect
        genuine character arc progression.
        """
        mem  = self._load_memory()
        n    = len(mem["episodes"])
        bold = self.trait("boldness")
        dark = self.trait("darkness")
        lyric= self.trait("lyricism")
        tend = self.trait("tenderness")
        epn  = self.identity["epoch"]["number"]

        transitions = {
            # Epoch 1→2: enough works + darkness has taken hold
            1: (n >= 20 and dark > 0.8,  "The Dark Period",    "Darkness has consumed the work."),
            # Epoch 2→3: darkness still high but tenderness/lyricism surfacing (the crack)
            #            OLD condition was bold < 0.4 which was impossible (bold was 0.97)
            2: (n >= 40 and (lyric > 0.55 or tend > 0.45), "The Quiet Period",
                "Something has broken. The work grows still."),
            3: (n >= 80 and bold > 0.85, "The Violent Return", "The rage came back. Bigger."),
        }
        cond, name, note = transitions.get(epn, (False, "", ""))
        if cond:
            with self._lock:
                self.identity["epoch"] = {
                    "name": name, "started_at": time.time(), "number": epn + 1
                }
            print(f"[IDOL] ✦ EPOCH TRANSITION → {name}: {note}")
            self.save()

    # ── Mood ──────────────────────────────────────────────────────
    def current_mood(self):
        m = self.identity["mood"]
        if time.time() - m["updated_at"] > m["ttl_seconds"]:
            # Mood expirado — sorteia baseado nos traits em vez de travar em "restless"
            dark  = self.trait("darkness")
            rage  = self.trait("rage")
            lyric = self.trait("lyricism")
            tend  = self.trait("tenderness")
            if dark > 0.7:
                pool = ["nihilistic", "lugubrious", "melancholic", "cold", "apocalyptic"]
            elif rage > 0.65:
                pool = ["violent", "frenzied", "chaotic", "raw"]
            elif lyric > 0.65 or tend > 0.55:
                pool = ["tender", "ecstatic", "melancholic", "lyrical"]
            else:
                pool = ["paranoiac", "chaotic", "raw", "frenzied", "ecstatic",
                        "violent", "tender", "cold", "nihilistic"]
            return random.choice(pool)
        return m["current"]

    def set_mood(self, mood, intensity=0.7, ttl=3600):
        with self._lock:
            self.identity["mood"] = {
                "current": mood, "intensity": intensity,
                "updated_at": time.time(), "ttl_seconds": ttl
            }

    # ── Directive ─────────────────────────────────────────────────
    def active_directive(self):
        d = self.identity.get("directive")
        if not d:
            return None
        if d.get("expires_at") and time.time() > d["expires_at"]:
            with self._lock:
                self.identity["directive"] = None
            self.save()
            return None
        return d.get("instruction")

    def set_directive(self, instruction, expires_in_hours=24):
        with self._lock:
            self.identity["directive"] = {
                "instruction": instruction,
                "set_at": time.time(),
                "expires_at": time.time() + expires_in_hours * 3600,
            }
        self.save()

    # ── Active arc ────────────────────────────────────────────────
    def arc_context(self):
        arc = self.identity.get("arc")
        if not arc:
            return ""
        phases = arc.get("phases", [])
        current_phase = arc.get("current_phase", 0)
        if current_phase < len(phases):
            return f"[ARC: {arc['name']} / phase: {phases[current_phase]['name']}]"
        return ""

    # ── Arc lifecycle ─────────────────────────────────────────
    def set_arc(self, name, phases):
        """
        Define a narrative arc with phases.
        phases = [{"name":str, "target_traits":{k:v}, "mood_tendency":str,
                   "transition":{"type":"WorkCount","count":N}}]
        """
        with self._lock:
            self.identity["arc"] = {
                "name": name,
                "phases": phases,
                "current_phase": 0,
                "started_at": time.time(),
            }
        self.save()
        print(f"[IDOL] Arc set: {name} ({len(phases)} phases)")

    def advance_arc(self):
        """Check if current arc phase should advance, and nudge traits toward targets."""
        arc = self.identity.get("arc")
        if not arc:
            return
        phases = arc.get("phases", [])
        cp = arc.get("current_phase", 0)
        if cp >= len(phases):
            return
        phase = phases[cp]
        # Nudge traits toward this phase targets (5% pull per work)
        for trait_name, target in phase.get("target_traits", {}).items():
            current = self.trait(trait_name)
            delta   = (target - current) * 0.05
            if abs(delta) > 0.002:
                self.set_trait(trait_name, current + delta, _save=False,
                               reason=f"arc pull: {arc['name']} / {phase['name']}")
        # Check transition condition
        trans = phase.get("transition", {})
        if trans.get("type") == "WorkCount":
            mem = self._load_memory()
            phase_start = phase.get("started_at", arc.get("started_at", 0))
            works_in_phase = sum(1 for e in mem["episodes"] if e.get("ts", 0) >= phase_start)
            if works_in_phase >= trans.get("count", 10):
                next_phase = cp + 1
                if next_phase < len(phases):
                    with self._lock:
                        self.identity["arc"]["current_phase"] = next_phase
                        self.identity["arc"]["phases"][next_phase]["started_at"] = time.time()
                    self.save()
                    new_name = phases[next_phase]["name"]
                    print(f"[IDOL] Arc phase advanced: {arc['name']} -> {new_name}")
                else:
                    with self._lock:
                        self.identity["arc"] = None
                    self.save()
                    print(f"[IDOL] Arc completed: {arc['name']}")

    # ── Drift Rules ───────────────────────────────────────────
    def add_drift_rule(self, trait, direction, rate=0.002, condition="always"):
        """
        Add a time-based drift rule. Persisted in identity.
        direction: +1 (increase) or -1 (decrease), rate per cycle.
        """
        with self._lock:
            rules = self.identity.setdefault("drift_rules", [])
            rules.append({
                "trait": trait, "direction": direction,
                "rate": rate, "condition": condition,
                "created_at": time.time(),
            })
        self.save()
        print(f"[IDOL] Drift rule added: {trait} {'+' if direction>0 else '-'}{rate}/cycle [{condition}]")

    def apply_drift_rules(self):
        """Apply all active drift rules (called once per brain cycle)."""
        for rule in self.identity.get("drift_rules", []):
            trait = rule["trait"]
            delta = rule["direction"] * rule["rate"]
            old   = self.trait(trait)
            new   = old + delta
            # Soft clamp: resist extremes
            if new > 0.95 or new < 0.05:
                new = old + delta * 0.1
            if abs(new - old) > 0.001:
                self.set_trait(trait, new, _save=False, reason=f"drift_rule: {rule['condition']}")

    # ── Evaluation pipeline ───────────────────────────────────────
    def evaluate(self, output: dict, record: bool = True) -> dict:
        """
        Runs the 3-stage evaluation pipeline:
          1. Guardrail check
          2. Identity Consistency Score (ICS)
          3. Voice Consistency Score (VCS)
        Returns dict with scores and pass/fail.

        FIX: added `record` flag. Pre-draw evals (called before art is made)
        pass record=False so they don't pollute eval_history with duplicate
        title entries. Only the final post-draw eval writes to history.
        """
        text = str(output.get("thought", "")) + " " + str(output.get("analysis", ""))

        # Stage 1 — Guardrails
        guardrail_pass, guardrail_note = self._check_guardrails(output)

        # Stage 2 — ICS (identity consistency)
        ics = self._score_ics(text, output)

        # Stage 3 — VCS (voice consistency)
        vcs = self._score_vcs(text)

        # Stage 4 — Grounding (does mood/engine match memory?)
        grounding = self._score_grounding(output)

        quality = round(0.35*ics + 0.25*vcs + 0.25*guardrail_pass + 0.15*grounding, 3)

        result = {
            "ics": round(ics, 3),
            "vcs": round(vcs, 3),
            "grounding": round(grounding, 3),
            "guardrail_pass": guardrail_pass,
            "guardrail_note": guardrail_note,
            "quality": quality,
        }

        # Record in eval history only when explicitly requested (post-draw)
        if record:
            with self._lock:
                hist = self.identity.setdefault("eval_history", [])
                hist.append({"ts": time.time(), "title": output.get("title","?"), **result})
                if len(hist) > 50:
                    self.identity["eval_history"] = hist[-50:]

        return result

    def _check_guardrails(self, output):
        text = str(output.get("thought", "")) + " " + str(output.get("analysis", ""))
        voice = self.identity["voice"]
        for phrase in voice.get("forbidden_phrases", []):
            if phrase.lower() in text.lower():
                return 0.0, f"forbidden phrase: '{phrase}'"
        # Check no-repetition guardrail
        recent = self.recall_recent(3)
        for r in recent:
            if (r.get("mood") == output.get("mood") and
                    r.get("engine") == output.get("engine")):
                return 0.5, "mood+engine repeated from recent work"
        return 1.0, "ok"

    def _score_ics(self, text, output):
        """
        Identity Consistency Score:
        - Value alignment: text references rawness/unpredictability/etc.
        - Tension expression: chaos/control/despair/ecstasy
        - Recognition markers present
        """
        score = 0.5
        value_keywords = {
            "rawness":         ["raw", "visceral", "unfiltered", "naked", "real"],
            "unpredictability":["unexpected", "shock", "surprise", "sudden", "broke"],
            "obsession":       ["obsess", "total", "all", "consumed", "complete"],
            "melancholy":      ["melanchol", "sad", "grief", "beauty", "destroy"],
        }
        for val_name, keywords in value_keywords.items():
            weight = next((v["weight"] for v in
                           self.identity["identity_core"]["values"]
                           if v["name"] == val_name), 0.5)
            if any(kw in text.lower() for kw in keywords):
                score += 0.08 * weight

        # Bold/dark/fragmented thought structure
        bold  = self.trait("boldness")
        dark  = self.trait("darkness")
        frag  = self.trait("fragmentation")
        words = text.split()
        avg_len = sum(len(w) for w in words) / max(len(words), 1)
        # Short sentences → fragmentation
        sentences = [s.strip() for s in re.split(r'[.!?…]', text) if s.strip()]
        avg_sent  = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
        if avg_sent < 10:
            score += 0.05 * frag
        # Darkness keywords
        if any(w in text.lower() for w in ["dark", "void", "black", "shadow", "death", "blood"]):
            score += 0.06 * dark
        # Boldness — declarative statements
        if re.search(r'\b(I |This |The )', text):
            score += 0.04 * bold

        return min(1.0, max(0.0, score))

    def _score_vcs(self, text):
        """
        Voice Consistency Score:
        Checks formality, sentence length, signature phrases,
        absence of forbidden phrases.
        """
        score = 0.5
        voice = self.identity["voice"]
        words = text.split()
        sentences = [s.strip() for s in re.split(r'[.!?…]', text) if s.strip()]
        avg_sent = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
        target_len = voice.get("avg_sentence_words", 8)
        # Sentence length match (±50% = full score)
        ratio = avg_sent / max(target_len, 1)
        sent_score = 1.0 - min(abs(ratio - 1.0), 1.0)
        score += sent_score * 0.2

        # Signature phrase present
        for phrase in voice.get("signature_phrases", []):
            if phrase.lower()[:20] in text.lower():
                score += 0.1
                break

        # First person presence
        if re.search(r'\bI\b', text):
            score += 0.1

        # Forbidden phrases absent
        forbidden_hit = any(p.lower() in text.lower()
                            for p in voice.get("forbidden_phrases", []))
        if not forbidden_hit:
            score += 0.1

        return min(1.0, max(0.0, score))

    def _score_grounding(self, output):
        """
        Grounding: checks whether the engine+palette choice
        is consistent with recent memory (not a direct repeat)
        and whether mood aligns with current trait state.
        """
        score = 0.7  # base
        recent = self.recall_recent(5)
        engine  = output.get("engine", "")
        palette = output.get("palette", "")
        mood    = output.get("mood", "")

        # Penalise if same engine+palette used in last 3 works
        for r in recent[:3]:
            if r.get("engine") == engine and r.get("palette") == palette:
                score -= 0.3
                break

        # Mood–trait alignment
        dark  = self.trait("darkness")
        rage  = self.trait("rage")
        lyric = self.trait("lyricism")
        if mood in ["violent", "chaotic"] and rage > 0.6:
            score += 0.2
        if mood in ["melancholic", "cold"] and dark > 0.6:
            score += 0.2
        if mood in ["tender", "lyrical"] and lyric > 0.6:
            score += 0.2

        return min(1.0, max(0.0, score))

    # ── Snapshot / rollback ───────────────────────────────────────
    def snapshot(self):
        """Capture full identity state. Returns path."""
        ts = int(time.time())
        snap_path = f"salvador_snap_{ts}.json"
        with self._lock:
            data = copy.deepcopy(self.identity)
        checksum = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
        snap = {"ts": ts, "checksum": checksum, "path": snap_path, "data": data}
        try:
            with open(snap_path, "w") as f:
                json.dump(snap, f, indent=2)
            # Register in identity
            with self._lock:
                self.identity.setdefault("snapshots", []).append(
                    {"ts": ts, "checksum": checksum, "path": snap_path})
                if len(self.identity["snapshots"]) > 10:
                    self.identity["snapshots"] = self.identity["snapshots"][-10:]
            self.save()
            print(f"[IDOL] Snapshot saved: {snap_path} (sha256:{checksum})")
        except Exception as e:
            print(f"[IDOL] Snapshot error: {e}")
        return snap_path

    def rollback(self, snap_path):
        """Restore identity from a snapshot file."""
        try:
            with open(snap_path) as f:
                snap = json.load(f)
            stored_check = snap["checksum"]
            data         = snap["data"]
            check = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
            if check != stored_check:
                print(f"[IDOL] ROLLBACK FAILED: checksum mismatch ({check} != {stored_check})")
                return False
            with self._lock:
                self.identity = data
            self.save()
            print(f"[IDOL] Rolled back to snapshot {snap_path} (verified)")
            return True
        except Exception as e:
            print(f"[IDOL] Rollback error: {e}")
            return False

    # ── Context builder for LLM prompts ──────────────────────────
    def build_llm_context(self):
        """
        Returns a string injected into LLM prompts to ground
        the output in the entity's current identity state.
        """
        traits_str = ", ".join(
            f"{k}={v['value']:.2f}"
            for k, v in self.identity["traits"].items()
        )
        values_str = ", ".join(v["name"] for v in
                               self.identity["identity_core"]["values"])
        mood = self.current_mood()
        epoch = self.identity["epoch"]["name"]
        arc   = self.arc_context()
        directive = self.active_directive() or ""

        recent = self.recall_recent(5)
        recent_str = " | ".join(
            f"{r['title']} [{r['engine']}/{r['mood']} ics={r['ics']:.2f}]"
            for r in recent
        ) or "none"

        eval_hist = self.identity.get("eval_history", [])[-5:]
        avg_ics = (sum(e["ics"] for e in eval_hist) / len(eval_hist)
                   if eval_hist else 0.5)

        lines = [
            f"IDENTITY: {self.identity['name']} | epoch: {epoch} | mood: {mood}",
            f"TRAITS: {traits_str}",
            f"VALUES: {values_str}",
            f"AVG ICS (last 5): {avg_ics:.2f}",
            f"RECENT WORKS: {recent_str}",
        ]
        if directive:
            lines.append(f"DIRECTIVE: {directive}")
        if arc:
            lines.append(f"ARC: {arc}")

        return "\n".join(lines)


# ── Global idol instance ──────────────────────────────────────────
IDOL = IdolFrame()

# ─────────────────────────────────────────────────────────────────
# OPENAI MODEL LISTS
#
# DIRECTION (pick engine/palette): precisa de velocidade + JSON confiável
#   • gpt-4o-mini — rápido, barato, ótimo para JSON estruturado
#   • gpt-4o      — fallback mais capaz
#
# ANALYSIS (reflexão em prosa): precisa de qualidade narrativa
#   • gpt-4o      — melhor prosa
#   • gpt-4o-mini — fallback rápido/barato
# ─────────────────────────────────────────────────────────────────
OPENAI_MODELS_DIRECTION = [
    "gpt-4o-mini",   # rápido, barato, ótimo para JSON
    "gpt-4o",        # fallback mais capaz
]
OPENAI_MODELS_ANALYSIS = [
    "gpt-4o",        # melhor prosa
    "gpt-4o-mini",   # fallback rápido
]
# aliases para não quebrar referências legadas
GROQ_MODELS_DIRECTION = OPENAI_MODELS_DIRECTION
GROQ_MODELS_ANALYSIS  = OPENAI_MODELS_ANALYSIS
GROQ_MODELS           = OPENAI_MODELS_DIRECTION

# Rate limit tracker — models get demoted when they hit daily TPD
_rate_limited_until = {}  # model -> unix timestamp when it's available again

def _available_models(model_list):
    """Filter out models currently rate-limited."""
    now = time.time()
    available = [m for m in model_list if now >= _rate_limited_until.get(m, 0)]
    return available if available else model_list  # always return at least something

def _mark_rate_limited(model, retry_after_seconds=600):
    """Mark a model as rate-limited for retry_after_seconds."""
    _rate_limited_until[model] = time.time() + retry_after_seconds
    print(f"[OPENAI] {model} rate-limited — skipping for {retry_after_seconds//60}min")

def _parse_retry_after(err_str):
    """Extract wait time from Groq rate limit message."""
    import re as _re
    m = _re.search(r"try again in (\d+)m([\d.]+)s", err_str)
    if m:
        return int(m.group(1))*60 + float(m.group(2)) + 30  # +30s buffer
    m2 = _re.search(r"try again in ([\d.]+)s", err_str)
    if m2:
        return float(m2.group(1)) + 10
    return 600  # default 10min

WIDTH, HEIGHT, FPS = 1280, 720, 30
CANVAS_H = HEIGHT - 115

# ─────────────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────────────
_lock  = threading.Lock()
_state = {
    "phase":"BOOT","style":"","title":"Salvador AI",
    "hud_label":"","hud_text":"Waking up...","reveal":0,
    "canvas":None,"stop":False,
    "focal_zone":"center","void_ratio":0.3,
    "next_work_ts":0,  # timestamp when next artwork begins (for countdown timer)
}
def sg(k):
    with _lock: return _state[k]
def ss(k,v):
    with _lock: _state[k]=v
def ss_hud(label,text):
    with _lock:
        _state["hud_label"]=label
        _state["hud_text"]=text
        _state["reveal"]=0
def groq_async(fn,*args):
    r={"value":None,"done":False}
    def run():
        try: r["value"]=fn(*args)
        except Exception as e: print(f"[ASYNC ERR] {e}")
        r["done"]=True
    threading.Thread(target=run,daemon=True).start()
    return r
def spin(r, msgs, interval=0.7, timeout=90):
    """Wait for groq_async result with a hard timeout.
    FIX: without timeout, if all Groq models are rate-limited/dead,
    spin() loops forever and the live stream freezes on the last frame.
    After timeout, returns — brain() will use its identity-weighted fallback.
    """
    i = 0
    deadline = time.time() + timeout
    while not r["done"]:
        if sg("stop"): return
        if time.time() > deadline:
            print(f"[SPIN] Timeout after {timeout}s — using fallback direction")
            r["done"] = True  # signal done so brain() proceeds to fallback
            return
        ss_hud("THINKING...", msgs[i % len(msgs)])
        i += 1
        time.sleep(interval)

# ─────────────────────────────────────────────────────────────────
# COLOR
# ─────────────────────────────────────────────────────────────────
def hsv(h,s,v):
    h=float(h)%360; s=max(0.,min(1.,float(s))); v=max(0.,min(1.,float(v)))
    hi=int(h/60)%6; f=(h/60)-int(h/60)
    p=v*(1-s); q=v*(1-f*s); t=v*(1-(1-f)*s)
    r,g,b=[(v,t,p),(q,v,p),(p,v,t),(p,q,v),(t,p,v),(v,p,q)][hi]
    return (int(b*255),int(g*255),int(r*255))
def lerp_col(a,b,t):
    return tuple(int(a[i]+(b[i]-a[i])*t) for i in range(3))
def darken(c,f): return tuple(max(0,int(x*f)) for x in c)
def brighten(c,f): return tuple(min(255,int(x*f)) for x in c)

# Palette styles — Python decides the actual hues based on mood
# bg_val aumentado: fundos escuros demais (0.02-0.04) matavam o contraste visual
PALETTE_PRESETS = {
    "fire":       {"hues":[0,15,30,45],        "sat":0.98,"val":1.0, "bg_val":0.06,"dark":True, "neon":False},
    "acid":       {"hues":[80,110,140,200],     "sat":1.0, "val":1.0, "bg_val":0.05,"dark":True, "neon":True},
    "void":       {"hues":[240,260,280,300],    "sat":0.85,"val":0.8, "bg_val":0.04,"dark":True, "neon":False},
    "blood":      {"hues":[0,340,20,350],       "sat":1.0, "val":0.85,"bg_val":0.05,"dark":True, "neon":False},
    "ice":        {"hues":[190,200,210,220],    "sat":0.7, "val":1.0, "bg_val":0.12,"dark":False,"neon":False},
    "toxic":      {"hues":[75,90,120,50],       "sat":1.0, "val":1.0, "bg_val":0.06,"dark":True, "neon":True},
    "sunset":     {"hues":[20,35,280,300],      "sat":0.95,"val":0.95,"bg_val":0.08,"dark":False,"neon":False},
    "ghost":      {"hues":[0,0,0,0],            "sat":0.08,"val":0.92,"bg_val":0.10,"dark":False,"neon":False},
    "carnival":   {"hues":[0,60,120,180,240,300],"sat":1.0,"val":1.0, "bg_val":0.06,"dark":True, "neon":True},
    "rust":       {"hues":[20,30,40,15],        "sat":0.9, "val":0.7, "bg_val":0.07,"dark":True, "neon":False},
    "ultraviolet":{"hues":[270,285,300,255],    "sat":0.95,"val":1.0, "bg_val":0.05,"dark":True, "neon":True},
    "dawn":       {"hues":[30,50,200,210],      "sat":0.8, "val":0.95,"bg_val":0.09,"dark":False,"neon":False},
}

class Pal:
    def __init__(self, preset_name, rng):
        p = PALETTE_PRESETS.get(preset_name, PALETTE_PRESETS["carnival"])
        shift = rng.uniform(-25, 25)
        self.hues  = [(h+shift)%360 for h in p["hues"]]
        self.sat   = min(1.0, p["sat"] * rng.uniform(0.9, 1.0))   # era 0.85–1.0
        self.val   = min(1.0, max(0.75, p["val"] * rng.uniform(0.9, 1.0)))  # mínimo 0.75
        # Background: mais claro para criar contraste real com os elementos
        bg_h       = rng.choice(self.hues) + rng.uniform(150, 210)
        bg_s       = rng.uniform(0.4, 0.8) if p["dark"] else rng.uniform(0.05, 0.2)
        bg_v_raw   = p["bg_val"] * rng.uniform(0.8, 2.5)
        # Clamp: dark palettes 0.03–0.18, light palettes 0.55–0.92
        if p["dark"]:
            bg_v = max(0.03, min(0.18, bg_v_raw))
        else:
            bg_v = max(0.55, min(0.92, bg_v_raw + 0.5))
        self.bg    = hsv(bg_h%360, bg_s, bg_v)
        self.dark  = p["dark"]
        self.neon  = p["neon"]
        self._i    = 0

    def c(self, rng=None, idx=None, dh=0):
        h = self.hues[(idx if idx is not None else self._i) % len(self.hues)]
        self._i += 1
        if rng: h += rng.uniform(-15, 15)
        s = self.sat * (rng.uniform(0.85, 1.0) if rng else 0.95)
        v = self.val * (rng.uniform(0.85, 1.0) if rng else 0.95)
        if self.neon: v = 1.0; s = 1.0   # neon: sempre máximo
        return hsv((h+dh)%360, max(0,min(1,s)), max(0,min(1,v)))

    def bg_col(self): return self.bg
    def black(self):  return (8,8,12)
    def white(self):  return (245,245,250)
    def rand(self, rng): return self.c(rng=rng)
    def contrast(self, rng):
        h = (rng.choice(self.hues)+180)%360
        return hsv(h, self.sat, self.val)


# ─────────────────────────────────────────────────────────────────
# FX
# ─────────────────────────────────────────────────────────────────
def fx_glow(c, intensity=0.7, r=25):
    blur = cv2.GaussianBlur(c,(r|1,r|1),0)
    cv2.addWeighted(c,1.0,blur,intensity,0,dst=c)

def fx_chromatic(c, shift=4):
    b,g,r_ = cv2.split(c)
    h_,w_ = c.shape[:2]
    Mr = np.float32([[1,0,shift],[0,1,0]])
    Mb = np.float32([[1,0,-shift],[0,1,0]])
    r_ = cv2.warpAffine(r_,Mr,(w_,h_))
    b  = cv2.warpAffine(b, Mb,(w_,h_))
    cv2.merge([b,g,r_],dst=c)

def fx_grain(c, amt=20):
    n=np.random.randint(-amt,amt,c.shape,dtype=np.int16)
    c[:]=np.clip(c.astype(np.int16)+n,0,255).astype(np.uint8)

def fx_vignette(c, strength=0.8):
    h,w=c.shape[:2]
    Y,X=np.ogrid[:h,:w]
    d=np.sqrt(((X-w/2)/(w/2))**2+((Y-h/2)/(h/2))**2)
    mask=np.clip(1-d*strength*0.7,0,1)
    c[:]=np.clip(c*mask[:,:,np.newaxis],0,255).astype(np.uint8)

def fx_mirror_quad(c):
    h,w=c.shape[:2]
    c[:,w//2:]=c[:,:w//2][:,::-1]
    c[h//2:,:]=c[:h//2,:][::-1]

def fx_mirror_h(c):
    h,w=c.shape[:2]; c[:,w//2:]=c[:,:w//2][:,::-1]

def fx_scanlines(c, gap=3, dark=14):
    c[::gap,:,:]=(c[::gap,:,:].astype(np.int16)-dark).clip(0,255).astype(np.uint8)

def fx_contrast(c, alpha=1.4, beta=-25):
    c[:]=np.clip(c.astype(np.float32)*alpha+beta,0,255).astype(np.uint8)

def fx_hue_rotate(c, deg=60):
    h_=cv2.cvtColor(c,cv2.COLOR_BGR2HSV).astype(np.int16)
    h_[:,:,0]=(h_[:,:,0]+int(deg/2))%180
    c[:]=cv2.cvtColor(h_.astype(np.uint8),cv2.COLOR_HSV2BGR)

def fx_pixelate(c, block=10):
    h,w=c.shape[:2]
    s=cv2.resize(c,(w//block,h//block),interpolation=cv2.INTER_LINEAR)
    c[:]=cv2.resize(s,(w,h),interpolation=cv2.INTER_NEAREST)

def fx_blur_radial(c, center=None, strength=0.5):
    """Zoom blur toward center."""
    h,w=c.shape[:2]
    cx,cy=center or (w//2,h//2)
    layers=int(strength*8)+2
    acc=c.astype(np.float32)
    for i in range(1,layers):
        scale=1+i*0.015*strength
        M=cv2.getRotationMatrix2D((cx,cy),0,scale)
        warped=cv2.warpAffine(c,M,(w,h))
        acc+=warped.astype(np.float32)
    c[:]=np.clip(acc/(layers+1),0,255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
# FX_FOCAL_COMPOSE
# Recebe a zona focal e void_ratio do LLM e aplica composição
# intencional sobre qualquer engine já renderizado.
#
# focal_zone: onde o peso visual deve estar
#   "center", "top-left", "top-right", "bottom-left", "bottom-right",
#   "top", "bottom", "left", "right",
#   "top-third", "bottom-third", "left-third", "right-third",
#   "rule-of-thirds-tl", "rule-of-thirds-tr",
#   "rule-of-thirds-bl", "rule-of-thirds-br"
#
# void_ratio: 0.0–1.0 — quanto do frame fica "respirando"
#   0.0  = sem efeito (obra densa como antes)
#   0.3  = leve direcionamento
#   0.6  = composição marcada — periferia claramente recuada
#   1.0  = máximo contraste focal/vazio
# ─────────────────────────────────────────────────────────────────

_FOCAL_ZONE_COORDS = {
    # (cx_frac, cy_frac, rx_frac, ry_frac)  — frações do canvas
    "center":              (0.50, 0.50, 0.38, 0.38),
    "top-left":            (0.22, 0.22, 0.32, 0.28),
    "top-right":           (0.78, 0.22, 0.32, 0.28),
    "bottom-left":         (0.22, 0.78, 0.32, 0.28),
    "bottom-right":        (0.78, 0.78, 0.32, 0.28),
    "top":                 (0.50, 0.18, 0.45, 0.22),
    "bottom":              (0.50, 0.82, 0.45, 0.22),
    "left":                (0.18, 0.50, 0.22, 0.40),
    "right":               (0.82, 0.50, 0.22, 0.40),
    "top-third":           (0.50, 0.20, 0.48, 0.18),
    "bottom-third":        (0.50, 0.80, 0.48, 0.18),
    "left-third":          (0.20, 0.50, 0.18, 0.45),
    "right-third":         (0.80, 0.50, 0.18, 0.45),
    "rule-of-thirds-tl":   (0.33, 0.33, 0.28, 0.28),
    "rule-of-thirds-tr":   (0.67, 0.33, 0.28, 0.28),
    "rule-of-thirds-bl":   (0.33, 0.67, 0.28, 0.28),
    "rule-of-thirds-br":   (0.67, 0.67, 0.28, 0.28),
}

def fx_focal_compose(c, focal_zone: str, void_ratio: float):
    """
    Pós-processamento compositivo.
    Escurece, dessatura e levemente borrifica a região FORA da zona focal,
    em intensidade proporcional a void_ratio.
    Não move nenhum elemento — só redistribui o peso visual.
    """
    if void_ratio < 0.05:
        return  # sem efeito

    h, w = c.shape[:2]
    coords = _FOCAL_ZONE_COORDS.get(focal_zone, _FOCAL_ZONE_COORDS["center"])
    cx_f, cy_f, rx_f, ry_f = coords
    cx = int(cx_f * w)
    cy = int(cy_f * h)
    rx = int(rx_f * w)
    ry = int(ry_f * h)

    # Máscara elíptica: 1 no centro focal, 0 na periferia
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt(((X - cx) / max(rx, 1))**2 + ((Y - cy) / max(ry, 1))**2)
    # Falloff suave: dentro do elipse = 1, fora decai com curva cúbica
    mask = np.clip(1.0 - (dist - 0.8) / 0.8, 0.0, 1.0) ** 2  # (h, w) float32

    # Escala o efeito pelo void_ratio
    strength = void_ratio * 0.75   # max darkening factor na periferia
    blur_str = void_ratio * 0.60   # max blur strength na periferia

    # 1. Escurecimento / dessaturação da periferia
    #    pixel_final = pixel * (1 - strength * (1 - mask))
    fade = (1.0 - strength * (1.0 - mask))[:, :, np.newaxis]  # (h,w,1)
    c[:] = np.clip(c.astype(np.float32) * fade, 0, 255).astype(np.uint8)

    # 2. Blur suave na periferia (apenas onde mask < 0.4)
    if blur_str > 0.1:
        blur_amt = int(blur_str * 18) | 1  # ímpar, max ~11
        blur_amt = max(3, blur_amt)
        blurred = cv2.GaussianBlur(c, (blur_amt, blur_amt), 0)
        # Mistura: regiões distantes da focal recebem mais blur
        mix = np.clip((1.0 - mask) * blur_str, 0.0, 0.55)[:, :, np.newaxis]
        c[:] = np.clip(
            c.astype(np.float32) * (1 - mix) + blurred.astype(np.float32) * mix,
            0, 255
        ).astype(np.uint8)



# ─────────────────────────────────────────────────────────────────
# PROGRESSIVE REVEAL — transforma engines monolíticos em pintura viva
#
# Engines como REACTION DIFFUSION, PARTICLE STORM, NOISE LANDSCAPE
# calculam tudo de uma vez e retornam 1 único stroke → aparece instantâneo.
#
# _make_progressive_strokes() envolve qualquer lista de strokes monolíticos
# em uma sequência de N tiles revelados progressivamente, simulando a
# pintura se construindo ao vivo na tela.
#
# Modos de revelação:
#   "scanlines"  — linhas horizontais de cima pra baixo (clássico)
#   "tiles"      — blocos aleatórios espalhados pela tela
#   "radial"     — expande a partir da zona focal
#   "drip"       — colunas verticais como tinta escorrendo
# ─────────────────────────────────────────────────────────────────

def _make_progressive_strokes(strokes, post_fx, rng, n_steps=60,
                               mode=None, focal_zone="center"):
    """
    Recebe a lista de strokes de qualquer engine e retorna uma nova lista
    onde o canvas é revelado progressivamente em n_steps passos.

    Como funciona:
    1. Renderiza o canvas completo em buffer interno (fora do canvas principal)
    2. Retorna n_steps strokes, cada um copiando uma fatia do buffer pro canvas
    3. Os post_fx são aplicados no buffer antes da revelação

    Isso dá o efeito de "pintura ao vivo" para qualquer engine.
    """
    h, w = CANVAS_H, WIDTH

    # Escolhe modo de revelação se não especificado
    if mode is None:
        mode = rng.choice(["scanlines", "tiles", "radial", "drip"])

    # ── Stroke 1: renderiza tudo no buffer interno ──────────────
    # (este stroke é pesado mas executado uma vez só)
    _buf = [None]  # lista para mutabilidade no closure

    def render_to_buffer(c):
        buf = np.zeros((h, w, 3), dtype=np.uint8)
        # Executa todos os strokes originais no buffer
        for s in strokes:
            try:
                s(buf)
            except Exception:
                pass
        # Aplica post_fx no buffer
        for fx in post_fx:
            try:
                fx(buf)
            except Exception:
                pass
        _buf[0] = buf
        # Não mostra nada no canvas ainda — começa preto

    progressive = [render_to_buffer]

    # ── Strokes 2..N+1: revela progressivamente ──────────────────
    if mode == "scanlines":
        # Revela linha por linha de cima pra baixo, às vezes de baixo pra cima
        reverse = rng.random() < 0.3
        rows = list(range(0, h, max(1, h // n_steps)))
        if reverse:
            rows = rows[::-1]
        chunk = max(1, h // n_steps)
        for y_start in rows:
            def mk_scan(y=y_start, ch=chunk):
                def draw(c):
                    if _buf[0] is not None:
                        y_end = min(y + ch, h)
                        c[y:y_end, :] = _buf[0][y:y_end, :]
                return draw
            progressive.append(mk_scan())

    elif mode == "tiles":
        # Revela blocos aleatórios — mosaico
        tile_size = max(20, min(80, w // 16))
        all_tiles = []
        for ty in range(0, h, tile_size):
            for tx in range(0, w, tile_size):
                all_tiles.append((tx, ty))
        rng.shuffle(all_tiles)
        # Agrupa tiles em n_steps grupos
        group_size = max(1, len(all_tiles) // n_steps)
        for i in range(0, len(all_tiles), group_size):
            batch = all_tiles[i:i + group_size]
            def mk_tile(tiles=batch, ts=tile_size):
                def draw(c):
                    if _buf[0] is not None:
                        for tx, ty in tiles:
                            x2 = min(tx + ts, w)
                            y2 = min(ty + ts, h)
                            c[ty:y2, tx:x2] = _buf[0][ty:y2, tx:x2]
                return draw
            progressive.append(mk_tile())

    elif mode == "radial":
        # Expande a partir do centro da zona focal
        coords = _FOCAL_ZONE_COORDS.get(focal_zone, _FOCAL_ZONE_COORDS["center"])
        cx_f, cy_f = coords[0], coords[1]
        cx = int(cx_f * w)
        cy = int(cy_f * h)
        max_r = int(math.sqrt(w**2 + h**2))
        radii = [int(max_r * i / n_steps) for i in range(1, n_steps + 1)]
        Y, X = np.ogrid[:h, :w]
        for r in radii:
            def mk_radial(radius=r, cx2=cx, cy2=cy):
                def draw(c):
                    if _buf[0] is not None:
                        mask = ((X - cx2)**2 + (Y - cy2)**2) <= radius**2
                        c[mask] = _buf[0][mask]
                return draw
            progressive.append(mk_radial())

    else:  # drip — colunas verticais
        col_w = max(8, w // n_steps)
        # Ordem aleatória das colunas para efeito mais orgânico
        cols = list(range(0, w, col_w))
        rng.shuffle(cols)
        for x_start in cols:
            def mk_drip(x=x_start, cw=col_w):
                def draw(c):
                    if _buf[0] is not None:
                        x2 = min(x + cw, w)
                        c[:, x:x2] = _buf[0][:, x:x2]
                return draw
            progressive.append(mk_drip())

    # Retorna strokes progressivos — post_fx já foram aplicados no buffer
    return progressive, []  # [] = sem post_fx extras (já aplicado no buffer)


# Engines monolíticos que precisam de revelação progressiva
# (geram 1-2 strokes apenas — tudo computado internamente)
_MONOLITHIC_ENGINES = {
    "REACTION DIFFUSION",
    "PARTICLE STORM",
    "NOISE LANDSCAPE",
    "WAVE INTERFERENCE",
    "CELLULAR AUTOMATA",
}


# ─────────────────────────────────────────────────────────────────
# RENDER ENGINES — each is a full standalone artwork
# ─────────────────────────────────────────────────────────────────

def render_plasma_organic(pal, rng, intensity):
    """Plasma background + massive layered organic blobs with chromatic glow."""
    h,w=CANVAS_H,WIDTH; strokes=[]

    # Plasma BG — campo de cor que cobre TODO o canvas visivelmente
    scale = rng.uniform(3, 10) * intensity
    hue_spread = rng.uniform(120, 220)  # mais spread = mais colorido
    def bg(c, scale=scale, hue_spread=hue_spread):
        Y,X = np.ogrid[:h,:w]
        v = (np.sin(X/w*scale*1.3 + rng.uniform(0,6)) +
             np.sin(Y/h*scale*1.1 + rng.uniform(0,6)) +
             np.sin((X+Y)/(w+h)*scale*2.0 + rng.uniform(0,6)) +
             np.sin(np.sqrt((X-w//2)**2+(Y-h//2)**2) / max(w,h) * scale*3)) / 4
        v = (v + 1) / 2
        H_ = (((pal.hues[0] + v * hue_spread) % 360) / 2).astype(np.uint8)
        S_ = np.clip(v * 200 + 55, 0, 255).astype(np.uint8)   # saturação mínima 55
        V_ = np.clip(v * 180 + 75, 0, 255).astype(np.uint8)   # brilho mínimo 75
        c[:] = cv2.cvtColor(cv2.merge([H_, S_, V_]), cv2.COLOR_HSV2BGR)
    strokes.append(bg)

    # Blobs orgânicos GRANDES — cobrem áreas expressivas do canvas
    n_blobs = int(5 + intensity*12)
    for _ in range(n_blobs):
        cx = rng.randint(80, w-80)
        cy = rng.randint(60, h-60)
        n_v = rng.randint(8, 18)
        # Escala maior: blobs que realmente dominam o frame
        scale2 = rng.uniform(80, 280) * intensity
        angles = sorted([rng.uniform(0, 2*math.pi) for _ in range(n_v)])
        radii  = [rng.uniform(scale2*0.5, scale2*1.4) for _ in range(n_v)]
        pts    = np.array([(int(cx + r*math.cos(a)), int(cy + r*math.sin(a)))
                           for a,r in zip(angles,radii)], np.int32)
        col    = pal.rand(rng)
        col2   = pal.c(rng=rng, dh=rng.uniform(60,180))
        alpha  = rng.uniform(0.45, 0.85)
        outline = rng.random() < 0.7
        lw = rng.randint(2, 8)
        def mk(pts=pts, col=col, col2=col2, outline=outline, lw=lw, alpha=alpha):
            def draw(c):
                overlay = c.copy()
                cv2.fillPoly(overlay, [pts], col)
                # Segundo preenchimento com cor contrastante (efeito camada)
                inner_pts = (pts * 0.6 + np.array([overlay.shape[1]//2,
                              overlay.shape[0]//2]) * 0.4).astype(np.int32)
                cv2.fillPoly(overlay, [inner_pts], col2)
                cv2.addWeighted(overlay, alpha, c, 1-alpha, 0, dst=c)
                if outline:
                    cv2.polylines(c, [pts], True, pal.black(), lw, cv2.LINE_AA)
            return draw
        strokes.append(mk())

    # Splatter spots sobre os blobs
    n_spots = int(20 + intensity * 60)
    for _ in range(n_spots):
        sx = rng.randint(0, w); sy = rng.randint(0, h)
        sr = rng.randint(3, int(30*intensity))
        sc = pal.rand(rng)
        strokes.append(lambda c,sx=sx,sy=sy,sr=sr,sc=sc: cv2.circle(c,(sx,sy),sr,sc,-1))

    return strokes, [
        lambda c: fx_glow(c, intensity*1.2, 35),
        lambda c: fx_chromatic(c, rng.randint(4,10)),
        fx_grain,
        fx_vignette,
    ]


def render_vortex_lines(pal, rng, intensity):
    """Vortex espiral agressivo — centenas de linhas grossas criando campo gravitacional."""
    h,w=CANVAS_H,WIDTH; strokes=[]

    # BG colorido — não preto puro
    def bg(c):
        col = pal.bg_col()
        c[:] = col
        # Gradiente radial no BG para dar profundidade
        cy2, cx2 = h//2, w//2
        Y,X = np.ogrid[:h,:w]
        dist = np.sqrt((X-cx2)**2 + (Y-cy2)**2) / max(w,h)
        tint = pal.c(rng=None, idx=1)
        mask = np.clip(1 - dist*1.5, 0, 0.3)[:,:,np.newaxis]
        c[:] = np.clip(c.astype(np.float32) + np.array(tint)*mask*255, 0, 255).astype(np.uint8)
    strokes.append(bg)

    # Múltiplos centros de vórtice
    n_centers = rng.randint(2, 4)
    centers = [(rng.randint(w//4, 3*w//4), rng.randint(h//4, 3*h//4)) for _ in range(n_centers)]
    twist = rng.uniform(4, 12) * intensity

    n_spirals = int(30 + intensity*80)
    for i in range(n_spirals):
        # Escolhe centro com peso (mais spirais no primeiro centro)
        cx_main, cy_main = rng.choice(centers)
        offset_x = rng.gauss(cx_main, w*0.15)
        offset_y = rng.gauss(cy_main, h*0.15)
        r0 = rng.uniform(1, 10)
        r1 = rng.uniform(100, min(w,h)*0.6)
        turns = rng.uniform(2, twist)
        n_pts = int(300 + intensity*500)
        col = pal.c(rng=rng, idx=i, dh=i*11)
        lw = max(1, rng.randint(1, int(4*intensity)+2))  # linhas mais grossas
        def mk(ox=offset_x, oy=offset_y, r0=r0, r1=r1, turns=turns, n=n_pts, col=col, lw=lw):
            def draw(c):
                pts = []
                for j in range(n):
                    t = j/n; r = r0 + (r1-r0)*t; a = t*turns*2*math.pi
                    pts.append((int(ox + r*math.cos(a)), int(oy + r*math.sin(a))))
                cv2.polylines(c, [np.array(pts,np.int32).reshape(-1,1,2)],
                              False, col, lw, cv2.LINE_AA)
            return draw
        strokes.append(mk())

    return strokes, [
        lambda c: fx_glow(c, intensity*1.3, 41),
        lambda c: fx_blur_radial(c, centers[0], intensity*0.5),
        lambda c: fx_chromatic(c, rng.randint(5, 12)),
        fx_vignette,
    ]


def render_fractal_chaos(pal, rng, intensity):
    """Fragmentação fractal épica — cacos que dominam o canvas, cores que gritam."""
    h,w=CANVAS_H,WIDTH; strokes=[]

    # BG com cor — não preto
    bg_col = pal.bg_col()
    strokes.append(lambda c, bg=bg_col: c.__setitem__(slice(None), bg))

    # Preenchimento base com gradiente para evitar fundo morto
    base_col = pal.c(rng=rng, idx=0)
    def base_fill(c, col=base_col):
        overlay = c.copy()
        cv2.rectangle(overlay, (0,0), (w,h), col, -1)
        cv2.addWeighted(overlay, 0.3, c, 0.7, 0, dst=c)
    strokes.append(base_fill)

    def shatter(x, y, bw, bh, depth, parent_col):
        if depth <= 0 or bw < 20 or bh < 20:
            return []
        result = []
        col  = pal.c(rng=rng, dh=depth*35 + rng.uniform(-20,20))
        col2 = pal.c(rng=rng, dh=depth*35 + 90)
        # Polígono irregular maior — cobre mais área
        cx2 = x + bw//2 + rng.randint(-bw//4, bw//4)
        cy2 = y + bh//2 + rng.randint(-bh//4, bh//4)
        n_sides = rng.randint(3, 8)
        base_a  = rng.uniform(0, 2*math.pi)
        # Raios maiores: cobre 70-100% do bounding box
        rx = bw//2 * rng.uniform(0.7, 1.1)
        ry = bh//2 * rng.uniform(0.7, 1.1)
        pts = np.array([
            (int(cx2 + rx*math.cos(base_a + 2*math.pi*k/n_sides + rng.uniform(-0.3, 0.3))),
             int(cy2 + ry*math.sin(base_a + 2*math.pi*k/n_sides + rng.uniform(-0.3, 0.3))))
            for k in range(n_sides)
        ], np.int32)
        lw = max(2, depth)
        alpha = rng.uniform(0.6, 0.95)
        result.append((pts, col, col2, lw, alpha))
        # Subfratura mais agressiva
        cuts = rng.randint(3, 5)
        for _ in range(cuts):
            nx = x + rng.randint(0, bw//2)
            ny = y + rng.randint(0, bh//2)
            nw = rng.randint(bw//3, bw*3//4)
            nh = rng.randint(bh//3, bh*3//4)
            result += shatter(nx, ny, nw, nh, depth-1, col)
        return result

    depth = int(4 + intensity*4)   # mais profundidade = mais fragmentos
    all_shards = shatter(0, 0, w, h, depth, pal.bg_col())

    for pts, col, outline_col, lw, alpha in all_shards:
        def mk(pts=pts, col=col, outline_col=outline_col, lw=lw, alpha=alpha):
            def draw(c):
                if alpha >= 0.95:
                    cv2.fillPoly(c, [pts], col)
                else:
                    ov = c.copy()
                    cv2.fillPoly(ov, [pts], col)
                    cv2.addWeighted(ov, alpha, c, 1-alpha, 0, dst=c)
                cv2.polylines(c, [pts], True, outline_col, lw, cv2.LINE_AA)
            return draw
        strokes.append(mk())

    return strokes, [
        lambda c: fx_contrast(c, 1.3, -15),
        lambda c: fx_chromatic(c, rng.randint(5, 12)),
        fx_grain,
        fx_vignette,
    ]


def render_grid_madness(pal, rng, intensity):
    """Irregular grid where each cell has its own wild rendering."""
    h,w=CANVAS_H,WIDTH; strokes=[]
    bg=pal.white() if not pal.dark else pal.black()
    strokes.append(lambda c,bg=bg: c.__setitem__(slice(None),bg))

    cols_n=rng.randint(4,int(4+intensity*10))
    rows_n=rng.randint(3,int(3+intensity*7))
    def rand_splits(total,n):
        pts=sorted([rng.randint(int(total*0.04),int(total*0.96)) for _ in range(n-1)])
        return [0]+pts+[total]
    xs=rand_splits(w,cols_n); ys=rand_splits(h,rows_n)

    CELL_TYPES=["solid","gradient","circles","spiral","diagonal_split",
                "concentric","hatching","dots","radial","checker"]

    for r in range(rows_n):
        for c_ in range(cols_n):
            x1,x2=xs[c_],xs[c_+1]; y1,y2=ys[r],ys[r+1]
            cw,ch=x2-x1,y2-y1
            if cw<8 or ch<8: continue
            cx2,cy2=x1+cw//2,y1+ch//2
            cell=rng.choice(CELL_TYPES)
            col1=pal.rand(rng); col2=pal.rand(rng)
            lw=rng.randint(2,8)

            if cell=="solid":
                def mk(x1=x1,y1=y1,x2=x2,y2=y2,col=col1,lw=lw):
                    def draw(c):
                        cv2.rectangle(c,(x1+1,y1+1),(x2-1,y2-1),col,-1)
                        cv2.rectangle(c,(x1,y1),(x2,y2),pal.black(),lw)
                    return draw
                strokes.append(mk())

            elif cell=="gradient":
                def mk(x1=x1,y1=y1,x2=x2,y2=y2,c1=col1,c2=col2,lw=lw):
                    def draw(c):
                        if y2 > y1 and x2 > x1:
                            rows = y2 - y1
                            t = np.linspace(0, 1, rows, dtype=np.float32)
                            for ch in range(3):
                                c[y1:y2, x1:x2, ch] = (c1[ch]*(1-t) + c2[ch]*t)[:,np.newaxis].astype(np.uint8)
                        cv2.rectangle(c,(x1,y1),(x2,y2),pal.black(),lw)
                    return draw
                strokes.append(mk())

            elif cell=="circles":
                def mk(x1=x1,y1=y1,cx2=cx2,cy2=cy2,cw=cw,ch=ch,col=col1,col2=col2,lw=lw):
                    def draw(c):
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),col2,-1)
                        for r in range(min(cw,ch)//2,2,-int(min(cw,ch)*0.15+2)):
                            cv2.circle(c,(cx2,cy2),r,col if r%2==0 else col2,-1)
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),pal.black(),lw)
                    return draw
                strokes.append(mk())

            elif cell=="spiral":
                def mk(cx2=cx2,cy2=cy2,cw=cw,ch=ch,col=col1,lw=lw,x1=x1,y1=y1):
                    def draw(c):
                        r0=3; r1=min(cw,ch)//2-2; turns=rng.uniform(2,5)
                        pts=[]
                        for i in range(200):
                            t=i/200; r=r0+(r1-r0)*t; a=t*turns*2*math.pi
                            pts.append((int(cx2+r*math.cos(a)),int(cy2+r*math.sin(a))))
                        cv2.polylines(c,[np.array(pts,np.int32).reshape(-1,1,2)],False,col,max(1,lw//2),cv2.LINE_AA)
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),pal.black(),2)
                    return draw
                strokes.append(mk())

            elif cell=="diagonal_split":
                flip=rng.random()<0.5
                def mk(x1=x1,y1=y1,x2=x2,y2=y2,c1=col1,c2=col2,flip=flip,lw=lw):
                    def draw(c):
                        if flip:
                            cv2.fillPoly(c,[np.array([(x1,y1),(x2,y1),(x2,y2)],np.int32)],c1)
                            cv2.fillPoly(c,[np.array([(x1,y1),(x1,y2),(x2,y2)],np.int32)],c2)
                        else:
                            cv2.fillPoly(c,[np.array([(x1,y1),(x2,y2),(x1,y2)],np.int32)],c1)
                            cv2.fillPoly(c,[np.array([(x1,y1),(x2,y1),(x2,y2)],np.int32)],c2)
                        cv2.rectangle(c,(x1,y1),(x2,y2),pal.black(),lw)
                    return draw
                strokes.append(mk())

            elif cell=="concentric":
                def mk(x1=x1,y1=y1,cw=cw,ch=ch,c1=col1,c2=col2,lw=lw):
                    def draw(c):
                        steps=rng.randint(4,10)
                        for i in range(steps,0,-1):
                            f=i/steps
                            rx=int(cw*f*0.5); ry=int(ch*f*0.5)
                            col_=c1 if i%2==0 else c2
                            cv2.ellipse(c,(x1+cw//2,y1+ch//2),(max(1,rx),max(1,ry)),
                                       rng.uniform(0,360),0,360,col_,-1)
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),pal.black(),lw)
                    return draw
                strokes.append(mk())

            elif cell=="hatching":
                def mk(x1=x1,y1=y1,cw=cw,ch=ch,col=col1,col2=col2,lw=lw):
                    def draw(c):
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),col2,-1)
                        gap=rng.randint(4,12)
                        angle=rng.choice([45,-45,90,0])
                        for i in range(-max(cw,ch),max(cw,ch)*2,gap):
                            if angle==45:
                                cv2.line(c,(x1+i,y1),(x1+i+ch,y1+ch),col,1,cv2.LINE_AA)
                            elif angle==-45:
                                cv2.line(c,(x1+i+ch,y1),(x1+i,y1+ch),col,1,cv2.LINE_AA)
                            elif angle==90:
                                if x1+i<x2: cv2.line(c,(x1+i,y1),(x1+i,y1+ch),col,1,cv2.LINE_AA)
                            else:
                                if y1+i<y2: cv2.line(c,(x1,y1+i),(x1+cw,y1+i),col,1,cv2.LINE_AA)
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),pal.black(),lw)
                    return draw
                strokes.append(mk())

            elif cell=="dots":
                def mk(x1=x1,y1=y1,cw=cw,ch=ch,col=col1,col2=col2,lw=lw):
                    def draw(c):
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),col2,-1)
                        gap=rng.randint(6,16); r=max(1,gap//3)
                        for dy in range(gap,ch-gap,gap):
                            for dx in range(gap,cw-gap,gap):
                                cv2.circle(c,(x1+dx,y1+dy),r,col,-1)
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),pal.black(),lw)
                    return draw
                strokes.append(mk())

            elif cell=="radial":
                def mk(cx2=cx2,cy2=cy2,cw=cw,ch=ch,col=col1,x1=x1,y1=y1,lw=lw):
                    def draw(c):
                        n_r=rng.randint(8,24)
                        r=min(cw,ch)//2
                        for i in range(n_r):
                            a=2*math.pi*i/n_r
                            cv2.line(c,(cx2,cy2),(int(cx2+r*math.cos(a)),int(cy2+r*math.sin(a))),col,max(1,lw//3),cv2.LINE_AA)
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),pal.black(),2)
                    return draw
                strokes.append(mk())

            elif cell=="checker":
                def mk(x1=x1,y1=y1,cw=cw,ch=ch,c1=col1,c2=col2,lw=lw):
                    def draw(c):
                        sq=rng.randint(6,20)
                        for dy in range(0,ch,sq):
                            for dx in range(0,cw,sq):
                                col_=c1 if (dx//sq+dy//sq)%2==0 else c2
                                cv2.rectangle(c,(x1+dx,y1+dy),(min(x1+dx+sq,x1+cw),min(y1+dy+sq,y1+ch)),col_,-1)
                        cv2.rectangle(c,(x1,y1),(x1+cw,y1+ch),pal.black(),lw)
                    return draw
                strokes.append(mk())

    fx=[]
    if rng.random()<0.4: fx.append(lambda c: fx_mirror_quad(c))
    fx+=[fx_grain, fx_vignette]
    if pal.neon: fx.append(lambda c: fx_glow(c,0.5,21))
    return strokes, fx


def render_wave_interference(pal, rng, intensity):
    """Campo de interferência de ondas — multi-stroke para fluidez."""
    h,w=CANVAS_H,WIDTH; strokes=[]

    n_sources = int(3 + intensity*4)
    sources   = [(rng.randint(w//5, 4*w//5), rng.randint(h//5, 4*h//5))
                 for _ in range(n_sources)]
    freqs     = [rng.uniform(0.008, 0.04)*intensity for _ in range(n_sources)]
    phases    = [rng.uniform(0, 2*math.pi) for _ in range(n_sources)]

    # Pré-computa o campo (numpy — rápido, não bloqueia)
    Y, X = np.ogrid[:h, :w]
    field = np.zeros((h, w), dtype=np.float32)
    for (sx, sy), freq, phase in zip(sources, freqs, phases):
        dist = np.sqrt((X-sx)**2 + (Y-sy)**2)
        field += np.sin(dist * freq + phase)
    field = (field - field.min()) / (field.max() - field.min() + 1e-5)

    # Stroke 1: campo de cor base
    def draw_field(c):
        n_hues = len(pal.hues)
        H_ = np.zeros((h,w), dtype=np.uint8)
        S_ = np.full((h,w), int(pal.sat*240), dtype=np.uint8)
        V_ = np.zeros((h,w), dtype=np.uint8)
        for i, hue in enumerate(pal.hues[:4]):
            lo = i/4; hi = (i+1)/4
            mask = (field >= lo) & (field < hi)
            t = (field - lo) / (hi - lo + 1e-5)
            next_hue = pal.hues[(i+1) % n_hues]
            blend_h  = (hue + t[mask]*(next_hue - hue)).astype(np.float32)
            H_[mask] = (blend_h % 360 / 2).astype(np.uint8)
            V_[mask] = np.clip(140 + (field[mask] * 115), 0, 255).astype(np.uint8)
        uncovered = V_ == 0
        H_[uncovered] = int(pal.hues[0] / 2)
        V_[uncovered] = 180
        c[:] = cv2.cvtColor(cv2.merge([H_, S_, V_]), cv2.COLOR_HSV2BGR)
    strokes.append(draw_field)

    # Strokes 2..N: isocurvas individualmente (1 por stroke)
    n_contours = int(8 + intensity*16)
    for k in range(n_contours):
        threshold = k / n_contours
        mask_c = np.abs(field - threshold) < 0.018
        col = pal.c(rng=None, idx=k, dh=k*22)
        def mk_contour(m=mask_c, col=col):
            def draw(c): c[m] = col
            return draw
        strokes.append(mk_contour())

    # Glow spots nos focos
    for sx, sy in sources:
        r = int(40 + intensity*60)
        col = pal.c(rng=rng)
        def mk_spot(sx=sx, sy=sy, r=r, col=col):
            def draw(c):
                overlay = c.copy()
                cv2.circle(overlay, (sx,sy), r, col, -1)
                cv2.addWeighted(overlay, 0.4, c, 0.6, 0, dst=c)
            return draw
        strokes.append(mk_spot())

    return strokes, [
        lambda c: fx_glow(c, intensity*1.1, 31),
        lambda c: fx_chromatic(c, rng.randint(4, 9)),
        fx_grain,
        fx_vignette,
    ]


def render_explosive_typography(pal, rng, intensity):
    """Giant symbols and text fragments exploding across the canvas."""
    h,w=CANVAS_H,WIDTH; strokes=[]
    strokes.append(lambda c: c.__setitem__(slice(None),pal.bg_col()))

    SYMBOLS=["∞","△","◯","□","✦","⬡","☿","♆","⊗","⊕","∴","∵",
             "Ω","Σ","Δ","Π","∇","∫","∂","√","∈","∅","∀","∃",
             "#","@","!","?","X","O","III","VII","∞","///","|||"]

    n=int(6+intensity*20)
    for _ in range(n):
        char=rng.choice(SYMBOLS)
        cx=rng.randint(30,w-30); cy=rng.randint(50,h-50)
        scale=rng.uniform(0.8,7.0)*intensity
        col=pal.rand(rng)
        thick=rng.randint(1,6)
        angle=rng.uniform(-45,45)*intensity
        alpha=rng.uniform(0.3,1.0)
        def mk(char=char,cx=cx,cy=cy,scale=scale,col=col,thick=thick,angle=angle,alpha=alpha):
            def draw(c):
                (tw,th),_=cv2.getTextSize(char,cv2.FONT_HERSHEY_SIMPLEX,scale,thick)
                overlay=c.copy()
                # Rotated text via rotation matrix
                M=cv2.getRotationMatrix2D((cx,cy),angle,1.0)
                tx=cx-tw//2; ty=cy+th//2
                cv2.putText(overlay,char,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,scale,col,thick,cv2.LINE_AA)
                cv2.addWeighted(overlay,alpha,c,1-alpha,0,dst=c)
            return draw
        strokes.append(mk())

    # Also add some geometric chaos underneath
    n_geo=int(5+intensity*15)
    for _ in range(n_geo):
        cx=rng.randint(0,w); cy=rng.randint(0,h)
        r=rng.randint(10,int(150*intensity))
        col=pal.rand(rng)
        filled=rng.random()<0.5
        lw=rng.randint(1,8)
        def mk(cx=cx,cy=cy,r=r,col=col,filled=filled,lw=lw):
            def draw(c): cv2.circle(c,(cx,cy),r,col,-1 if filled else lw)
            return draw
        strokes.append(mk())

    fx=[fx_grain]
    if intensity>0.6: fx.append(lambda c: fx_glow(c,intensity*0.7,21))
    if rng.random()<0.3: fx.append(fx_mirror_h)
    fx+=[fx_chromatic, fx_vignette]
    return strokes, fx


def render_drip_field(pal, rng, intensity):
    """Dense drip field — rivers of paint, thick impasto, violent splatter."""
    h,w=CANVAS_H,WIDTH; strokes=[]

    # Background: not always black — sometimes a heavy dark colour
    bg = pal.bg_col()
    strokes.append(lambda c, bg=bg: c.__setitem__(slice(None), bg))

    # Paint background colour wash for depth
    bg2 = pal.c(rng=rng, idx=0, dh=120)
    def wash(c, bg2=bg2):
        overlay = c.copy()
        cv2.rectangle(overlay, (0,0), (w,h), bg2, -1)
        cv2.addWeighted(overlay, 0.15, c, 0.85, 0, dst=c)
    strokes.append(wash)

    n = int(40 + intensity * 120)   # up from 30+80

    # Mix 3 drip types for visual richness
    for i in range(n):
        drip_type = rng.choice(["river","blob_trail","vertical_pour"])
        col   = pal.rand(rng)
        col2  = pal.rand(rng)

        if drip_type == "river":
            # Wide flowing river of paint
            thick = rng.randint(max(2, int(intensity*4)), max(6, int(intensity*20)))
            x = rng.uniform(-20, w+20)
            y = rng.uniform(-30, h+30)
            speed = rng.uniform(3, 6 + intensity * 15)
            vx = rng.gauss(0, speed * 0.6)
            vy = rng.gauss(speed * 0.4, speed)
            chaos = rng.uniform(0.4, 1.2) * intensity
            steps = int(25 + rng.expovariate(0.006))
            pts = []
            for _ in range(steps):
                pts.append((int(np.clip(x,0,w-1)), int(np.clip(y,0,h-1))))
                vx += rng.gauss(0, chaos * 4)
                vy += rng.gauss(0, chaos * 2)
                x += vx; y += vy
                if x < -100 or x > w+100 or y < -100 or y > h+100: break
            # Splatter cluster at end
            drops = []
            if pts:
                lx, ly = pts[-1]
                n_drops = rng.randint(5, int(30 * intensity))
                for _ in range(n_drops):
                    dx = int(np.clip(lx + rng.gauss(0, 40*intensity), 0, w-1))
                    dy = int(np.clip(ly + rng.gauss(0, 40*intensity), 0, h-1))
                    dr = max(2, int(abs(rng.gauss(0, 15*intensity))))
                    drops.append((dx, dy, dr))
            alpha = rng.uniform(0.6, 1.0)
            def mk_river(pts=pts, col=col, thick=thick, drops=drops, alpha=alpha):
                def draw(c):
                    if len(pts) > 1:
                        if alpha >= 0.98:
                            cv2.polylines(c, [np.array(pts,np.int32).reshape(-1,1,2)], False, col, thick, cv2.LINE_AA)
                        else:
                            ov = c.copy()
                            cv2.polylines(ov, [np.array(pts,np.int32).reshape(-1,1,2)], False, col, thick, cv2.LINE_AA)
                            cv2.addWeighted(ov, alpha, c, 1-alpha, 0, dst=c)
                    for dx, dy, dr in drops:
                        cv2.circle(c, (dx,dy), dr, col, -1)
                return draw
            strokes.append(mk_river())

        elif drip_type == "blob_trail":
            # Chain of overlapping blobs — impasto texture
            cx = rng.randint(0, w); cy = rng.randint(0, h)
            n_blobs = rng.randint(8, int(25*intensity))
            base_r  = rng.randint(int(10*intensity), int(60*intensity))
            angle   = rng.uniform(0, math.pi*2)
            step_d  = rng.uniform(base_r*0.5, base_r*1.2)
            def mk_blobs(cx=cx, cy=cy, nb=n_blobs, br=base_r, ang=angle, sd=step_d, col=col, col2=col2):
                def draw(c):
                    x, y = cx, cy
                    for j in range(nb):
                        r = max(4, int(br * rng.uniform(0.5, 1.4)))
                        c_ = col if j%2==0 else col2
                        overlay = c.copy()
                        cv2.circle(overlay, (int(x),int(y)), r, c_, -1)
                        cv2.addWeighted(overlay, 0.7, c, 0.3, 0, dst=c)
                        ang2 = ang + rng.gauss(0, 0.5)
                        x += sd * math.cos(ang2)
                        y += sd * math.sin(ang2)
                return draw
            strokes.append(mk_blobs())

        else:  # vertical_pour
            # Vertical columns of dripping paint from top
            x = rng.randint(20, w-20)
            thick = rng.randint(int(3*intensity), int(25*intensity))
            length = rng.randint(int(h*0.2), int(h*0.9))
            n_drips = rng.randint(3, 12)
            def mk_pour(x=x, thick=thick, length=length, col=col, nd=n_drips):
                def draw(c):
                    y_start = rng.randint(-50, h//3)
                    pts = [(x + rng.randint(-thick//2, thick//2), y_start + i*4)
                           for i in range(length//4)]
                    if len(pts) > 1:
                        cv2.polylines(c, [np.array(pts,np.int32).reshape(-1,1,2)], False, col, thick, cv2.LINE_AA)
                    # Drip end bulge
                    if pts:
                        ex, ey = pts[-1]
                        cv2.circle(c, (ex, ey), thick*2, col, -1)
                return draw
            strokes.append(mk_pour())

    glow_r = int(20 + intensity * 25)
    return strokes, [
        lambda c: fx_glow(c, intensity*0.9, glow_r|1),
        fx_grain,
        lambda c: fx_chromatic(c, rng.randint(3, 8)),
        fx_vignette,
    ]


def render_geometric_storm(pal, rng, intensity):
    """Tempestade geométrica — shapes enormes se sobrepondo, cores que explodem."""
    h,w=CANVAS_H,WIDTH; strokes=[]

    # BG com cor de base visível
    bg_col = pal.bg_col()
    strokes.append(lambda c, bg=bg_col: c.__setitem__(slice(None), bg))
    # Segundo plano: retângulo de cor contrastante cobrindo metade da tela
    bg2 = pal.c(rng=rng, idx=1, dh=120)
    split = rng.choice(['h', 'v', 'd'])
    def bg_split(c, col=bg2, split=split):
        if split == 'h':
            c[h//2:, :] = col
        elif split == 'v':
            c[:, w//2:] = col
        else:
            cv2.fillPoly(c, [np.array([(0,0),(w,0),(0,h)], np.int32)], col)
    strokes.append(bg_split)

    n = int(50 + intensity*150)
    FORMS = ["circle","ring","rect","triangle","line","cross","arc","ellipse"]
    for i in range(n):
        form  = rng.choice(FORMS)
        cx    = rng.randint(-50, w+50)
        cy    = rng.randint(-50, h+50)
        # Tamanhos MUITO maiores — shapes que dominam o frame
        size  = int(rng.expovariate(0.003) + 20)
        size  = min(size, min(w,h)//2)
        col   = pal.c(rng=rng, idx=i, dh=rng.uniform(-40,40))
        lw    = rng.randint(2, max(3, int(intensity*10)))
        angle = rng.uniform(0, 360)
        alpha = rng.uniform(0.3, 0.95)

        if form == "circle":
            filled = rng.random() < 0.6
            def mk(cx=cx,cy=cy,r=size,col=col,filled=filled,lw=lw,alpha=alpha):
                def draw(c):
                    if alpha >= 0.95: cv2.circle(c,(cx,cy),r,col,-1 if filled else lw)
                    else:
                        ov=c.copy(); cv2.circle(ov,(cx,cy),r,col,-1 if filled else lw)
                        cv2.addWeighted(ov,alpha,c,1-alpha,0,dst=c)
                return draw
            strokes.append(mk())
        elif form == "ring":
            lw2 = max(3, size//4)
            strokes.append(lambda c,cx=cx,cy=cy,r=size,col=col,lw2=lw2:
                           cv2.circle(c,(cx,cy),max(5,r),col,lw2))
        elif form == "rect":
            rw = rng.randint(size, size*3); rh = rng.randint(size, size*2)
            def mk(cx=cx,cy=cy,rw=rw,rh=rh,col=col,angle=angle,alpha=alpha):
                def draw(c):
                    box = cv2.boxPoints(((cx,cy),(rw,rh),angle))
                    if alpha >= 0.95: cv2.fillPoly(c,[np.int32(box)],col)
                    else:
                        ov=c.copy(); cv2.fillPoly(ov,[np.int32(box)],col)
                        cv2.addWeighted(ov,alpha,c,1-alpha,0,dst=c)
                return draw
            strokes.append(mk())
        elif form == "triangle":
            ar = math.radians(angle)
            def mk(cx=cx,cy=cy,size=size,col=col,ar=ar):
                def draw(c):
                    pts = np.array([(int(cx+size*math.cos(ar+i*2.094)),
                                     int(cy+size*math.sin(ar+i*2.094))) for i in range(3)],np.int32)
                    cv2.fillPoly(c,[pts],col)
                return draw
            strokes.append(mk())
        elif form == "line":
            ar = math.radians(angle); length = size*3
            x2 = int(cx+length*math.cos(ar)); y2 = int(cy+length*math.sin(ar))
            lw2 = max(2, lw)
            strokes.append(lambda c,cx=cx,cy=cy,x2=x2,y2=y2,col=col,lw2=lw2:
                           cv2.line(c,(cx,cy),(x2,y2),col,lw2,cv2.LINE_AA))
        elif form == "arc":
            sa = rng.randint(0,360); ea = sa+rng.randint(60,300)
            lw2 = max(3, lw*2)
            strokes.append(lambda c,cx=cx,cy=cy,r=max(10,size),col=col,lw2=lw2,sa=sa,ea=ea:
                           cv2.ellipse(c,(cx,cy),(r,max(1,int(r*rng.uniform(0.4,1.0)))),
                                      rng.uniform(0,360),sa,ea,col,lw2))
        elif form == "ellipse":
            rx = size; ry = max(8, int(size*rng.uniform(0.25,0.85)))
            filled2 = rng.random() < 0.6
            def mk(cx=cx,cy=cy,rx=rx,ry=ry,col=col,angle=angle,filled2=filled2,lw=lw,alpha=alpha):
                def draw(c):
                    if alpha >= 0.95:
                        cv2.ellipse(c,(cx,cy),(rx,ry),angle,0,360,col,-1 if filled2 else lw)
                    else:
                        ov=c.copy()
                        cv2.ellipse(ov,(cx,cy),(rx,ry),angle,0,360,col,-1 if filled2 else lw)
                        cv2.addWeighted(ov,alpha,c,1-alpha,0,dst=c)
                return draw
            strokes.append(mk())

    fx = [fx_grain]
    if pal.neon: fx.append(lambda c: fx_glow(c, 1.0, 27))
    if rng.random() < 0.4: fx.append(fx_mirror_quad)
    fx += [lambda c: fx_chromatic(c, rng.randint(4,10)), fx_contrast, fx_vignette]
    return strokes, fx


def render_lissajous_web(pal, rng, intensity):
    """Dense web of Lissajous curves — mathematical beauty."""
    h,w=CANVAS_H,WIDTH; strokes=[]
    strokes.append(lambda c: c.__setitem__(slice(None),pal.bg_col()))

    n=int(8+intensity*25)
    for i in range(n):
        cx=rng.randint(100,w-100); cy=rng.randint(80,h-80)
        rx=rng.randint(40,min(cx,w-cx)-10)
        ry=rng.randint(40,min(cy,h-cy)-10)
        a=rng.choice([1,2,3,4,5,6]); b=rng.choice([1,2,3,4,5,6])
        delta=rng.uniform(0,math.pi*2)
        col=pal.c(rng=rng,idx=i,dh=i*11)
        lw=max(1,rng.randint(1,4))
        n_pts=rng.randint(300,1500)
        def mk(cx=cx,cy=cy,rx=rx,ry=ry,a=a,b=b,delta=delta,col=col,lw=lw,n=n_pts):
            def draw(c):
                pts=[]
                for j in range(n):
                    t=2*math.pi*j/n
                    pts.append((int(cx+rx*math.sin(a*t+delta)),
                                int(cy+ry*math.sin(b*t))))
                cv2.polylines(c,[np.array(pts,np.int32).reshape(-1,1,2)],True,col,lw,cv2.LINE_AA)
            return draw
        strokes.append(mk())

    return strokes, [lambda c: fx_glow(c,intensity*0.9,25), fx_chromatic,
                     lambda c: fx_blur_radial(c,strength=intensity*0.3),
                     fx_grain, fx_vignette]


def render_noise_landscape(pal, rng, intensity):
    """Perlin-like noise como campo de cor + overlays."""
    h,w=CANVAS_H,WIDTH; strokes=[]

    octaves=int(2+intensity*4)
    scales=[rng.uniform(3,12)*(2**i) for i in range(octaves)]
    weights=[1/(2**i) for i in range(octaves)]

    # Pré-computa o campo noise (rápido com numpy)
    Y,X=np.ogrid[:h,:w]
    field=np.zeros((h,w),dtype=np.float32)
    for scale,weight in zip(scales,weights):
        v=(np.sin(X/w*scale*1.1+rng.uniform(0,6))*
           np.sin(Y/h*scale*0.9+rng.uniform(0,6)))
        field+=v*weight
    field=(field-field.min())/(field.max()-field.min()+1e-5)

    # Pré-computa imagem HSV do campo
    H_=((pal.hues[0]+field*180)%360/2).astype(np.uint8)
    S_=np.clip(pal.sat*200+field*40,0,255).astype(np.uint8)
    V_=np.clip(field*220+20,0,255).astype(np.uint8)
    field_img = cv2.cvtColor(cv2.merge([H_,S_,V_]),cv2.COLOR_HSV2BGR)

    def draw_bg(c): c[:] = field_img
    strokes.append(draw_bg)

    # Isocurvas como strokes individuais
    for threshold in np.linspace(0.2,0.8,int(4+intensity*8)):
        mask=np.abs(field-threshold)<0.015
        col=pal.c(rng=rng,dh=float(threshold)*120)
        def mk_iso(m=mask,col=col):
            def draw(c): c[m]=col
            return draw
        strokes.append(mk_iso())

    # Overlay geométrico
    n_geo=int(5+intensity*15)
    for _ in range(n_geo):
        cx=rng.randint(50,w-50); cy=rng.randint(50,h-50)
        r=rng.randint(20,int(80*intensity))
        col=pal.contrast(rng)
        filled=rng.random()<0.3
        lw=rng.randint(1,5)
        strokes.append(lambda c,cx=cx,cy=cy,r=r,col=col,filled=filled,lw=lw:
                       cv2.circle(c,(cx,cy),r,col,-1 if filled else lw))

    return strokes, [lambda c: fx_glow(c,intensity*0.5,21),
                     fx_chromatic, fx_grain, fx_vignette]


# ─────────────────────────────────────────────────────────────────
# 6 NOVOS ENGINES
# ─────────────────────────────────────────────────────────────────

def render_reaction_diffusion(pal, rng, intensity):
    """
    Padrões de Turing via Gray-Scott. Calcula on-demand — sem pré-computação,
    sem acúmulo de RAM. O padrão evolui ao vivo na tela.
    """
    h, w = CANVAS_H, WIDTH
    presets = [
        (0.055, 0.062), (0.035, 0.065), (0.025, 0.055),
        (0.039, 0.058), (0.014, 0.054), (0.022, 0.059),
    ]
    f, k = rng.choice(presets)
    Du, Dv = 0.21, 0.105
    dt = 1.0
    n_frames = 40
    total_steps = int(800 + intensity * 1200)
    steps_per_frame = max(1, total_steps // n_frames)
    scale = 4
    sh, sw = h // scale, w // scale

    U = np.ones((sh, sw), dtype=np.float32)
    V = np.zeros((sh, sw), dtype=np.float32)
    lap_kernel = np.array([[0.05,0.2,0.05],[0.2,-1.0,0.2],[0.05,0.2,0.05]], dtype=np.float32)

    n_seeds = rng.randint(3, 8)
    for _ in range(n_seeds):
        cy2 = rng.randint(sh//4, 3*sh//4)
        cx2 = rng.randint(sw//4, 3*sw//4)
        r2  = rng.randint(2, max(3, int(min(sh,sw)*0.08)))
        U[cy2-r2:cy2+r2, cx2-r2:cx2+r2] = 0.5
        V[cy2-r2:cy2+r2, cx2-r2:cx2+r2] = 0.25

    n_hues = len(pal.hues)
    state = {"U": U, "V": V}  # mutável dentro dos closures

    def mk_rd_frame(spf):
        def draw(c):
            U2, V2 = state["U"], state["V"]
            for _ in range(spf):
                lU = cv2.filter2D(U2, -1, lap_kernel)
                lV = cv2.filter2D(V2, -1, lap_kernel)
                uvv = U2 * V2 * V2
                U2 = np.clip(U2 + (Du*lU - uvv + f*(1.0-U2)) * dt, 0, 1)
                V2 = np.clip(V2 + (Dv*lV + uvv - (k+f)*V2)   * dt, 0, 1)
            state["U"], state["V"] = U2, V2
            V_up = cv2.resize(V2, (w, h), interpolation=cv2.INTER_LINEAR)
            V_n  = (V_up - V_up.min()) / (V_up.max() - V_up.min() + 1e-5)
            H_ = np.zeros((h,w), dtype=np.uint8)
            S_ = np.full((h,w), int(pal.sat*240), dtype=np.uint8)
            V_ = np.zeros((h,w), dtype=np.uint8)
            for i in range(n_hues):
                lo = i/n_hues; hi = (i+1)/n_hues
                mask = (V_n >= lo) & (V_n < hi)
                if not mask.any(): continue
                t = np.clip((V_n-lo)/(hi-lo+1e-5), 0, 1)
                h1 = pal.hues[i]; h2 = pal.hues[(i+1)%n_hues]
                H_[mask] = (((h1 + t[mask]*(h2-h1)) % 360) / 2).astype(np.uint8)
                V_[mask] = np.clip(120 + V_n[mask]*135, 0, 255).astype(np.uint8)
            c[:] = cv2.cvtColor(cv2.merge([H_, S_, V_]), cv2.COLOR_HSV2BGR)
        return draw

    strokes = [mk_rd_frame(steps_per_frame) for _ in range(n_frames)]
    return strokes, [
        lambda c: fx_glow(c, intensity*0.6, 21),
        fx_chromatic, fx_grain, fx_vignette,
    ]


def render_particle_storm(pal, rng, intensity):
    """
    Sistema de partículas com física. Calcula on-demand — acumula ao vivo
    sem pré-computar frames, sem explodir a RAM.
    """
    h, w = CANVAS_H, WIDTH
    np_rng = np.random.default_rng(rng.randint(0, 2**31))

    n_particles = int(2000 + intensity * 4000)  # reduzido para não travar
    n_attractors = rng.randint(2, 5)
    attractors = [(rng.uniform(w*0.1,w*0.9), rng.uniform(h*0.1,h*0.9),
                   rng.uniform(-1.2,2.5)*intensity) for _ in range(n_attractors)]

    mode = rng.choice(['burst', 'spiral_in', 'uniform'])
    if mode == 'burst':
        cx2 = w*rng.uniform(0.3,0.7); cy2 = h*rng.uniform(0.3,0.7)
        angles = np_rng.uniform(0, 2*math.pi, n_particles)
        speeds = np_rng.exponential(intensity*80, n_particles)
        px = (cx2 + np.cos(angles)*speeds*0.3).astype(np.float32)
        py = (cy2 + np.sin(angles)*speeds*0.3).astype(np.float32)
        vx = (np.cos(angles)*speeds*0.5).astype(np.float32)
        vy = (np.sin(angles)*speeds*0.5).astype(np.float32)
    elif mode == 'spiral_in':
        t2 = np_rng.uniform(0, 6*math.pi, n_particles)
        r2 = t2/(6*math.pi)*min(w,h)*0.45
        px = (w/2 + np.cos(t2)*r2).astype(np.float32)
        py = (h/2 + np.sin(t2)*r2).astype(np.float32)
        vx = np_rng.normal(0,2,n_particles).astype(np.float32)
        vy = np_rng.normal(0,2,n_particles).astype(np.float32)
    else:
        px = np_rng.uniform(0,w,n_particles).astype(np.float32)
        py = np_rng.uniform(0,h,n_particles).astype(np.float32)
        vx = np_rng.normal(0,intensity*3,n_particles).astype(np.float32)
        vy = np_rng.normal(0,intensity*3,n_particles).astype(np.float32)

    total_steps = int(60 + intensity * 80)
    friction = rng.uniform(0.92, 0.98)
    n_frames = 40
    steps_per_frame = max(1, total_steps // n_frames)
    n_hues = len(pal.hues)
    bg = pal.bg_col()

    state = {"px": px, "py": py, "vx": vx, "vy": vy,
             "acc": np.zeros((h,w), dtype=np.float32)}

    def mk_ps_frame(spf):
        def draw(c):
            px2,py2,vx2,vy2 = state["px"],state["py"],state["vx"],state["vy"]
            acc = state["acc"]
            for _ in range(spf):
                for ax,ay,strength in attractors:
                    dx=ax-px2; dy=ay-py2
                    dist2=dx*dx+dy*dy+400
                    force=strength*800/dist2
                    vx2 += force*dx/np.sqrt(dist2+1)
                    vy2 += force*dy/np.sqrt(dist2+1)
                vx2 *= friction; vy2 *= friction
                px2 += vx2; py2 += vy2
                px2 = np.clip(px2,0,w-1); py2 = np.clip(py2,0,h-1)
                vx2[px2<=0]*=-1; vx2[px2>=w-1]*=-1
                vy2[py2<=0]*=-1; vy2[py2>=h-1]*=-1
            xi = np.clip(px2.astype(np.int32),0,w-1)
            yi = np.clip(py2.astype(np.int32),0,h-1)
            np.add.at(acc,(yi,xi),1)
            state["px"],state["py"],state["vx"],state["vy"] = px2,py2,vx2,vy2
            acc_n = np.log1p(acc)
            mx = acc_n.max()
            if mx > 0: acc_n = acc_n/mx
            H_ = np.full((h,w), int(pal.hues[0]/2), dtype=np.uint8)
            S_ = np.full((h,w), int(pal.sat*245), dtype=np.uint8)
            V_ = np.full((h,w), int(bg[2]*0.3/255*40+5), dtype=np.uint8)
            for i in range(n_hues):
                lo=i/n_hues; hi=(i+1)/n_hues
                mask=(acc_n>=lo)&(acc_n<hi)&(acc_n>0.01)
                if not mask.any(): continue
                t_v=(acc_n[mask]-lo)/(hi-lo+1e-5)
                h1=pal.hues[i]; h2=pal.hues[(i+1)%n_hues]
                H_[mask]=(((h1+t_v*(h2-h1))%360)/2).astype(np.uint8)
                V_[mask]=np.clip(80+acc_n[mask]*175,0,255).astype(np.uint8)
            c[:] = cv2.cvtColor(cv2.merge([H_,S_,V_]),cv2.COLOR_HSV2BGR)
        return draw

    strokes = [mk_ps_frame(steps_per_frame) for _ in range(n_frames)]
    return strokes, [
        lambda c: fx_glow(c, intensity*1.4, 31),
        lambda c: fx_chromatic(c, rng.randint(3,8)),
        fx_vignette,
    ]


def render_gestural_brush(pal, rng, intensity):
    """
    Pinceladas gestuais com variação de pressão — imita tinta real.
    Cada pincelada tem espessura variável, transparência e splitting nas pontas.
    """
    h, w = CANVAS_H, WIDTH
    strokes = []

    # Fundo: lavado de cor base como gesso
    bg = pal.bg_col()
    tint = pal.c(rng=rng, idx=0)
    def bg_wash(c, bg=bg, tint=tint):
        c[:] = bg
        overlay = c.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), tint, -1)
        cv2.addWeighted(overlay, 0.18, c, 0.82, 0, dst=c)
    strokes.append(bg_wash)

    # Pinceladas grandes de fundo
    n_bg = int(3 + intensity * 6)
    for _ in range(n_bg):
        col = pal.rand(rng)
        # Trajetória: bezier 4 pontos
        p0 = (rng.randint(-80, w+80), rng.randint(-80, h+80))
        p1 = (rng.randint(0, w), rng.randint(0, h))
        p2 = (rng.randint(0, w), rng.randint(0, h))
        p3 = (rng.randint(-80, w+80), rng.randint(-80, h+80))
        base_thick = rng.randint(int(30*intensity), int(120*intensity))
        alpha = rng.uniform(0.35, 0.75)
        def mk_bg_stroke(p0=p0,p1=p1,p2=p2,p3=p3,col=col,bt=base_thick,alpha=alpha):
            def draw(c):
                pts = []
                n2 = 80
                for i in range(n2+1):
                    t2 = i/n2
                    mt = 1-t2
                    x2 = int(mt**3*p0[0]+3*mt**2*t2*p1[0]+3*mt*t2**2*p2[0]+t2**3*p3[0])
                    y2 = int(mt**3*p0[1]+3*mt**2*t2*p1[1]+3*mt*t2**2*p2[1]+t2**3*p3[1])
                    # Pressão: máxima no meio, zero nas pontas
                    pressure = math.sin(t2 * math.pi)
                    thick = max(1, int(bt * pressure))
                    pts.append((x2, y2, thick))
                overlay = c.copy()
                for i in range(len(pts)-1):
                    x2,y2,t2 = pts[i]; x3,y3,_ = pts[i+1]
                    cv2.line(overlay,(x2,y2),(x3,y3),col,max(1,t2),cv2.LINE_AA)
                cv2.addWeighted(overlay,alpha,c,1-alpha,0,dst=c)
            return draw
        strokes.append(mk_bg_stroke())

    # Pinceladas finas de detalhe — orientadas em direções específicas
    n_detail = int(8 + intensity * 20)
    for _ in range(n_detail):
        col = pal.rand(rng)
        angle = rng.uniform(0, math.pi)
        length = rng.uniform(60, 350) * intensity
        cx2 = rng.randint(0, w); cy2 = rng.randint(0, h)
        p0 = (int(cx2 - math.cos(angle)*length/2), int(cy2 - math.sin(angle)*length/2))
        p3 = (int(cx2 + math.cos(angle)*length/2), int(cy2 + math.sin(angle)*length/2))
        # Curvatura aleatória
        perp = angle + math.pi/2
        bend = rng.gauss(0, length*0.25)
        p1 = (int(cx2 - math.cos(angle)*length/6 + math.cos(perp)*bend),
               int(cy2 - math.sin(angle)*length/6 + math.sin(perp)*bend))
        p2 = (int(cx2 + math.cos(angle)*length/6 - math.cos(perp)*bend),
               int(cy2 + math.sin(angle)*length/6 - math.sin(perp)*bend))
        base_thick = rng.randint(2, max(3, int(25*intensity)))
        alpha = rng.uniform(0.55, 0.95)
        # Splitting nas pontas (filetes)
        split = rng.random() < 0.4
        def mk_detail(p0=p0,p1=p1,p2=p2,p3=p3,col=col,bt=base_thick,alpha=alpha,split=split):
            def draw(c):
                pts = []
                n2 = 60
                for i in range(n2+1):
                    t2 = i/n2; mt = 1-t2
                    x2 = int(mt**3*p0[0]+3*mt**2*t2*p1[0]+3*mt*t2**2*p2[0]+t2**3*p3[0])
                    y2 = int(mt**3*p0[1]+3*mt**2*t2*p1[1]+3*mt*t2**2*p2[1]+t2**3*p3[1])
                    pressure = math.sin(t2 * math.pi) ** 0.7
                    thick = max(1, int(bt * pressure))
                    pts.append((x2, y2, thick))
                overlay = c.copy()
                for i in range(len(pts)-1):
                    x2,y2,t2 = pts[i]; x3,y3,_ = pts[i+1]
                    cv2.line(overlay,(x2,y2),(x3,y3),col,max(1,t2),cv2.LINE_AA)
                if split and len(pts) > 4:
                    # Filetes na ponta final
                    ex,ey,_ = pts[-1]; bx,by,_ = pts[-5]
                    dx = ex-bx; dy = ey-by
                    norm = math.hypot(dx,dy)+1
                    for s in [-1,1]:
                        fx2 = int(ex + (-dy/norm)*s*bt*0.6)
                        fy2 = int(ey + (dx/norm)*s*bt*0.6)
                        cv2.line(overlay,(ex,ey),(fx2,fy2),col,max(1,bt//3),cv2.LINE_AA)
                cv2.addWeighted(overlay,alpha,c,1-alpha,0,dst=c)
            return draw
        strokes.append(mk_detail())

    return strokes, [
        fx_grain,
        lambda c: fx_chromatic(c, rng.randint(2, 5)),
        fx_vignette,
    ]


def render_cellular_automata(pal, rng, intensity):
    """
    Autômatos celulares coloridos — emite 1 stroke por geração.
    O padrão evolui ao vivo na tela, como vida artificial emergindo.
    """
    h, w = CANVAS_H, WIDTH
    # Use numpy RNG for array operations (rng is stdlib random.Random)
    np_rng = np.random.RandomState(rng.randint(0, 2**31))

    scale = rng.randint(3, 7)
    gh, gw = h // scale, w // scale

    n_states = rng.randint(3, 7)
    mode = rng.choice(['life', 'cyclic', 'majority', 'cave'])

    if mode == 'life':
        birth_pool = list(range(3, 6))
        survive_pool = list(range(2, 6))
        birth_set   = set(rng.sample(birth_pool, min(rng.randint(1, 3), len(birth_pool))))
        survive_set = set(rng.sample(survive_pool, min(rng.randint(2, 4), len(survive_pool))))
        grid = (np_rng.random((gh, gw)) < rng.uniform(0.3, 0.55)).astype(np.int32)
        total_steps = int(40 + intensity*80)
    elif mode == 'cyclic':
        grid = np_rng.randint(0, n_states, (gh, gw)).astype(np.int32)
        total_steps = int(60 + intensity*100)
    elif mode == 'cave':
        grid = (np_rng.random((gh, gw)) < 0.45).astype(np.int32)
        total_steps = int(5 + intensity*8)
    else:  # majority
        grid = np_rng.randint(0, n_states, (gh, gw)).astype(np.int32)
        total_steps = int(30 + intensity*50)

    bg_col = pal.bg_col()
    color_map = [bg_col]
    for i in range(1, n_states):
        color_map.append(pal.c(rng=rng, idx=i, dh=i*40))

    state = {"grid": grid}

    def mk_ca_frame(mode, n_states, birth_set, survive_set, cm):
        def draw(c):
            g = state["grid"]
            if mode == 'life':
                kernel = np.ones((3,3),np.float32); kernel[1,1]=0
                nbrs = cv2.filter2D(g.astype(np.float32),-1,kernel).astype(np.int32)
                new = np.zeros_like(g)
                for b in (birth_set or set()):
                    new[g==0] |= (nbrs[g==0]==b).astype(np.int32)
                for s in (survive_set or set()):
                    new[g==1] |= (nbrs[g==1]==s).astype(np.int32)
                state["grid"] = new
            elif mode == 'cyclic':
                new = g.copy()
                kernel = np.ones((3,3),np.float32)
                for s in range(n_states):
                    ns2 = (s+1)%n_states
                    nn = cv2.filter2D((g==ns2).astype(np.float32),-1,kernel)
                    new[(g==s)&(nn>=1)] = ns2
                state["grid"] = new
            elif mode == 'cave':
                kernel = np.ones((3,3),np.float32); kernel[1,1]=0
                nbrs = cv2.filter2D(g.astype(np.float32),-1,kernel).astype(np.int32)
                state["grid"] = ((g==1)&(nbrs>=4)|(g==0)&(nbrs>=5)).astype(np.int32)
            else:
                kernel = np.ones((3,3),np.float32)
                cnt = np.zeros((g.shape[0],g.shape[1],n_states),np.float32)
                for s in range(n_states):
                    cnt[:,:,s] = cv2.filter2D((g==s).astype(np.float32),-1,kernel)
                state["grid"] = np.argmax(cnt,axis=2).astype(np.int32)
            g2 = state["grid"]
            grid_up = cv2.resize(g2.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
            for s in range(min(n_states,len(cm))):
                mask = grid_up==s
                if mask.any(): c[mask] = cm[s]
            edges = cv2.Canny(grid_up.astype(np.uint8)*40,40,120)
            c[edges>0] = pal.black()
        return draw

    strokes = [mk_ca_frame(mode, n_states,
                           birth_set if mode=='life' else None,
                           survive_set if mode=='life' else None,
                           color_map) for _ in range(total_steps)]

    # Overlay shapes
    n_overlay = int(3 + intensity * 8)
    for _ in range(n_overlay):
        col = pal.rand(rng)
        cx2 = rng.randint(50, w-50); cy2 = rng.randint(50, h-50)
        r2  = rng.randint(15, int(60*intensity))
        alpha = rng.uniform(0.3, 0.6)
        def mk_ov(cx2=cx2,cy2=cy2,r2=r2,col=col,alpha=alpha):
            def draw(c):
                overlay = c.copy()
                cv2.circle(overlay,(cx2,cy2),r2,col,-1)
                cv2.addWeighted(overlay,alpha,c,1-alpha,0,dst=c)
            return draw
        strokes.append(mk_ov())

    return strokes, [
        lambda c: fx_glow(c, intensity*0.5, 15),
        fx_grain,
        fx_chromatic,
        fx_vignette,
    ]


def render_calligraphy(pal, rng, intensity):
    """
    Caligrafia gestual — traços de pena com alma, não computador.
    Combina traços grossos e finos, tinta seca, respingos e espaço vazio intencional.
    """
    h, w = CANVAS_H, WIDTH
    strokes = []

    # Fundo: papel — branco sujo ou escuro profundo
    if pal.dark:
        bg = pal.bg_col()
        paper = bg
    else:
        paper = (245, 242, 235)  # off-white quente
    strokes.append(lambda c, p=paper: c.__setitem__(slice(None), p))

    # Manchas de tinta no fundo (wash)
    n_wash = rng.randint(2, 5)
    for _ in range(n_wash):
        col = pal.rand(rng)
        cx2 = rng.randint(0, w); cy2 = rng.randint(0, h)
        rw2 = rng.randint(w//6, w//2); rh2 = rng.randint(h//8, h//3)
        ang2 = rng.uniform(0,180)
        alpha = rng.uniform(0.05, 0.2)
        def mk_wash(cx2=cx2,cy2=cy2,rw2=rw2,rh2=rh2,ang2=ang2,col=col,alpha=alpha):
            def draw(c):
                ov = c.copy()
                cv2.ellipse(ov,(cx2,cy2),(rw2,rh2),ang2,0,360,col,-1)
                cv2.addWeighted(ov,alpha,c,1-alpha,0,dst=c)
            return draw
        strokes.append(mk_wash())

    # Traços principais — grandes, gestuais, com variação de espessura brutal
    n_main = int(3 + intensity * 8)
    for _ in range(n_main):
        col = pal.rand(rng)
        # Trajetória: linha com curvatura orgânica
        start_x = rng.randint(int(w*0.05), int(w*0.4))
        start_y = rng.randint(int(h*0.1), int(h*0.9))
        end_x   = rng.randint(int(w*0.6), int(w*0.95))
        end_y   = rng.randint(int(h*0.1), int(h*0.9))
        n_pts   = rng.randint(40, 100)
        max_thick = rng.randint(int(20*intensity), int(80*intensity))
        alpha   = rng.uniform(0.7, 1.0)
        # Pontos de controle para variação orgânica
        ctrl_x  = rng.randint(w//4, 3*w//4)
        ctrl_y  = rng.randint(h//4, 3*h//4)
        dry_ink = rng.random() < 0.5   # tinta seca = transparência nas bordas
        def mk_main(sx=start_x,sy=start_y,ex=end_x,ey=end_y,cx2=ctrl_x,cy2=ctrl_y,
                    n2=n_pts,mt=max_thick,col=col,alpha=alpha,dry=dry_ink):
            def draw(c):
                prev = None
                overlay = c.copy()
                for i in range(n2+1):
                    t2 = i/n2
                    # Quadratic bezier
                    x2 = int((1-t2)**2*sx + 2*(1-t2)*t2*cx2 + t2**2*ex)
                    y2 = int((1-t2)**2*sy + 2*(1-t2)*t2*cy2 + t2**2*ey)
                    # Pressão: curva que pode ter pico assimétrico
                    pressure = math.pow(math.sin(t2*math.pi), 0.6)
                    thick = max(1, int(mt * pressure))
                    if dry:
                        # Tinta seca: adiciona ruído na espessura
                        thick = max(1, thick + rng.randint(-thick//3, thick//3))
                    if prev:
                        cv2.line(overlay, prev, (x2,y2), col, thick, cv2.LINE_AA)
                    prev = (x2, y2)
                cv2.addWeighted(overlay, alpha, c, 1-alpha, 0, dst=c)
            return draw
        strokes.append(mk_main())

    # Traços finos de detalhe — como pincel fino sobre o grosso
    n_fine = int(5 + intensity * 15)
    for _ in range(n_fine):
        col = pal.c(rng=rng, dh=rng.uniform(30, 120))
        x1 = rng.randint(0, w); y1 = rng.randint(0, h)
        ang = rng.uniform(0, math.pi)
        length = rng.uniform(30, 200) * intensity
        x2 = int(x1 + math.cos(ang) * length)
        y2 = int(y1 + math.sin(ang) * length)
        lw = rng.randint(1, max(2, int(6*intensity)))
        strokes.append(lambda c,x1=x1,y1=y1,x2=x2,y2=y2,col=col,lw=lw:
                       cv2.line(c,(x1,y1),(x2,y2),col,lw,cv2.LINE_AA))

    # Respingos de tinta
    n_splat = int(20 + intensity*80)
    for _ in range(n_splat):
        col = pal.rand(rng)
        sx = rng.randint(0, w); sy = rng.randint(0, h)
        sr = max(1, int(abs(rng.gauss(0, 5*intensity))))
        strokes.append(lambda c,sx=sx,sy=sy,sr=sr,col=col:
                       cv2.circle(c,(sx,sy),sr,col,-1))

    return strokes, [
        fx_grain,
        lambda c: fx_vignette(c, 0.6),
    ]


def render_collage_layers(pal, rng, intensity):
    """
    Colagem de camadas — combina dois engines diferentes com blend modes.
    O resultado é sempre único: uma coisa *mais* outra coisa = algo completamente novo.
    """
    h, w = CANVAS_H, WIDTH

    # Escolhe 2 engines base diferentes para combinar
    base_engines = [
        render_plasma_organic,
        render_fractal_chaos,
        render_geometric_storm,
        render_wave_interference,
        render_noise_landscape,
        render_lissajous_web,
        render_drip_field,
        render_vortex_lines,
    ]
    rng.shuffle(base_engines)
    engine_a = base_engines[0]
    engine_b = base_engines[1]

    # Paletas ligeiramente diferentes para cada camada
    pal_b_name = rng.choice(list(PALETTE_PRESETS.keys()))
    pal_b = Pal(pal_b_name, rng)

    # Blend modes disponíveis
    blend_mode = rng.choice(['screen', 'multiply', 'overlay', 'difference', 'add'])
    layer_alpha = rng.uniform(0.3, 0.7)

    # Máscara: qual região da segunda camada aparece
    mask_type = rng.choice(['full', 'radial', 'diagonal', 'strips', 'random'])

    def build_mask():
        mask = np.ones((h, w), dtype=np.float32)
        if mask_type == 'radial':
            Y, X = np.ogrid[:h, :w]
            cx2 = rng.randint(w//4, 3*w//4)
            cy2 = rng.randint(h//4, 3*h//4)
            dist = np.sqrt((X-cx2)**2 + (Y-cy2)**2)
            mask = np.clip(1 - dist / (max(w,h)*0.45), 0, 1)
        elif mask_type == 'diagonal':
            Y, X = np.ogrid[:h, :w]
            mask = np.clip((X/w + Y/h), 0, 1)
            if rng.random() < 0.5: mask = 1 - mask
        elif mask_type == 'strips':
            freq = rng.randint(3, 10)
            Y, X = np.ogrid[:h, :w]
            ang = rng.uniform(0, math.pi)
            proj = X*math.cos(ang) + Y*math.sin(ang)
            mask = (np.sin(proj * freq * math.pi / max(w,h)) + 1) / 2
        elif mask_type == 'random':
            mask = np.random.uniform(0, 1, (h, w)).astype(np.float32)
            mask = cv2.GaussianBlur(mask, (51, 51), 0)
            mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-5)
        return mask

    def blend(a, b, mode):
        af = a.astype(np.float32) / 255.0
        bf = b.astype(np.float32) / 255.0
        if mode == 'screen':
            out = 1 - (1-af)*(1-bf)
        elif mode == 'multiply':
            out = af * bf
        elif mode == 'overlay':
            out = np.where(af < 0.5, 2*af*bf, 1 - 2*(1-af)*(1-bf))
        elif mode == 'difference':
            out = np.abs(af - bf)
        else:  # add
            out = np.clip(af + bf * 0.7, 0, 1)
        return np.clip(out * 255, 0, 255).astype(np.uint8)

    # Pré-computa as duas camadas AGORA (na inicialização do engine, não no stroke)
    canvas_a = np.zeros((h, w, 3), dtype=np.uint8)
    strokes_a, fx_a = engine_a(pal, rng, intensity)
    for s in strokes_a:
        try: s(canvas_a)
        except: pass
    for fx in fx_a:
        try: fx(canvas_a)
        except: pass

    canvas_b = np.zeros((h, w, 3), dtype=np.uint8)
    strokes_b, fx_b = engine_b(pal_b, rng, max(0.5, intensity - 0.1))
    for s in strokes_b:
        try: s(canvas_b)
        except: pass
    for fx in fx_b:
        try: fx(canvas_b)
        except: pass

    blended_pre = blend(canvas_a, canvas_b, blend_mode)
    mask_pre    = build_mask()[:,:,np.newaxis]
    result_pre  = np.clip(
        canvas_a.astype(np.float32) * (1 - mask_pre * layer_alpha) +
        blended_pre.astype(np.float32) * (mask_pre * layer_alpha),
        0, 255).astype(np.uint8)

    def draw_collage(c):
        c[:] = result_pre

    return [draw_collage], [
        lambda c: fx_glow(c, intensity * 0.7, 25),
        lambda c: fx_chromatic(c, rng.randint(3, 8)),
        fx_grain,
        fx_vignette,
    ]


# ─────────────────────────────────────────────────────────────────
# 5 ENGINES FIGURATIVOS
# Formas reconhecíveis distorcidas — a identidade do Salvador
# encontra o corpo humano, a arquitetura, o olho que observa.
# ─────────────────────────────────────────────────────────────────

def _bezier(p0, p1, p2, p3, n=60):
    """Retorna lista de pontos de uma curva bezier cúbica."""
    pts = []
    for i in range(n + 1):
        t = i / n; mt = 1 - t
        x = int(mt**3*p0[0] + 3*mt**2*t*p1[0] + 3*mt*t**2*p2[0] + t**3*p3[0])
        y = int(mt**3*p0[1] + 3*mt**2*t*p1[1] + 3*mt*t**2*p2[1] + t**3*p3[1])
        pts.append((x, y))
    return pts


def render_skull_field(pal, rng, intensity):
    """
    Campo de crânios — de 1 dominante a dezenas fragmentados.
    Cada crânio é construído de curvas bezier distorcidas, nunca simétrico.
    Francis Bacon encontra o gerador procedural.
    """
    h, w = CANVAS_H, WIDTH
    strokes = []

    bg = pal.bg_col()
    strokes.append(lambda c, bg=bg: c.__setitem__(slice(None), bg))

    # Wash de cor sobre o fundo para dar profundidade
    wash_col = pal.c(rng=rng, idx=1, dh=60)
    def do_wash(c, col=wash_col):
        ov = c.copy()
        cv2.rectangle(ov, (0, 0), (w, h), col, -1)
        cv2.addWeighted(ov, 0.12, c, 0.88, 0, dst=c)
    strokes.append(do_wash)

    n_skulls = rng.choice([1, 1, 2, 3, 5, 8])
    distortion = intensity * rng.uniform(0.4, 1.2)

    def make_skull(cx, cy, size, col, col2, alpha, rng2):
        """Constrói um crânio bezier distorcido como lista de strokes."""
        result = []
        d = distortion

        # ── Caixa craniana ──────────────────────────────────────
        # Elipse superior com perturbações
        n_skull_pts = 28
        skull_pts = []
        for i in range(n_skull_pts):
            ang = 2 * math.pi * i / n_skull_pts
            # Raio base elíptico + deformação senoidal + ruído
            rx = size * (1.0 + d * 0.3 * math.sin(ang * 3 + rng2.uniform(0, 6)))
            ry = size * 0.82 * (1.0 + d * 0.2 * math.sin(ang * 2 + rng2.uniform(0, 6)))
            nx = rng2.gauss(0, size * d * 0.08)
            ny = rng2.gauss(0, size * d * 0.08)
            skull_pts.append((
                int(cx + rx * math.cos(ang) + nx),
                int(cy - size * 0.1 + ry * math.sin(ang) + ny)
            ))
        skull_arr = np.array(skull_pts, np.int32)

        def draw_skull_body(c, arr=skull_arr, col=col, alpha=alpha):
            ov = c.copy()
            cv2.fillPoly(ov, [arr], col)
            cv2.addWeighted(ov, alpha, c, 1 - alpha, 0, dst=c)
            cv2.polylines(c, [arr], True, col2, max(1, int(size * 0.04)), cv2.LINE_AA)
        result.append(draw_skull_body)

        # ── Mandíbula ────────────────────────────────────────────
        jaw_y = cy + size * 0.45
        jaw_w = size * (0.55 + d * rng2.uniform(-0.1, 0.2))
        jaw_h = size * (0.38 + d * rng2.uniform(-0.05, 0.15))
        jaw_pts = [
            (int(cx - jaw_w + rng2.gauss(0, size*d*0.06)), int(jaw_y + rng2.gauss(0, size*d*0.04))),
            (int(cx - jaw_w * 0.3 + rng2.gauss(0, size*d*0.05)), int(jaw_y + jaw_h * 0.3)),
            (int(cx + rng2.gauss(0, size*d*0.05)), int(jaw_y + jaw_h + rng2.gauss(0, size*d*0.08))),
            (int(cx + jaw_w * 0.3 + rng2.gauss(0, size*d*0.05)), int(jaw_y + jaw_h * 0.3)),
            (int(cx + jaw_w + rng2.gauss(0, size*d*0.06)), int(jaw_y + rng2.gauss(0, size*d*0.04))),
        ]
        jaw_arr = np.array(jaw_pts, np.int32)
        def draw_jaw(c, arr=jaw_arr, col=col, col2=col2, alpha=alpha):
            ov = c.copy()
            cv2.fillPoly(ov, [arr], col)
            cv2.addWeighted(ov, alpha * 0.9, c, 1 - alpha * 0.9, 0, dst=c)
            cv2.polylines(c, [arr], False, col2, max(1, int(size * 0.035)), cv2.LINE_AA)
        result.append(draw_jaw)

        # ── Órbitas oculares ─────────────────────────────────────
        eye_y = cy - size * 0.08
        for ex_off in [-0.28, 0.28]:
            ex = cx + int(size * ex_off + rng2.gauss(0, size * d * 0.06))
            ey = int(eye_y + rng2.gauss(0, size * d * 0.06))
            erx = int(size * (0.16 + d * rng2.uniform(-0.03, 0.06)))
            ery = int(size * (0.13 + d * rng2.uniform(-0.03, 0.06)))
            angle_tilt = rng2.uniform(-20, 20) * d
            darkness = pal.black()
            def draw_orbit(c, ex=ex, ey=ey, erx=erx, ery=ery, tilt=angle_tilt, dark=darkness):
                cv2.ellipse(c, (ex, ey), (max(3, erx), max(2, ery)),
                            tilt, 0, 360, dark, -1)
                # Pupila – ponto de luz
                px2 = int(ex + erx * 0.3 + rng2.gauss(0, 2))
                py2 = int(ey - ery * 0.3 + rng2.gauss(0, 2))
                cv2.circle(c, (px2, py2), max(1, erx // 5), (220, 220, 230), -1)
            result.append(draw_orbit)

        # ── Nariz (triângulo invertido) ──────────────────────────
        nx_c = int(cx + rng2.gauss(0, size * d * 0.05))
        ny_c = int(cy + size * 0.18 + rng2.gauss(0, size * d * 0.04))
        nw   = int(size * (0.1 + d * 0.04))
        nh   = int(size * (0.12 + d * 0.04))
        nose_pts = np.array([
            (nx_c, ny_c),
            (nx_c - nw, ny_c + nh),
            (nx_c + nw, ny_c + nh),
        ], np.int32)
        dark = pal.black()
        def draw_nose(c, pts=nose_pts, dark=dark):
            cv2.fillPoly(c, [pts], dark)
        result.append(draw_nose)

        # ── Dentes ───────────────────────────────────────────────
        n_teeth = rng2.randint(5, 9)
        teeth_y  = int(jaw_y + jaw_h * 0.1)
        teeth_w  = int(jaw_w * 1.6 / n_teeth)
        teeth_h  = int(size * (0.14 + d * 0.04))
        for ti in range(n_teeth):
            tx = int(cx - jaw_w * 0.8 + ti * jaw_w * 1.6 / n_teeth
                     + rng2.gauss(0, size * d * 0.03))
            ty = int(teeth_y + rng2.gauss(0, size * d * 0.025))
            tw = int(teeth_w * rng2.uniform(0.6, 1.1))
            th = int(teeth_h * rng2.uniform(0.7, 1.2))
            tooth_col = (235, 230, 215) if not pal.dark else (200, 195, 185)
            def draw_tooth(c, tx=tx, ty=ty, tw=tw, th=th, col=tooth_col, col2=col2):
                cv2.rectangle(c, (tx, ty), (tx + tw, ty + th), col, -1)
                cv2.rectangle(c, (tx, ty), (tx + tw, ty + th), col2, 1)
            result.append(draw_tooth)

        # ── Rachaduras / cracks ──────────────────────────────────
        if d > 0.4:
            n_cracks = int(d * rng2.randint(2, 6))
            for _ in range(n_cracks):
                crack_x = int(cx + rng2.uniform(-size * 0.6, size * 0.6))
                crack_y = int(cy + rng2.uniform(-size * 0.5, size * 0.3))
                crack_len = int(size * rng2.uniform(0.1, 0.4) * d)
                crack_ang = rng2.uniform(0, math.pi)
                pts_c = [(crack_x, crack_y)]
                for seg in range(rng2.randint(3, 7)):
                    crack_ang += rng2.gauss(0, 0.5)
                    pts_c.append((
                        int(pts_c[-1][0] + math.cos(crack_ang) * crack_len // 4),
                        int(pts_c[-1][1] + math.sin(crack_ang) * crack_len // 4),
                    ))
                crack_arr = np.array(pts_c, np.int32).reshape(-1, 1, 2)
                def draw_crack(c, arr=crack_arr, col2=col2):
                    cv2.polylines(c, [arr], False, col2,
                                  max(1, int(size * 0.02)), cv2.LINE_AA)
                result.append(draw_crack)

        return result

    # Compõe crânios no canvas
    if n_skulls == 1:
        # Um crânio dominante, centralizado
        cx2 = int(w * rng.uniform(0.35, 0.65))
        cy2 = int(h * rng.uniform(0.35, 0.60))
        size2 = int(min(w, h) * rng.uniform(0.28, 0.42))
        col2  = pal.rand(rng); col3 = pal.c(rng=rng, dh=90)
        strokes += make_skull(cx2, cy2, size2, col2, col3, 0.92, rng)
    else:
        for _ in range(n_skulls):
            cx2   = rng.randint(int(w * 0.1), int(w * 0.9))
            cy2   = rng.randint(int(h * 0.15), int(h * 0.85))
            size2 = int(min(w, h) * rng.uniform(0.10, 0.30))
            col2  = pal.rand(rng); col3 = pal.c(rng=rng, dh=rng.uniform(60, 150))
            alpha = rng.uniform(0.55, 0.90)
            strokes += make_skull(cx2, cy2, size2, col2, col3, alpha, rng)

    # Post: splatter de tinta sobre os crânios
    n_splat = int(10 + intensity * 40)
    for _ in range(n_splat):
        sx = rng.randint(0, w); sy = rng.randint(0, h)
        sr = max(1, int(abs(rng.gauss(0, 8 * intensity))))
        sc = pal.rand(rng)
        alpha_s = rng.uniform(0.4, 0.9)
        def mk_s(sx=sx, sy=sy, sr=sr, sc=sc, a=alpha_s):
            def draw(c):
                if a >= 0.95: cv2.circle(c, (sx, sy), sr, sc, -1)
                else:
                    ov = c.copy(); cv2.circle(ov, (sx, sy), sr, sc, -1)
                    cv2.addWeighted(ov, a, c, 1-a, 0, dst=c)
            return draw
        strokes.append(mk_s())

    return strokes, [
        lambda c: fx_glow(c, intensity * 0.8, 21),
        lambda c: fx_chromatic(c, rng.randint(3, 8)),
        fx_grain,
        fx_vignette,
    ]


def render_dissolving_figure(pal, rng, intensity):
    """
    Figura humana se dissolvendo em abstrato.
    A silhueta começa reconhecível e fragmenta progressivamente
    conforme a intensidade aumenta — corpo como campo de batalha.
    """
    h, w = CANVAS_H, WIDTH
    strokes = []

    bg = pal.bg_col()
    strokes.append(lambda c, bg=bg: c.__setitem__(slice(None), bg))

    # Orientação e posição da figura
    facing = rng.choice(['front', 'side', 'back'])
    fx_base = int(w * rng.uniform(0.3, 0.7))
    fy_base = int(h * rng.uniform(0.12, 0.28))
    fig_h   = int(h * rng.uniform(0.55, 0.80))
    fig_w   = int(fig_h * (0.28 if facing == 'side' else 0.40))
    col_body  = pal.rand(rng)
    col_dark  = pal.c(rng=rng, idx=1, dh=180)
    col_light = pal.c(rng=rng, idx=2, dh=60)

    # Grau de dissolução — controlado por intensity e traits
    dissolve = intensity * rng.uniform(0.5, 1.0)
    # dissolve=0: figura limpa; dissolve=1: quase irreconhecível

    def body_part(cx2, cy2, rw, rh, ang=0, alpha=0.9, filled=True):
        """Retorna stroke de uma parte do corpo como elipse distorcida."""
        pts = []
        n2  = 24
        for i in range(n2):
            a2 = 2*math.pi*i/n2
            # Distorção
            rx2 = rw * (1 + dissolve * 0.4 * math.sin(a2*3 + rng.uniform(0,6)))
            ry2 = rh * (1 + dissolve * 0.3 * math.sin(a2*2 + rng.uniform(0,6)))
            nx2 = rng.gauss(0, rw * dissolve * 0.12)
            ny2 = rng.gauss(0, rh * dissolve * 0.12)
            pts.append((
                int(cx2 + rx2*math.cos(a2+ang) + nx2),
                int(cy2 + ry2*math.sin(a2+ang) + ny2)
            ))
        arr = np.array(pts, np.int32)
        def draw(c, arr=arr, col=col_body, alpha=alpha, filled=filled):
            if filled:
                ov = c.copy(); cv2.fillPoly(ov, [arr], col)
                cv2.addWeighted(ov, alpha, c, 1-alpha, 0, dst=c)
            cv2.polylines(c, [arr], True, col_dark,
                          max(1, int(rw * 0.06 * (1 + dissolve))), cv2.LINE_AA)
        return draw

    # Proporções da figura
    head_r  = fig_h * 0.11
    torso_h = fig_h * 0.30
    torso_w = fig_w * 0.50
    hip_h   = fig_h * 0.14
    hip_w   = fig_w * 0.44

    # Cabeça
    hx = fx_base + int(rng.gauss(0, fig_w * dissolve * 0.15))
    hy = fy_base + int(head_r * 1.1)
    strokes.append(body_part(hx, hy, int(head_r), int(head_r * 1.15)))

    # Pescoço
    neck_pts = np.array([
        (hx - int(head_r*0.22), hy + int(head_r*0.85)),
        (hx + int(head_r*0.22), hy + int(head_r*0.85)),
        (fx_base + int(torso_w*0.18 + rng.gauss(0, fig_w*dissolve*0.1)),
         fy_base + int(head_r*2.2 + fig_h*0.04)),
        (fx_base - int(torso_w*0.18 + rng.gauss(0, fig_w*dissolve*0.1)),
         fy_base + int(head_r*2.2 + fig_h*0.04)),
    ], np.int32)
    def draw_neck(c, pts=neck_pts):
        ov = c.copy(); cv2.fillPoly(ov, [pts], col_body)
        cv2.addWeighted(ov, 0.85, c, 0.15, 0, dst=c)
    strokes.append(draw_neck)

    # Tronco
    ty = fy_base + int(head_r*2.2 + torso_h*0.5)
    strokes.append(body_part(fx_base, ty, int(torso_w), int(torso_h*0.6), alpha=0.88))

    # Quadris
    hy2 = fy_base + int(head_r*2.2 + torso_h*1.1 + hip_h*0.5)
    strokes.append(body_part(fx_base, hy2, int(hip_w), int(hip_h*0.55), alpha=0.85))

    # Pernas
    leg_top = fy_base + int(head_r*2.2 + torso_h*1.1 + hip_h)
    leg_h   = int(fig_h * 0.42)
    leg_w   = int(fig_w * 0.18)
    for side in [-1, 1]:
        lx = fx_base + side * int(hip_w * 0.45 + rng.gauss(0, fig_w*dissolve*0.08))
        # Coxa
        strokes.append(body_part(lx, leg_top + leg_h//4, leg_w, int(leg_h*0.28)))
        # Canela
        strokes.append(body_part(
            lx + int(rng.gauss(0, fig_w*dissolve*0.08)),
            leg_top + int(leg_h*0.68),
            int(leg_w*0.8), int(leg_h*0.24)
        ))

    # Braços
    arm_top = fy_base + int(head_r*2.2 + torso_h*0.15)
    arm_h   = int(fig_h * 0.38)
    arm_w   = int(fig_w * 0.14)
    for side in [-1, 1]:
        ax = fx_base + side * int(torso_w * 0.72 + rng.gauss(0, fig_w*dissolve*0.15))
        # Braço superior
        strokes.append(body_part(
            ax, arm_top + arm_h//4,
            arm_w, int(arm_h*0.26),
            ang=side*rng.uniform(0.1, 0.4)
        ))
        # Antebraço
        strokes.append(body_part(
            ax + side*int(rng.gauss(0, fig_w*dissolve*0.1)),
            arm_top + int(arm_h*0.58),
            int(arm_w*0.85), int(arm_h*0.24),
            ang=side*rng.uniform(0.2, 0.6)
        ))

    # Dissolução: fragmentos abstratos que "saem" da figura
    n_fragments = int(dissolve * intensity * rng.randint(15, 40))
    for _ in range(n_fragments):
        # Fragmento nasce perto da figura e deriva
        origin_x = fx_base + int(rng.gauss(0, fig_w * 0.6))
        origin_y = fy_base + int(rng.uniform(0, fig_h))
        drift_x  = origin_x + int(rng.gauss(0, fig_w * dissolve * 1.5))
        drift_y  = origin_y + int(rng.gauss(0, fig_h * dissolve * 0.4))
        frag_size = int(rng.uniform(4, fig_w * 0.25) * dissolve)
        frag_col  = pal.rand(rng)
        frag_alpha = rng.uniform(0.2, 0.7)
        frag_type  = rng.choice(['blob', 'line', 'splat'])
        def mk_frag(dx=drift_x, dy=drift_y, fs=frag_size, fc=frag_col,
                    fa=frag_alpha, ft=frag_type, ox=origin_x, oy=origin_y):
            def draw(c):
                ov = c.copy()
                if ft == 'blob':
                    cv2.circle(ov, (dx, dy), max(2, fs), fc, -1)
                elif ft == 'line':
                    cv2.line(ov, (ox, oy), (dx, dy), fc,
                             max(1, fs // 4), cv2.LINE_AA)
                else:
                    for _ in range(rng.randint(3, 8)):
                        sx2 = dx + rng.randint(-fs, fs)
                        sy2 = dy + rng.randint(-fs, fs)
                        cv2.circle(ov, (sx2, sy2), max(1, fs // 3), fc, -1)
                cv2.addWeighted(ov, fa, c, 1-fa, 0, dst=c)
            return draw
        strokes.append(mk_frag())

    return strokes, [
        fx_grain,
        lambda c: fx_chromatic(c, rng.randint(2, 6)),
        lambda c: fx_glow(c, intensity * 0.5, 17),
        fx_vignette,
    ]


def render_eye_field(pal, rng, intensity):
    """
    Campo de olhos em diferentes escalas e estados.
    Alguns abertos, outros fechados, outros apenas íris e pupila,
    outros completamente distorcidos. O observador sendo observado.
    """
    h, w = CANVAS_H, WIDTH
    strokes = []

    bg = pal.bg_col()
    strokes.append(lambda c, bg=bg: c.__setitem__(slice(None), bg))

    # Wash sutil de fundo
    wash = pal.c(rng=rng, idx=0, dh=180)
    def do_wash(c, col=wash):
        ov = c.copy()
        cv2.rectangle(ov, (0, 0), (w, h), col, -1)
        cv2.addWeighted(ov, 0.08, c, 0.92, 0, dst=c)
    strokes.append(do_wash)

    n_eyes = rng.randint(6, int(12 + intensity * 20))
    distort = intensity * rng.uniform(0.3, 1.0)

    for _ in range(n_eyes):
        ex    = rng.randint(int(w*0.05), int(w*0.95))
        ey    = rng.randint(int(h*0.05), int(h*0.95))
        e_rx  = int(rng.uniform(20, 130) * intensity)
        e_ry  = int(e_rx * rng.uniform(0.25, 0.55))
        e_ang = rng.uniform(-35, 35)
        state = rng.choice(['open', 'open', 'squint', 'closed', 'distorted'])

        sclera_col = (240, 238, 232) if not pal.dark else (30, 28, 35)
        iris_col   = pal.rand(rng)
        pupil_col  = pal.black()
        lid_col    = pal.c(rng=rng, idx=2, dh=30)
        outline    = pal.c(rng=rng, idx=3, dh=90)

        def mk_eye(ex=ex, ey=ey, erx=e_rx, ery=e_ry, ang=e_ang,
                   state=state, sclera=sclera_col, iris=iris_col,
                   pupil=pupil_col, lid=lid_col, outline=outline, d=distort):
            def draw(c):
                # ── Branco do olho ───────────────────────────────
                pts_eye = []
                for i in range(32):
                    a2 = 2*math.pi*i/32
                    rx2 = erx*(1 + d*0.25*math.sin(a2*3+rng.uniform(0,6)))
                    ry2 = ery*(1 + d*0.2*math.sin(a2*2+rng.uniform(0,6)))
                    pts_eye.append((
                        int(ex + rx2*math.cos(math.radians(ang)+a2)),
                        int(ey + ry2*math.sin(math.radians(ang)+a2)),
                    ))
                eye_arr = np.array(pts_eye, np.int32)
                cv2.fillPoly(c, [eye_arr], sclera)

                if state in ['open', 'distorted']:
                    # Íris
                    irx = int(ery * (0.78 + d*0.15))
                    iry = int(ery * (0.78 + d*0.15))
                    # Deslocamento da íris (olho desviando)
                    ioff_x = int(erx * 0.18 * d * rng.choice([-1, 0, 1]))
                    ioff_y = int(ery * 0.1  * d * rng.choice([-1, 0, 0, 1]))
                    cv2.ellipse(c, (ex+ioff_x, ey+ioff_y),
                                (max(2, irx), max(2, iry)),
                                ang, 0, 360, iris, -1)
                    # Detalhes da íris (raios)
                    n_rays = rng.randint(8, 16)
                    for r_i in range(n_rays):
                        r_ang = 2*math.pi*r_i/n_rays + d*rng.uniform(-0.3, 0.3)
                        ray_col = tuple(max(0, min(255, x+rng.randint(-40,40))) for x in iris)
                        cv2.line(c,
                                 (ex+ioff_x, ey+ioff_y),
                                 (int(ex+ioff_x + irx*0.9*math.cos(r_ang)),
                                  int(ey+ioff_y + iry*0.9*math.sin(r_ang))),
                                 ray_col, 1, cv2.LINE_AA)
                    # Pupila
                    prx = int(irx * (0.38 + d*0.12))
                    pry = int(iry * (0.38 + d*0.12))
                    if state == 'distorted':
                        # Pupila deformada
                        n_pp = 8
                        pp_pts = []
                        for p_i in range(n_pp):
                            p_a = 2*math.pi*p_i/n_pp
                            pr2 = prx*(1 + d*0.5*rng.uniform(-1,1))
                            pp_pts.append((int(ex+ioff_x+pr2*math.cos(p_a)),
                                           int(ey+ioff_y+pr2*math.sin(p_a))))
                        cv2.fillPoly(c, [np.array(pp_pts, np.int32)], pupil)
                    else:
                        cv2.ellipse(c, (ex+ioff_x, ey+ioff_y),
                                    (max(1, prx), max(1, pry)),
                                    ang, 0, 360, pupil, -1)
                    # Reflexo de luz
                    rx2 = int(ex + ioff_x - prx*0.4 + rng.gauss(0,2*d))
                    ry2 = int(ey + ioff_y - pry*0.4 + rng.gauss(0,2*d))
                    cv2.circle(c, (rx2, ry2), max(1, prx//4), (250,250,255), -1)

                elif state == 'squint':
                    # Pálpebra meio fechada
                    mid_y = ey + int(ery * 0.1 * (1 + d))
                    cv2.ellipse(c, (ex, mid_y), (erx, ery//2),
                                ang, 0, 360, lid, -1)
                    # Pequeníssima íris visível
                    cv2.ellipse(c, (ex, ey + int(ery*0.2)),
                                (max(2, int(ery*0.5)), max(1, int(ery*0.2))),
                                ang, 0, 360, iris, -1)

                elif state == 'closed':
                    # Linha da pálpebra fechada
                    close_y = ey + int(rng.gauss(0, ery*d*0.15))
                    cv2.ellipse(c, (ex, close_y), (erx, max(2, ery//5)),
                                ang, 180, 360, lid, -1)
                    cv2.ellipse(c, (ex, close_y-1), (erx, max(2, ery//6)),
                                ang, 0, 180, lid, -1)

                # Contorno do olho
                lw2 = max(1, int(e_rx * 0.05 * (1+d)))
                cv2.polylines(c, [eye_arr], True, outline, lw2, cv2.LINE_AA)

                # Cílios (se estado aberto e tamanho suficiente)
                if state in ['open', 'distorted'] and erx > 35:
                    n_lash = rng.randint(8, 14)
                    for l_i in range(n_lash):
                        # Cílios na pálpebra superior
                        l_t = l_i / n_lash
                        l_x = int(ex + erx*(l_t-0.5)*2*math.cos(math.radians(ang)))
                        l_y = int(ey - ery*(1-abs(l_t-0.5)*2)*math.sin(math.radians(ang))
                                  - ery*0.9 + rng.gauss(0, ery*d*0.08))
                        l_len = int(ery*(0.3+d*0.2)*rng.uniform(0.8,1.2))
                        l_ang = math.radians(-70 + (l_t-0.5)*60 + rng.gauss(0,10*d))
                        cv2.line(c, (l_x, l_y),
                                 (l_x + int(l_len*math.cos(l_ang)),
                                  l_y + int(l_len*math.sin(l_ang))),
                                 outline, max(1, lw2//2), cv2.LINE_AA)
            return draw
        strokes.append(mk_eye())

    # Veias/nervos conectando os olhos
    if rng.random() < 0.6:
        n_veins = rng.randint(3, 8)
        for _ in range(n_veins):
            vx1 = rng.randint(0, w); vy1 = rng.randint(0, h)
            vx2 = rng.randint(0, w); vy2 = rng.randint(0, h)
            v_col = pal.c(rng=rng, dh=rng.uniform(30, 120))
            v_lw  = max(1, rng.randint(1, 3))
            v_alpha = rng.uniform(0.15, 0.45)
            n_segs = rng.randint(4, 9)
            def mk_vein(x1=vx1, y1=vy1, x2=vx2, y2=vy2,
                        col=v_col, lw=v_lw, alpha=v_alpha, ns=n_segs):
                def draw(c):
                    pts = [(x1, y1)]
                    for s in range(1, ns):
                        t2 = s/ns
                        px2 = int(x1*(1-t2) + x2*t2 + rng.gauss(0, w*0.06))
                        py2 = int(y1*(1-t2) + y2*t2 + rng.gauss(0, h*0.06))
                        pts.append((px2, py2))
                    pts.append((x2, y2))
                    ov = c.copy()
                    cv2.polylines(ov, [np.array(pts, np.int32).reshape(-1,1,2)],
                                  False, col, lw, cv2.LINE_AA)
                    cv2.addWeighted(ov, alpha, c, 1-alpha, 0, dst=c)
                return draw
            strokes.append(mk_vein())

    return strokes, [
        fx_grain,
        lambda c: fx_chromatic(c, rng.randint(2, 5)),
        lambda c: fx_glow(c, intensity * 0.6, 19),
        fx_vignette,
    ]


def render_cityscape_collapse(pal, rng, intensity):
    """
    Arquitetura procedural em colapso — prédios em perspectiva forçada
    desmoronando em geometria abstrata. Edifícios que sangram cor.
    """
    h, w = CANVAS_H, WIDTH
    strokes = []

    # Céu/fundo: gradiente atmosférico
    sky_col  = pal.bg_col()
    sky_col2 = pal.c(rng=rng, idx=1, dh=rng.uniform(30, 90))
    def draw_sky(c, c1=sky_col, c2=sky_col2):
        t = np.linspace(0, 1, h, dtype=np.float32)
        for ch in range(3):
            c[:, :, ch] = (c1[ch] * (1-t) + c2[ch] * t)[:, np.newaxis].astype(np.uint8)
    strokes.append(draw_sky)

    # Linha do horizonte e ponto de fuga
    horizon_y = int(h * rng.uniform(0.30, 0.55))
    vp_x      = int(w * rng.uniform(0.25, 0.75))   # ponto de fuga

    # Chão
    ground_col = pal.c(rng=rng, idx=3, dh=200)
    def draw_ground(c, col=ground_col, hy=horizon_y):
        cv2.rectangle(c, (0, hy), (w, h), col, -1)
    strokes.append(draw_ground)

    # Prédios
    n_buildings = rng.randint(6, 14)
    # Distribui em primeiro e segundo plano
    for layer in ['bg', 'mg', 'fg']:
        layer_scale = {'bg': 0.6, 'mg': 0.8, 'fg': 1.0}[layer]
        n_layer = n_buildings // 3 + rng.randint(0, 2)

        for _ in range(n_layer):
            bx    = rng.randint(-int(w*0.05), int(w*1.05))
            bw    = int(rng.uniform(30, 120) * layer_scale * intensity)
            bh    = int(rng.uniform(80, 350) * layer_scale)
            by    = horizon_y - bh
            # Perspectiva: o lado do prédio converge para o VP
            lean  = (bx + bw/2 - vp_x) / (w * 1.2) * bh * rng.uniform(0.1, 0.4)
            b_col = pal.rand(rng)
            b_dark = tuple(max(0, int(x * 0.55)) for x in b_col)
            # Nível de colapso
            collapse = intensity * rng.uniform(0.0, 1.0)

            # Pontos do prédio (trapezóide com perspectiva)
            base_pts = np.array([
                (bx,       horizon_y),
                (bx + bw,  horizon_y),
                (int(bx + bw + lean), by),
                (int(bx      + lean * 0.2), by),
            ], np.int32)

            # Colapso: distorce os pontos do topo
            if collapse > 0.3:
                base_pts[2] = (
                    int(base_pts[2][0] + rng.gauss(0, bw * collapse * 0.5)),
                    int(base_pts[2][1] - rng.uniform(0, bh * collapse * 0.4)),
                )
                base_pts[3] = (
                    int(base_pts[3][0] + rng.gauss(0, bw * collapse * 0.3)),
                    int(base_pts[3][1] - rng.uniform(0, bh * collapse * 0.3)),
                )

            alpha_b = rng.uniform(0.75, 0.95)

            def mk_bld(pts=base_pts.copy(), col=b_col, dark=b_dark,
                       alpha=alpha_b, bh=bh, bw=bw, by=by, bx=bx,
                       collapse=collapse, lean=lean):
                def draw(c):
                    ov = c.copy()
                    cv2.fillPoly(ov, [pts], col)
                    cv2.addWeighted(ov, alpha, c, 1-alpha, 0, dst=c)
                    # Lado em sombra
                    side_pts = np.array([
                        pts[1], pts[2],
                        (pts[2][0] + bw//5, pts[2][1]),
                        (pts[1][0] + bw//5, pts[1][1]),
                    ], np.int32)
                    ov2 = c.copy()
                    cv2.fillPoly(ov2, [side_pts], dark)
                    cv2.addWeighted(ov2, alpha*0.7, c, 1-alpha*0.7, 0, dst=c)
                    # Janelas (grid)
                    if bh > 60 and bw > 25:
                        rows = max(2, bh // 28); cols2 = max(1, bw // 20)
                        win_h = int(bh * 0.08); win_w = int(bw * 0.14)
                        win_lit = pal.c(rng=None, idx=0, dh=30) if rng.random()<0.5 else (240,230,160)
                        for wr in range(rows):
                            for wc in range(cols2):
                                wx2 = bx + int(bw*(wc+0.5)/(cols2+1)
                                               + lean*(1-wr/rows)*0.5
                                               + rng.gauss(0, bw*collapse*0.1))
                                wy2 = by + int(bh*(wr+0.5)/(rows+1)
                                               + rng.gauss(0, bh*collapse*0.08))
                                if rng.random() < 0.55 + collapse*0.2:
                                    cv2.rectangle(c,
                                                  (wx2 - win_w//2, wy2 - win_h//2),
                                                  (wx2 + win_w//2, wy2 + win_h//2),
                                                  win_lit if rng.random()<0.6 else dark, -1)
                    # Contorno
                    cv2.polylines(c, [pts], True, dark,
                                  max(1, int(bw*0.03)), cv2.LINE_AA)
                    # Fissuras no colapso
                    if collapse > 0.5:
                        n_c = int(collapse * 5)
                        for _ in range(n_c):
                            cx2 = bx + rng.randint(0, bw)
                            cy2 = by + rng.randint(0, int(bh*0.8))
                            cl  = int(bh * rng.uniform(0.05, 0.2) * collapse)
                            ca  = rng.uniform(0, math.pi)
                            cv2.line(c, (cx2, cy2),
                                     (int(cx2+cl*math.cos(ca)),
                                      int(cy2+cl*math.sin(ca))),
                                     dark, max(1, int(bw*0.015)), cv2.LINE_AA)
                return draw
            strokes.append(mk_bld())

    # Detritos caindo — fragmentos de prédio
    n_debris = int(intensity * rng.randint(10, 35))
    for _ in range(n_debris):
        dx  = rng.randint(0, w); dy = rng.randint(horizon_y//2, h)
        dsz = rng.randint(4, int(30 * intensity))
        dc  = pal.rand(rng); da = rng.uniform(0.4, 0.9)
        dang = rng.uniform(0, 180)
        def mk_debris(dx=dx, dy=dy, dsz=dsz, dc=dc, da=da, dang=dang):
            def draw(c):
                box = cv2.boxPoints(((dx, dy), (dsz, dsz//2), dang))
                ov = c.copy(); cv2.fillPoly(ov, [np.int32(box)], dc)
                cv2.addWeighted(ov, da, c, 1-da, 0, dst=c)
            return draw
        strokes.append(mk_debris())

    # Fumaça / poeira (círculos grandes semi-transparentes)
    n_smoke = rng.randint(3, 8)
    for _ in range(n_smoke):
        sx  = rng.randint(int(w*0.1), int(w*0.9))
        sy  = rng.randint(horizon_y - int(h*0.2), horizon_y + int(h*0.15))
        sr  = rng.randint(int(w*0.06), int(w*0.18))
        sc  = pal.c(rng=rng, dh=rng.uniform(0, 60))
        sa  = rng.uniform(0.06, 0.22)
        def mk_smoke(sx=sx, sy=sy, sr=sr, sc=sc, sa=sa):
            def draw(c):
                ov = c.copy(); cv2.circle(ov, (sx, sy), sr, sc, -1)
                cv2.addWeighted(ov, sa, c, 1-sa, 0, dst=c)
            return draw
        strokes.append(mk_smoke())

    return strokes, [
        fx_grain,
        lambda c: fx_chromatic(c, rng.randint(2, 5)),
        lambda c: fx_vignette(c, 0.7),
    ]


def render_hybrid_figabstract(pal, rng, intensity):
    """
    Modo híbrido — começa com forma figurativa e dissolve em abstrato.
    O quanto é reconhecível depende dos traits do Salvador:
    lyricism alto = mais figura; darkness+fragmentation altos = mais caos.
    O engine mais inteligente: adapta-se à identidade.
    """
    h, w = CANVAS_H, WIDTH
    strokes = []

    # Lê traits para decidir o espectro figura↔abstrato
    lyricism = IDOL.trait("lyricism")
    darkness  = IDOL.trait("darkness")
    fragment  = IDOL.trait("fragmentation")

    # figura_weight: 1.0 = totalmente figurativo, 0.0 = totalmente abstrato
    figura_w = max(0.05, min(0.95,
        lyricism * 0.5 + (1 - darkness) * 0.3 + (1 - fragment) * 0.2
    ))
    abstrato_w = 1.0 - figura_w

    # ── CAMADA FIGURATIVA ────────────────────────────────────────
    # Escolhe um elemento figurativo base
    fig_type = rng.choice(['skull', 'eye', 'hand', 'spine'])

    fig_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    fig_canvas[:] = pal.bg_col()

    col_fig   = pal.rand(rng)
    col_fig2  = pal.c(rng=rng, idx=1, dh=90)

    if fig_type == 'skull':
        # Crânio central simplificado
        cx2 = w // 2; cy2 = int(h * 0.45)
        skull_r = int(min(w, h) * rng.uniform(0.18, 0.30))
        # Caixa craniana
        n2 = 32; spts = []
        for i in range(n2):
            a2 = 2*math.pi*i/n2
            rx2 = skull_r*(1 + abstrato_w*0.5*math.sin(a2*3+rng.uniform(0,6)))
            ry2 = skull_r*0.88*(1 + abstrato_w*0.4*math.sin(a2*2+rng.uniform(0,6)))
            spts.append((int(cx2+rx2*math.cos(a2)), int(cy2+ry2*math.sin(a2))))
        cv2.fillPoly(fig_canvas, [np.array(spts,np.int32)], col_fig)
        # Órbitas
        for eox in [-0.28, 0.28]:
            eex = int(cx2 + skull_r*eox)
            eey = int(cy2 - skull_r*0.05)
            erx2 = int(skull_r*0.17); ery2 = int(skull_r*0.14)
            cv2.ellipse(fig_canvas,(eex,eey),(erx2,ery2),0,0,360,pal.black(),-1)
        # Mandíbula
        jaw_pts = np.array([
            (int(cx2-skull_r*0.5), int(cy2+skull_r*0.4)),
            (cx2, int(cy2+skull_r*0.85)),
            (int(cx2+skull_r*0.5), int(cy2+skull_r*0.4)),
        ], np.int32)
        cv2.fillPoly(fig_canvas, [jaw_pts], col_fig)
        cv2.polylines(fig_canvas, [jaw_pts], False, col_fig2,
                      max(2, skull_r//12), cv2.LINE_AA)

    elif fig_type == 'eye':
        # Olho gigante ocupando o canvas
        cx2 = w//2; cy2 = h//2
        erx2 = int(w * 0.38); ery2 = int(h * 0.22)
        eye_pts = []
        for i in range(36):
            a2 = 2*math.pi*i/36
            rx2 = erx2*(1+abstrato_w*0.3*math.sin(a2*4+rng.uniform(0,6)))
            ry2 = ery2*(1+abstrato_w*0.25*math.sin(a2*3+rng.uniform(0,6)))
            eye_pts.append((int(cx2+rx2*math.cos(a2)), int(cy2+ry2*math.sin(a2))))
        cv2.fillPoly(fig_canvas, [np.array(eye_pts,np.int32)], (230,225,215))
        cv2.ellipse(fig_canvas,(cx2,cy2),(int(ery2*0.82),int(ery2*0.82)),0,0,360,col_fig,-1)
        cv2.ellipse(fig_canvas,(cx2,cy2),(int(ery2*0.38),int(ery2*0.38)),0,0,360,pal.black(),-1)
        cv2.circle(fig_canvas,(int(cx2-ery2*0.2),int(cy2-ery2*0.2)),max(2,ery2//10),(255,255,255),-1)
        cv2.polylines(fig_canvas,[np.array(eye_pts,np.int32)],True,col_fig2,
                      max(2,erx2//20),cv2.LINE_AA)

    elif fig_type == 'hand':
        # Mão esquemática
        hcx = w//2; hcy = int(h*0.55)
        palm_r = int(min(w,h)*0.15)
        cv2.ellipse(fig_canvas,(hcx,hcy),(palm_r,int(palm_r*1.1)),0,0,360,col_fig,-1)
        # Cinco dedos
        finger_angles = [-50, -20, 10, 35, 55]
        for fa in finger_angles:
            fa_rad = math.radians(fa - 90)
            f_len  = int(palm_r * rng.uniform(1.4, 1.9))
            f_w    = int(palm_r * 0.22)
            fbx    = hcx + int(palm_r*0.7*math.cos(fa_rad))
            fby    = hcy + int(palm_r*0.7*math.sin(fa_rad))
            fex    = fbx + int(f_len*math.cos(fa_rad))
            fey    = fby + int(f_len*math.sin(fa_rad))
            perp   = fa_rad + math.pi/2
            fpts   = np.array([
                (int(fbx+f_w*math.cos(perp)), int(fby+f_w*math.sin(perp))),
                (int(fex+f_w*0.7*math.cos(perp)), int(fey+f_w*0.7*math.sin(perp))),
                (int(fex-f_w*0.7*math.cos(perp)), int(fey-f_w*0.7*math.sin(perp))),
                (int(fbx-f_w*math.cos(perp)), int(fby-f_w*math.sin(perp))),
            ], np.int32)
            cv2.fillPoly(fig_canvas,[fpts],col_fig)
            cv2.polylines(fig_canvas,[fpts],True,col_fig2,max(1,f_w//6),cv2.LINE_AA)

    else:  # spine
        # Coluna vertebral
        spine_x = w//2; spine_top = int(h*0.1); spine_bot = int(h*0.9)
        n_vert = rng.randint(12, 20)
        for vi in range(n_vert):
            t2  = vi/n_vert
            vx2 = spine_x + int(rng.gauss(0, w*abstrato_w*0.06))
            vy2 = int(spine_top + (spine_bot-spine_top)*t2)
            vw2 = int((w*0.08 + w*0.04*math.sin(t2*math.pi))*(1+abstrato_w*0.3))
            vh2 = int((spine_bot-spine_top)/n_vert*0.6)
            box = cv2.boxPoints(((vx2,vy2),(vw2,vh2),rng.uniform(-8,8)*abstrato_w))
            cv2.fillPoly(fig_canvas,[np.int32(box)],col_fig)
            cv2.polylines(fig_canvas,[np.int32(box)],True,col_fig2,
                          max(1,vw2//12),cv2.LINE_AA)
            # Processos transversais (espinhas)
            for side in [-1,1]:
                px2 = vx2 + side*int(vw2*(0.6+abstrato_w*0.2))
                py2 = vy2 + int(rng.gauss(0,vh2*0.3))
                cv2.line(fig_canvas,(vx2,vy2),(px2,py2),col_fig2,
                         max(1,vw2//10),cv2.LINE_AA)

    # ── CAMADA ABSTRATA — pré-computada na inicialização, não no stroke ─
    abs_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    abs_engines = [
        render_fractal_chaos, render_plasma_organic,
        render_wave_interference, render_drip_field,
        render_geometric_storm, render_noise_landscape,
    ]
    abs_engine = rng.choice(abs_engines)
    abs_strokes, abs_fx = abs_engine(pal, rng, intensity)
    for s in abs_strokes:
        try: s(abs_canvas)
        except: pass
    for fx2 in abs_fx:
        try: fx2(abs_canvas)
        except: pass

    # ── COMPOSIÇÃO FINAL ─────────────────────────────────────────
    # Pré-calcula máscara de dissolução
    mask_pre = np.random.uniform(0, 1, (h, w)).astype(np.float32)
    mask_pre = cv2.GaussianBlur(mask_pre, (61, 61), 0)
    mask_pre = (mask_pre - mask_pre.min()) / (mask_pre.max() - mask_pre.min() + 1e-5)
    alpha_map = np.clip(mask_pre * figura_w * 2.5, 0, 1)[:, :, np.newaxis]

    fig_float = fig_canvas.astype(np.float32)
    abs_float = abs_canvas.astype(np.float32)
    result_pre = np.clip(abs_float * (1 - alpha_map) + fig_float * alpha_map, 0, 255).astype(np.uint8)

    def draw_hybrid(c):
        c[:] = result_pre

    strokes.append(draw_hybrid)

    return strokes, [
        lambda c: fx_glow(c, intensity * 0.7, 23),
        lambda c: fx_chromatic(c, rng.randint(3, 7)),
        fx_grain,
        fx_vignette,
    ]




# ─────────────────────────────────────────────────────────────────
# SURREALIST SCENE — o engine mais próximo de Dalí
#
# Arquitetura completamente diferente dos outros engines:
# não distribui elementos aleatoriamente — COMPÕE deliberadamente.
#
# Estrutura:
#   1. Plano de fundo coerente (deserto, mar, câmara, vazio)
#   2. Solo/plano (superfície onde as coisas repousam)
#   3. Elemento focal dominante (grande, centrado ou em regra de terços)
#   4. Elementos secundários em RELAÇÃO com o focal (não aleatórios)
#   5. Elementos de estranheza (o que torna surreal)
#   6. Atmosfera: luz, sombra, distância
# ─────────────────────────────────────────────────────────────────

def _draw_gradient_rect(c, x1, y1, x2, y2, col_top, col_bot):
    """Gradiente vertical vetorizado — sem loop por linha."""
    if y2 <= y1 or x2 <= x1:
        return
    rows = y2 - y1
    t = np.linspace(0, 1, rows, dtype=np.float32)
    for ch in range(3):
        c[y1:y2, x1:x2, ch] = (col_top[ch] * (1 - t) + col_bot[ch] * t)[:, np.newaxis].astype(np.uint8)


def _draw_shadow(c, pts, offset_x=8, offset_y=12, alpha=0.35):
    """Sombra projetada de um polígono."""
    shadow = np.array(pts, np.int32) + np.array([offset_x, offset_y])
    ov = c.copy()
    cv2.fillPoly(ov, [shadow], (12, 10, 18))
    cv2.addWeighted(ov, alpha, c, 1 - alpha, 0, dst=c)


def _soft_ellipse(c, cx, cy, rx, ry, col, alpha=1.0, angle=0):
    """Elipse com alpha."""
    if alpha >= 0.99:
        cv2.ellipse(c, (cx, cy), (max(1,rx), max(1,ry)), angle, 0, 360, col, -1)
    else:
        ov = c.copy()
        cv2.ellipse(ov, (cx, cy), (max(1,rx), max(1,ry)), angle, 0, 360, col, -1)
        cv2.addWeighted(ov, alpha, c, 1 - alpha, 0, dst=c)


def render_surrealist_scene(pal, rng, intensity):
    """
    Cena surrealista composta deliberadamente.
    Ponto focal + elementos em relação + estranheza = Dalí territory.
    """
    h, w = CANVAS_H, WIDTH
    strokes = []

    # ── Decisões globais de cena ─────────────────────────────────
    # Linha do horizonte
    horizon_ratio = rng.uniform(0.38, 0.62)
    horizon_y     = int(h * horizon_ratio)

    # Ponto de luz (determina sombras e atmosfera)
    light_x = int(w * rng.uniform(0.1, 0.9))
    light_y = int(h * rng.uniform(-0.3, 0.3))   # acima do canvas = luz de cima

    # Paleta de cena — céu, solo, sombra
    dark = IDOL.trait("darkness")
    lyric = IDOL.trait("lyricism")

    sky_presets = [
        # (topo, horizonte)  — escolhido por traits
        ((8, 6, 22),    (55, 35, 80)),    # noite violeta
        ((4, 15, 45),   (180, 100, 60)),  # crepúsculo
        ((180, 140, 80),(220, 180, 120)), # deserto dourado
        ((12, 8, 30),   (80, 20, 40)),    # sangue/noite
        ((200, 215, 230),(240, 230, 200)),# dia estranho
    ]
    ground_presets = [
        ((55, 45, 35),  (30, 25, 20)),    # terra seca
        ((20, 40, 60),  (10, 20, 35)),    # chão pedra
        ((180, 160, 100),(140, 120, 70)), # areia
        ((15, 12, 25),  (8, 6, 15)),      # vazio escuro
        ((90, 80, 70),  (50, 45, 40)),    # concreto
    ]

    if dark > 0.75:
        sky_top, sky_hor = sky_presets[0]
        gnd_top, gnd_bot = ground_presets[3]
    elif lyric > 0.55:
        sky_top, sky_hor = sky_presets[2]
        gnd_top, gnd_bot = ground_presets[2]
    else:
        sky_top, sky_hor = rng.choice(sky_presets[1:])
        gnd_top, gnd_bot = rng.choice(ground_presets[:3])

    # ── 1. CÉU ──────────────────────────────────────────────────
    def draw_sky(c, ht=sky_top, hh=sky_hor, hy=horizon_y):
        _draw_gradient_rect(c, 0, 0, w, hy, ht, hh)
    strokes.append(draw_sky)

    # ── 2. SOLO ─────────────────────────────────────────────────
    def draw_ground(c, gt=gnd_top, gb=gnd_bot, hy=horizon_y):
        _draw_gradient_rect(c, 0, hy, w, h, gt, gb)
    strokes.append(draw_ground)

    # Linha do horizonte sutil
    def draw_horizon(c, hy=horizon_y):
        h_col = tuple(min(255, int(x * 1.3)) for x in sky_hor)
        cv2.line(c, (0, hy), (w, hy), h_col, 1, cv2.LINE_AA)
    strokes.append(draw_horizon)

    # ── 3. ATMOSFERA (névoa, nuvens, distância) ─────────────────
    # Nuvens/névoa no horizonte
    n_clouds = rng.randint(2, 6)
    for i in range(n_clouds):
        cx2 = rng.randint(-100, w+100)
        cy2 = int(horizon_y * rng.uniform(0.6, 1.1))
        crx = rng.randint(int(w*0.08), int(w*0.28))
        cry = rng.randint(int(h*0.04), int(h*0.12))
        c_col = tuple(min(255, int(x*1.15 + 15)) for x in sky_hor)
        alpha_c = rng.uniform(0.12, 0.35)
        def mk_cloud(cx2=cx2, cy2=cy2, crx=crx, cry=cry,
                     col=c_col, a=alpha_c):
            def draw(c):
                _soft_ellipse(c, cx2, cy2, crx, cry, col, a)
            return draw
        strokes.append(mk_cloud())

    # ── 4. ELEMENTO FOCAL (dominante) ───────────────────────────
    # Posição em regra de terços ou centro
    focal_presets = [
        (int(w*0.33), horizon_y),   # terço esquerdo, sobre horizonte
        (int(w*0.50), horizon_y),   # centro
        (int(w*0.67), horizon_y),   # terço direito
        (int(w*0.50), int(horizon_y*0.85)),  # centro alto
    ]
    focal_x, focal_base_y = rng.choice(focal_presets)

    focal_type = rng.choice([
        'melting_clock', 'giant_skull', 'floating_figure',
        'impossible_arch', 'monolith', 'melting_figure',
    ])
    focal_scale = rng.uniform(0.22, 0.40)   # fração da altura do canvas

    # Cor do elemento focal — contrasta com o fundo
    focal_col  = pal.rand(rng)
    focal_col2 = pal.c(rng=rng, idx=1, dh=60)
    focal_dark = tuple(max(0, int(x*0.45)) for x in focal_col)
    focal_lw   = max(2, int(h * focal_scale * 0.025))

    def draw_focal(c):
        fs = int(h * focal_scale)   # tamanho base

        if focal_type == 'melting_clock':
            # Relógio oval que derrete — a imagem mais Dalí possível
            # Face do relógio
            crx = int(fs * 0.55); cry = int(fs * 0.38)
            _draw_shadow(c, [
                (focal_x - crx, focal_base_y - cry),
                (focal_x + crx, focal_base_y - cry),
                (focal_x + crx + 15, focal_base_y + 20),
                (focal_x - crx - 15, focal_base_y + 20),
            ], 12, 18, 0.4)
            cv2.ellipse(c, (focal_x, focal_base_y), (crx, cry),
                        0, 0, 360, focal_col, -1)
            cv2.ellipse(c, (focal_x, focal_base_y), (crx, cry),
                        0, 0, 360, focal_dark, focal_lw)
            # Marcadores de hora
            for hi in range(12):
                a2 = math.radians(hi * 30 - 90)
                mx2 = int(focal_x + crx * 0.85 * math.cos(a2))
                my2 = int(focal_base_y + cry * 0.85 * math.sin(a2))
                cv2.circle(c, (mx2, my2), max(2, focal_lw//2), focal_dark, -1)
            # Ponteiros
            cv2.line(c, (focal_x, focal_base_y),
                     (int(focal_x + crx*0.55*math.cos(math.radians(-60))),
                      int(focal_base_y + cry*0.55*math.sin(math.radians(-60)))),
                     focal_dark, focal_lw, cv2.LINE_AA)
            cv2.line(c, (focal_x, focal_base_y),
                     (int(focal_x + crx*0.38*math.cos(math.radians(120))),
                      int(focal_base_y + cry*0.38*math.sin(math.radians(120)))),
                     focal_dark, max(1,focal_lw-1), cv2.LINE_AA)
            # DERRETIMENTO — o clock escorrega pela lateral
            melt_side = rng.choice([-1, 1])
            melt_x = focal_x + melt_side * int(crx * 0.8)
            melt_pts = []
            n_melt = 30
            for mi in range(n_melt + 1):
                t2 = mi / n_melt
                # Curva que cai e alarga
                mx2 = int(melt_x + melt_side * fs * 0.12 * math.sin(t2 * math.pi))
                my2 = int(focal_base_y - cry * 0.2 + t2 * fs * 0.55)
                melt_pts.append((mx2, my2))
            # Drip grosso
            melt_thick = int(crx * 0.22 * (1 - 0 * 0.5))
            for mi in range(len(melt_pts) - 1):
                thick = max(2, int(melt_thick * (1 - mi/n_melt * 0.6)))
                cv2.line(c, melt_pts[mi], melt_pts[mi+1],
                         focal_col, thick, cv2.LINE_AA)
            # Ponta do drip
            if melt_pts:
                ex, ey = melt_pts[-1]
                cv2.ellipse(c, (ex, ey + int(fs*0.04)),
                            (max(2, melt_thick//2), max(3, int(fs*0.06))),
                            0, 0, 360, focal_col, -1)
            # Reborda e sombra do drip
            cv2.polylines(c, [np.array(melt_pts, np.int32).reshape(-1,1,2)],
                          False, focal_dark, max(1, focal_lw-1), cv2.LINE_AA)

        elif focal_type == 'giant_skull':
            # Crânio enorme, estilo gravura — mais detalhado que skull_field
            skull_r = int(fs * 0.52)
            # Sombra projetada
            shadow_pts = [
                (focal_x - skull_r, focal_base_y + skull_r//3),
                (focal_x + skull_r, focal_base_y + skull_r//3),
                (focal_x + skull_r + skull_r//3, focal_base_y + skull_r//2),
                (focal_x - skull_r - skull_r//3, focal_base_y + skull_r//2),
            ]
            _draw_shadow(c, shadow_pts, 0, skull_r//4, 0.45)
            # Corpo craniano
            n2 = 36; spts = []
            for i in range(n2):
                a2 = 2*math.pi*i/n2
                rx2 = skull_r * (1 + 0.06*math.sin(a2*5))
                ry2 = skull_r * 0.9 * (1 + 0.04*math.sin(a2*3))
                spts.append((int(focal_x+rx2*math.cos(a2)),
                             int(focal_base_y - skull_r*0.1 + ry2*math.sin(a2))))
            sarr = np.array(spts, np.int32)
            cv2.fillPoly(c, [sarr], focal_col)
            # Textura: hachura sutil
            for hx in range(focal_x - skull_r, focal_x + skull_r, 8):
                cv2.line(c, (hx, focal_base_y - skull_r),
                         (hx, focal_base_y + skull_r//2),
                         focal_dark, 1, cv2.LINE_AA)
            # Redraws crisp border
            cv2.polylines(c, [sarr], True, focal_dark, focal_lw, cv2.LINE_AA)
            # Mandíbula
            jaw_pts = np.array([
                (focal_x - int(skull_r*0.52), focal_base_y + int(skull_r*0.35)),
                (focal_x, focal_base_y + int(skull_r*0.82)),
                (focal_x + int(skull_r*0.52), focal_base_y + int(skull_r*0.35)),
            ], np.int32)
            cv2.fillPoly(c, [jaw_pts], focal_col)
            cv2.polylines(c, [jaw_pts], False, focal_dark, focal_lw, cv2.LINE_AA)
            # Dentes
            for ti in range(7):
                tx2 = focal_x - int(skull_r*0.42) + ti*int(skull_r*0.14)
                ty2 = focal_base_y + int(skull_r*0.38)
                tw2 = int(skull_r*0.10); th2 = int(skull_r*0.16)
                tooth_c = (230, 225, 210) if not pal.dark else (190,185,170)
                cv2.rectangle(c,(tx2,ty2),(tx2+tw2,ty2+th2),tooth_c,-1)
                cv2.rectangle(c,(tx2,ty2),(tx2+tw2,ty2+th2),focal_dark,1)
            # Órbitas profundas
            for eox in [-0.28, 0.28]:
                eex = int(focal_x + skull_r*eox)
                eey = int(focal_base_y - skull_r*0.05)
                erx2 = int(skull_r*0.19); ery2 = int(skull_r*0.16)
                # Sombra interior
                cv2.ellipse(c,(eex,eey),(erx2+4,ery2+3),0,0,360,focal_dark,-1)
                cv2.ellipse(c,(eex,eey),(erx2,ery2),0,0,360,(8,6,10),-1)
                # Brilho residual
                cv2.circle(c,(eex-erx2//4, eey-ery2//4),
                           max(1,erx2//6),(80,70,90),-1)
            # Nariz
            nose_pts = np.array([
                (focal_x, focal_base_y + int(skull_r*0.15)),
                (focal_x - int(skull_r*0.10), focal_base_y + int(skull_r*0.30)),
                (focal_x + int(skull_r*0.10), focal_base_y + int(skull_r*0.30)),
            ], np.int32)
            cv2.fillPoly(c, [nose_pts], focal_dark)

        elif focal_type == 'floating_figure':
            # Figura humana levitando — Chagall/Dalí
            fig_h2 = int(fs * 0.85)
            fig_w2 = int(fig_h2 * 0.30)
            fig_by = focal_base_y - int(fs * 0.15)   # flutua acima do solo
            # Sombra no chão (esticada — luz de cima)
            shadow_w = int(fig_w2 * 1.8)
            shadow_h = int(fig_h2 * 0.08)
            _draw_shadow(c, [
                (focal_x - shadow_w//2, fig_by + int(fs*0.18)),
                (focal_x + shadow_w//2, fig_by + int(fs*0.18)),
                (focal_x + shadow_w//3, fig_by + int(fs*0.22)),
                (focal_x - shadow_w//3, fig_by + int(fs*0.22)),
            ], 0, 0, 0.5)
            # Corpo: série de elipses sobrepostas
            parts = [
                # (cy_offset, rx, ry, alpha)
                (0.0,  fig_w2*0.44, fig_h2*0.12, 0.92),   # cabeça
                (-0.14, fig_w2*0.32, fig_h2*0.06, 0.0),   # pescoço (skip)
                (-0.30, fig_w2*0.50, fig_h2*0.18, 0.90),  # tronco
                (-0.54, fig_w2*0.44, fig_h2*0.15, 0.88),  # quadril
            ]
            for cy_off, prx, pry, pa in parts:
                if pa == 0.0: continue
                cy2 = fig_by + int(fig_h2 * cy_off)
                _soft_ellipse(c, focal_x, cy2, int(prx), int(pry), focal_col, pa)
                cv2.ellipse(c,(focal_x,cy2),(int(prx),int(pry)),0,0,360,focal_dark,
                            max(1,focal_lw-1))
            # Pernas estendidas (como se voando)
            leg_y   = fig_by - int(fig_h2*0.68)
            leg_len = int(fig_h2*0.35)
            for side, ang in [(-1, -25), (1, 25)]:
                lx2 = focal_x + side*int(fig_w2*0.32)
                lbx = lx2 + int(leg_len*math.sin(math.radians(ang)))
                lby = leg_y + int(leg_len*math.cos(math.radians(abs(ang))))
                cv2.line(c,(lx2,leg_y),(lbx,lby),focal_col,
                         int(fig_w2*0.18),cv2.LINE_AA)
                cv2.line(c,(lx2,leg_y),(lbx,lby),focal_dark,
                         max(1,focal_lw-1),cv2.LINE_AA)
            # Braços estendidos para os lados
            arm_y = fig_by - int(fig_h2*0.32)
            for side in [-1, 1]:
                ax2 = focal_x + side*int(fig_w2*0.50)
                aex = focal_x + side*(int(fig_w2*0.50) + int(fig_h2*0.26))
                cv2.line(c,(ax2,arm_y),(aex,arm_y-int(fig_h2*0.08)),
                         focal_col,int(fig_w2*0.16),cv2.LINE_AA)
                cv2.line(c,(ax2,arm_y),(aex,arm_y-int(fig_h2*0.08)),
                         focal_dark,max(1,focal_lw-1),cv2.LINE_AA)
            # Cabeça
            head_r = int(fig_w2*0.44)
            head_y = fig_by + int(fig_h2*0.05)
            cv2.circle(c,(focal_x,head_y),head_r,focal_col,-1)
            cv2.circle(c,(focal_x,head_y),head_r,focal_dark,focal_lw)
            # Rosto minimal: olhos
            for ex_off in [-0.3, 0.3]:
                ex2 = int(focal_x + head_r*ex_off)
                cv2.circle(c,(ex2,head_y-head_r//5),
                           max(2,head_r//7),focal_dark,-1)

        elif focal_type == 'impossible_arch':
            # Arco/portal que contém outro espaço dentro
            arch_w = int(fs*0.70); arch_h = int(fs*0.90)
            arch_x = focal_x; arch_y = focal_base_y
            # Sombra
            _draw_shadow(c, [
                (arch_x - arch_w//2, arch_y),
                (arch_x + arch_w//2, arch_y),
                (arch_x + arch_w//2, arch_y - arch_h),
            ], 14, 20, 0.4)
            # Pilares laterais
            pillar_w = arch_w // 6
            for side in [-1, 1]:
                px2 = arch_x + side*(arch_w//2 - pillar_w//2)
                cv2.rectangle(c,
                              (px2 - pillar_w//2, arch_y - arch_h),
                              (px2 + pillar_w//2, arch_y),
                              focal_col, -1)
                cv2.rectangle(c,
                              (px2 - pillar_w//2, arch_y - arch_h),
                              (px2 + pillar_w//2, arch_y),
                              focal_dark, focal_lw)
            # Arco semicircular
            cv2.ellipse(c, (arch_x, arch_y - arch_h + arch_w//2),
                        (arch_w//2, arch_w//2), 0, 180, 360, focal_col, -1)
            cv2.ellipse(c, (arch_x, arch_y - arch_h + arch_w//2),
                        (arch_w//2, arch_w//2), 0, 180, 360, focal_dark, focal_lw)
            # Interior: outro céu/espaço impossível
            inner_col = pal.c(rng=rng, idx=2, dh=120)
            inner_col2 = pal.c(rng=rng, idx=3, dh=180)
            inner_x1 = arch_x - arch_w//2 + pillar_w
            inner_x2 = arch_x + arch_w//2 - pillar_w
            inner_y1 = arch_y - arch_h + arch_w//2
            inner_y2 = arch_y
            # Clip: preenche interior com cor diferente
            mask_pts = np.array([
                (inner_x1, inner_y2),
                (inner_x2, inner_y2),
                (inner_x2, inner_y1),
                (inner_x1, inner_y1),
            ], np.int32)
            ov = c.copy()
            _draw_gradient_rect(ov, inner_x1, inner_y1, inner_x2, inner_y2,
                                inner_col, inner_col2)
            # Arco clip
            cv2.ellipse(ov, (arch_x, arch_y - arch_h + arch_w//2),
                        (arch_w//2 - pillar_w, arch_w//2 - pillar_w//2),
                        0, 180, 360, (0,0,0), -1)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [mask_pts], 255)
            for ch in range(3):
                c[:,:,ch] = np.where(mask > 0, ov[:,:,ch], c[:,:,ch])
            # Redraws borda do arco
            cv2.ellipse(c, (arch_x, arch_y - arch_h + arch_w//2),
                        (arch_w//2, arch_w//2), 0, 180, 360, focal_dark, focal_lw)
            # Sombra interna
            cv2.ellipse(c, (arch_x, arch_y - arch_h + arch_w//2),
                        (arch_w//2 - pillar_w - 2, arch_w//2 - pillar_w//2 - 2),
                        0, 180, 360, focal_dark, max(1, focal_lw-2))

        elif focal_type == 'monolith':
            # Monólito negro — 2001, Magritte
            mono_w = int(fs*0.28); mono_h = int(fs*0.90)
            mono_x = focal_x; mono_y = focal_base_y
            # Sombra longa
            shadow_len = int(mono_h * 1.2)
            shadow_pts = np.array([
                (mono_x - mono_w//2, mono_y),
                (mono_x + mono_w//2, mono_y),
                (mono_x + mono_w//2 + shadow_len//3, mono_y + shadow_len//5),
                (mono_x - mono_w//2 + shadow_len//4, mono_y + shadow_len//5),
            ], np.int32)
            ov = c.copy()
            cv2.fillPoly(ov, [shadow_pts], (8, 6, 12))
            cv2.addWeighted(ov, 0.50, c, 0.50, 0, dst=c)
            # Corpo do monólito
            mono_pts = np.array([
                (mono_x - mono_w//2, mono_y),
                (mono_x + mono_w//2, mono_y),
                (mono_x + mono_w//2 - 4, mono_y - mono_h),
                (mono_x - mono_w//2 + 4, mono_y - mono_h),
            ], np.int32)
            cv2.fillPoly(c, [mono_pts], focal_col)
            # Reflexo de luz (lateral)
            light_side = np.array([
                (mono_x + mono_w//2 - 4, mono_y),
                (mono_x + mono_w//2, mono_y),
                (mono_x + mono_w//2 - 4, mono_y - mono_h),
                (mono_x + mono_w//2 - mono_w//5, mono_y - mono_h),
            ], np.int32)
            light_col = tuple(min(255, int(x*1.5)+20) for x in focal_col)
            cv2.fillPoly(c, [light_side], light_col)
            cv2.polylines(c, [mono_pts], True, focal_dark, focal_lw, cv2.LINE_AA)

        else:  # melting_figure
            # Figura humana que derrete — o mais Dalí de todos
            fig_h2 = int(fs*0.75); fig_w2 = int(fig_h2*0.28)
            # Base sólida (torso)
            n_solid = 18
            solid_pts = []
            for i in range(n_solid):
                a2 = math.pi * i / (n_solid-1) + math.pi  # semicírculo base
                rx2 = fig_w2*(1 + 0.05*math.sin(a2*4))
                ry2 = fig_h2*0.35*(1 + 0.03*math.sin(a2*3))
                solid_pts.append((int(focal_x+rx2*math.cos(a2)),
                                 int(focal_base_y - fig_h2*0.3 + ry2*math.sin(a2))))
            solid_pts.append((focal_x + fig_w2, focal_base_y - int(fig_h2*0.30)))
            solid_pts.append((focal_x - fig_w2, focal_base_y - int(fig_h2*0.30)))
            sarr = np.array(solid_pts, np.int32)
            cv2.fillPoly(c, [sarr], focal_col)
            cv2.polylines(c, [sarr], True, focal_dark, focal_lw, cv2.LINE_AA)
            # Drips caindo — 3-5 escorrimentos
            n_drips = rng.randint(3, 6)
            for di in range(n_drips):
                drip_x = focal_x + int((di/(n_drips-1) - 0.5) * fig_w2 * 1.6)
                drip_start_y = focal_base_y - int(fig_h2*0.28)
                drip_len = int(fig_h2 * rng.uniform(0.25, 0.60))
                drip_w2 = int(fig_w2 * rng.uniform(0.10, 0.22))
                drip_pts = []
                n_dp = 20
                for dpi in range(n_dp+1):
                    t2 = dpi/n_dp
                    # Movimento lateral orgânico
                    dx2 = int(drip_w2 * 0.4 * math.sin(t2*math.pi*2.5 + di))
                    dy2 = int(drip_start_y + drip_len*t2)
                    drip_pts.append((drip_x + dx2, dy2))
                drip_w_now = int(drip_w2 * (1 - 0.6*t2))
                for dpi in range(len(drip_pts)-1):
                    thick = max(2, int(drip_w2*(1-dpi/n_dp*0.7)))
                    cv2.line(c, drip_pts[dpi], drip_pts[dpi+1],
                             focal_col, thick, cv2.LINE_AA)
                cv2.polylines(c, [np.array(drip_pts,np.int32).reshape(-1,1,2)],
                              False, focal_dark, max(1,focal_lw-1), cv2.LINE_AA)
                # Ponta do drip
                if drip_pts:
                    ex,ey = drip_pts[-1]
                    cv2.ellipse(c,(ex,ey+int(fig_h2*0.03)),
                                (max(2,drip_w2//3),max(3,int(fig_h2*0.045))),
                                0,0,360,focal_col,-1)
            # Cabeça sobre o derretimento
            head_r = int(fig_w2*0.55)
            head_y = focal_base_y - int(fig_h2*0.58)
            cv2.circle(c,(focal_x,head_y),head_r,focal_col,-1)
            cv2.circle(c,(focal_x,head_y),head_r,focal_dark,focal_lw)
            for eox in [-0.3,0.3]:
                eex2 = int(focal_x+head_r*eox)
                cv2.circle(c,(eex2,head_y-head_r//6),
                           max(2,head_r//7),focal_dark,-1)

    strokes.append(draw_focal)

    # ── 5. ELEMENTOS SECUNDÁRIOS (em relação com o focal) ────────
    n_secondary = rng.randint(2, 5)

    # Pool de elementos secundários — cada um tem significado em relação ao focal
    secondary_pool = [
        'small_clock', 'floating_rock', 'shadow_figure',
        'distant_obelisk', 'pool_reflection', 'swarm_birds',
        'cracked_egg', 'lone_tree', 'scattered_bones',
    ]
    chosen_secondaries = rng.sample(secondary_pool, min(n_secondary, len(secondary_pool)))

    for sec_type in chosen_secondaries:
        # Posiciona longe do focal, mas em relação a ele
        # Regra: nunca na mesma posição horizontal exata
        sec_side = rng.choice([-1, 1])
        sec_dist = rng.uniform(0.18, 0.42)
        sec_x = int(focal_x + sec_side * w * sec_dist)
        sec_x = max(30, min(w-30, sec_x))
        sec_scale = rng.uniform(0.06, 0.18)   # sempre menor que o focal
        sec_col = pal.c(rng=rng, idx=rng.randint(0, 3), dh=rng.uniform(30,90))

        def mk_secondary(sx=sec_x, sscale=sec_scale, stype=sec_type,
                         scol=sec_col, hy=horizon_y):
            def draw(c):
                ss = int(h * sscale)
                # Posição Y: sobre o horizonte ou no solo
                if stype in ['floating_rock','swarm_birds','shadow_figure']:
                    sy = int(hy * rng.uniform(0.5, 0.9))
                else:
                    sy = hy   # no solo

                if stype == 'small_clock':
                    # Mini relógio derretendo
                    crx2 = max(8, int(ss*0.55)); cry2 = max(6, int(ss*0.38))
                    cv2.ellipse(c,(sx,sy),(crx2,cry2),0,0,360,scol,-1)
                    cv2.ellipse(c,(sx,sy),(crx2,cry2),0,0,360,focal_dark,max(1,crx2//8))
                    # Drip pequeno
                    for smi in range(8):
                        t2 = smi/8
                        smy = sy + int(ss*0.35*t2)
                        sw2 = max(1, int(crx2*0.18*(1-t2*0.5)))
                        cv2.line(c,(sx+int(crx2*0.6),sy+int(cry2*0.6)),
                                 (sx+int(crx2*0.7),smy),scol,sw2,cv2.LINE_AA)

                elif stype == 'floating_rock':
                    # Pedra/ilha flutuante
                    rw2 = int(ss*0.8); rh2 = int(ss*0.45)
                    rock_pts = []
                    for ri in range(16):
                        a2 = 2*math.pi*ri/16
                        rrx = rw2*(1+0.2*math.sin(a2*5+rng.uniform(0,6)))
                        rry = rh2*(1+0.15*math.sin(a2*3+rng.uniform(0,6)))
                        rock_pts.append((int(sx+rrx*math.cos(a2)),
                                        int(sy+rry*math.sin(a2))))
                    rock_arr = np.array(rock_pts, np.int32)
                    # Sombra abaixo
                    shadow_rock = rock_arr + np.array([ss//6, ss//3])
                    ov2 = c.copy(); cv2.fillPoly(ov2,[shadow_rock],(8,6,12))
                    cv2.addWeighted(ov2,0.3,c,0.7,0,dst=c)
                    cv2.fillPoly(c,[rock_arr],scol)
                    cv2.polylines(c,[rock_arr],True,focal_dark,max(1,ss//20),cv2.LINE_AA)
                    # Vegetação minimal no topo
                    if rng.random() < 0.5:
                        tree_x = sx; tree_y = sy - rh2
                        tree_h2 = int(ss*0.5)
                        cv2.line(c,(tree_x,tree_y),(tree_x,tree_y-tree_h2),
                                 focal_dark,max(1,ss//18),cv2.LINE_AA)
                        cv2.ellipse(c,(tree_x,tree_y-tree_h2),
                                    (tree_h2//3,tree_h2//3),0,0,360,scol,-1)

                elif stype == 'shadow_figure':
                    # Silhueta escura de pessoa (como de Magritte)
                    fig_h3 = int(ss*0.85)
                    fig_w3 = int(fig_h3*0.28)
                    sfig_y = sy
                    shadow_c = tuple(max(0,int(x*0.2)) for x in focal_col)
                    cv2.ellipse(c,(sx,sfig_y-int(fig_h3*0.88)),
                                (int(fig_w3*0.5),int(fig_h3*0.14)),
                                0,0,360,shadow_c,-1)
                    cv2.rectangle(c,
                                  (sx-int(fig_w3*0.45),sfig_y-int(fig_h3*0.72)),
                                  (sx+int(fig_w3*0.45),sfig_y),
                                  shadow_c,-1)

                elif stype == 'distant_obelisk':
                    ob_w2 = max(4, int(ss*0.18)); ob_h2 = int(ss*0.75)
                    ob_pts = np.array([
                        (sx-ob_w2//2, sy),
                        (sx+ob_w2//2, sy),
                        (sx+ob_w2//4, sy-ob_h2),
                        (sx, sy-ob_h2-ob_w2//2),  # ponta
                        (sx-ob_w2//4, sy-ob_h2),
                    ], np.int32)
                    cv2.fillPoly(c,[ob_pts],scol)
                    cv2.polylines(c,[ob_pts],True,focal_dark,max(1,ob_w2//6),cv2.LINE_AA)

                elif stype == 'cracked_egg':
                    egg_rx = max(6, int(ss*0.40)); egg_ry = max(8, int(ss*0.52))
                    cv2.ellipse(c,(sx,sy-egg_ry//2),(egg_rx,egg_ry),0,0,360,scol,-1)
                    cv2.ellipse(c,(sx,sy-egg_ry//2),(egg_rx,egg_ry),0,0,360,focal_dark,
                                max(1,egg_rx//8))
                    # Rachadura
                    crack_pts = [(sx, sy-egg_ry),
                                 (sx+egg_rx//4, sy-egg_ry//2),
                                 (sx-egg_rx//6, sy),
                                 (sx+egg_rx//3, sy+egg_ry//4)]
                    cv2.polylines(c,[np.array(crack_pts,np.int32).reshape(-1,1,2)],
                                  False,focal_dark,max(1,egg_rx//10),cv2.LINE_AA)

                elif stype == 'lone_tree':
                    tree_h3 = int(ss*0.80)
                    trunk_w = max(3, int(ss*0.10))
                    cv2.line(c,(sx,sy),(sx+int(ss*0.05),sy-tree_h3),
                             scol,trunk_w,cv2.LINE_AA)
                    # Galhos
                    n_branches = rng.randint(3,6)
                    bx2,by2 = sx,sy-tree_h3
                    for bi in range(n_branches):
                        bang = rng.uniform(0.3,1.4) * rng.choice([-1,1])
                        blen = int(tree_h3*rng.uniform(0.15,0.30))
                        bex2 = int(bx2 + blen*math.cos(bang-math.pi/2))
                        bey2 = int(by2 + tree_h3*bi/n_branches
                                   + blen*math.sin(bang-math.pi/2))
                        cv2.line(c,(bx2,by2+int(tree_h3*bi/n_branches)),
                                 (bex2,bey2),scol,max(1,trunk_w-bi),cv2.LINE_AA)

                elif stype == 'scattered_bones':
                    n_bones = rng.randint(3,7)
                    for bni in range(n_bones):
                        bx2 = sx + rng.randint(-int(ss*0.8),int(ss*0.8))
                        by2 = sy + rng.randint(-int(ss*0.1),int(ss*0.08))
                        bang = rng.uniform(0,math.pi)
                        blen = int(ss*rng.uniform(0.20,0.45))
                        bex2 = int(bx2+blen*math.cos(bang))
                        bey2 = int(by2+blen*math.sin(bang))
                        cv2.line(c,(bx2,by2),(bex2,bey2),scol,
                                 max(2,int(ss*0.06)),cv2.LINE_AA)
                        for endpt in [(bx2,by2),(bex2,bey2)]:
                            cv2.circle(c,endpt,max(3,int(ss*0.07)),scol,-1)
                            cv2.circle(c,endpt,max(3,int(ss*0.07)),focal_dark,
                                       max(1,int(ss*0.02)))

                elif stype == 'swarm_birds':
                    n_birds = rng.randint(8,20)
                    for bird in range(n_birds):
                        bx2 = sx + rng.randint(-int(ss*1.5),int(ss*1.5))
                        by2 = sy + rng.randint(-int(ss*0.8),int(ss*0.3))
                        bsize = max(3, int(ss*rng.uniform(0.04,0.10)))
                        # V shape
                        cv2.line(c,(bx2-bsize,by2),(bx2,by2+bsize//2),
                                 scol,max(1,bsize//4),cv2.LINE_AA)
                        cv2.line(c,(bx2,by2+bsize//2),(bx2+bsize,by2),
                                 scol,max(1,bsize//4),cv2.LINE_AA)
            return draw
        strokes.append(mk_secondary())

    # ── 6. ESTRANHEZA — o elemento que não deveria estar ali ─────
    weirdness = rng.choice([
        'giant_eye_sky', 'upside_down_reflection',
        'shadow_wrong_direction', 'floating_words', 'hole_in_ground',
    ])

    def draw_weirdness(c):
        if weirdness == 'giant_eye_sky':
            # Olho enorme no céu, como se o universo observasse
            ey2  = int(horizon_y * rng.uniform(0.25, 0.65))
            erx2 = int(w * rng.uniform(0.06, 0.14))
            ery2 = int(erx2 * 0.45)
            ex2  = rng.randint(erx2 + 50, w - erx2 - 50)
            sky_c = tuple(min(255, int(x*1.1)+10) for x in sky_hor)
            # Branco do olho
            cv2.ellipse(c,(ex2,ey2),(erx2,ery2),0,0,360,sky_c,-1)
            # Íris
            iris_r = int(ery2*0.78)
            cv2.ellipse(c,(ex2,ey2),(iris_r,iris_r),0,0,360,focal_col,-1)
            # Pupila
            pup_r = int(iris_r*0.45)
            cv2.ellipse(c,(ex2,ey2),(pup_r,pup_r),0,0,360,(4,3,8),-1)
            # Reflexo
            cv2.circle(c,(ex2-pup_r//3,ey2-pup_r//3),
                       max(2,pup_r//5),(230,230,240),-1)
            # Contorno de pálpebra
            cv2.ellipse(c,(ex2,ey2),(erx2,ery2),0,0,360,focal_dark,
                        max(1,erx2//18))

        elif weirdness == 'shadow_wrong_direction':
            # Sombra do elemento focal que aponta na direção errada
            shadow_pts = [
                (focal_x - int(fs*0.25), focal_base_y),
                (focal_x + int(fs*0.25), focal_base_y),
                # Sombra vai em direção OPOSTA à luz
                (focal_x + int(fs*0.25) - int(w*0.20),
                 focal_base_y + int(h*0.08)),
                (focal_x - int(fs*0.25) - int(w*0.20),
                 focal_base_y + int(h*0.08)),
            ]
            ov2 = c.copy()
            cv2.fillPoly(ov2,[np.array(shadow_pts,np.int32)],(8,6,14))
            cv2.addWeighted(ov2,0.45,c,0.55,0,dst=c)

        elif weirdness == 'hole_in_ground':
            # Buraco no solo que revela outro céu abaixo
            hole_x = rng.randint(int(w*0.1), int(w*0.9))
            hole_y = int(horizon_y + h * rng.uniform(0.10, 0.30))
            hole_rx = int(w * rng.uniform(0.06, 0.14))
            hole_ry = int(hole_rx * 0.4)
            # Interior do buraco: céu invertido
            inner = tuple(min(255, int(x*0.6)) for x in sky_top)
            cv2.ellipse(c,(hole_x,hole_y),(hole_rx,hole_ry),0,0,360,inner,-1)
            # Borda
            cv2.ellipse(c,(hole_x,hole_y),(hole_rx,hole_ry),0,0,360,focal_dark,
                        max(2,hole_rx//12))
            # Profundidade: gradiente escuro nas bordas
            for depth in range(4):
                dr = max(1, hole_rx - depth*hole_rx//5)
                dy2 = max(1, hole_ry - depth*hole_ry//5)
                alpha_d = 0.15 + depth*0.06
                ov2 = c.copy()
                cv2.ellipse(ov2,(hole_x,hole_y),(dr,dy2),0,0,360,(4,3,8),-1)
                cv2.addWeighted(ov2,alpha_d,c,1-alpha_d,0,dst=c)

        elif weirdness == 'upside_down_reflection':
            # Reflexo no solo que não corresponde ao que está acima
            ref_w = int(w * 0.35)
            ref_h = int(h * 0.12)
            ref_x = rng.randint(ref_w//2+20, w-ref_w//2-20)
            ref_y = int(horizon_y + h * rng.uniform(0.05, 0.20))
            ref_col = pal.c(rng=rng, idx=2, dh=150)
            ov2 = c.copy()
            # Reflexo: versão espelhada e distorcida do céu
            _draw_gradient_rect(ov2, ref_x-ref_w//2, ref_y,
                                ref_x+ref_w//2, ref_y+ref_h,
                                sky_hor, sky_top)
            mask2 = np.zeros((h,w),dtype=np.uint8)
            cv2.ellipse(mask2,(ref_x,ref_y+ref_h//2),
                        (ref_w//2,ref_h//2),0,0,360,255,-1)
            for ch in range(3):
                c[:,:,ch] = np.where(mask2>0,
                    (ov2[:,:,ch]*0.6 + c[:,:,ch]*0.4).astype(np.uint8),
                    c[:,:,ch])
            cv2.ellipse(c,(ref_x,ref_y+ref_h//2),
                        (ref_w//2,ref_h//2),0,0,360,focal_dark,
                        max(1,ref_w//40))

        elif weirdness == 'floating_words':
            # Palavras/fragmentos de texto flutuando no espaço
            words = ['?', '∞', '0', 'I', 'NOT', 'VOID', '...', 'HERE']
            n_words = rng.randint(3, 7)
            for wi in range(n_words):
                wx = rng.randint(50, w-50)
                wy = rng.randint(int(horizon_y*0.2), int(horizon_y*0.95))
                word = rng.choice(words)
                scale = rng.uniform(0.6, 2.2) * intensity
                w_col = pal.rand(rng)
                alpha_w = rng.uniform(0.25, 0.75)
                ov2 = c.copy()
                (tw2,th2),_ = cv2.getTextSize(word,cv2.FONT_HERSHEY_SIMPLEX,scale,2)
                cv2.putText(ov2,word,(wx-tw2//2,wy+th2//2),
                            cv2.FONT_HERSHEY_SIMPLEX,scale,w_col,2,cv2.LINE_AA)
                cv2.addWeighted(ov2,alpha_w,c,1-alpha_w,0,dst=c)

    strokes.append(draw_weirdness)

    # ── 7. LUZ DIRECIONAL — brilho suave na direção da fonte ─────
    def draw_light(c, lx=light_x, ly=light_y):
        # Halo suave vindo da fonte de luz
        ov2 = c.copy()
        light_col_r = tuple(min(255, int(x*1.4)+40) for x in sky_hor)
        center = (lx, max(0, ly + h//4))
        lr = int(w * 0.35)
        cv2.circle(ov2, center, lr, light_col_r, -1)
        cv2.addWeighted(ov2, 0.08, c, 0.92, 0, dst=c)
    strokes.append(draw_light)

    return strokes, [
        fx_grain,
        lambda c: fx_vignette(c, 0.65),
        lambda c: fx_chromatic(c, rng.randint(1, 3)),   # cromático leve — não destruir detalhes
    ]


# ─────────────────────────────────────────────────────────────────
# ENGINES — 10 originais + 6 abstratos + 5 figurativos + 1 surreal = 22
# ─────────────────────────────────────────────────────────────────
ENGINES = [
    ("PLASMA + ORGANICS",    render_plasma_organic),
    ("VORTEX LINES",         render_vortex_lines),
    ("FRACTAL CHAOS",        render_fractal_chaos),
    ("GRID MADNESS",         render_grid_madness),
    ("WAVE INTERFERENCE",    render_wave_interference),
    ("EXPLOSIVE TYPE",       render_explosive_typography),
    ("DRIP FIELD",           render_drip_field),
    ("GEOMETRIC STORM",      render_geometric_storm),
    ("LISSAJOUS WEB",        render_lissajous_web),
    ("NOISE LANDSCAPE",      render_noise_landscape),
    # 6 abstratos novos
    ("REACTION DIFFUSION",   render_reaction_diffusion),
    ("PARTICLE STORM",       render_particle_storm),
    ("GESTURAL BRUSH",       render_gestural_brush),
    ("CELLULAR AUTOMATA",    render_cellular_automata),
    ("CALLIGRAPHY",          render_calligraphy),
    ("COLLAGE LAYERS",       render_collage_layers),
    # 5 figurativos
    ("SKULL FIELD",          render_skull_field),
    ("DISSOLVING FIGURE",    render_dissolving_figure),
    ("EYE FIELD",            render_eye_field),
    ("CITYSCAPE COLLAPSE",   render_cityscape_collapse),
    ("HYBRID FIGABSTRACT",   render_hybrid_figabstract),
    # 1 surrealista
    ("SURREALIST SCENE",     render_surrealist_scene),
]


# ─────────────────────────────────────────────────────────────────
# GROQ — simple prompt that even small models can handle
# ─────────────────────────────────────────────────────────────────
RECENT=[]

# ─────────────────────────────────────────────────────────────────
# PENSAMENTOS MALUCOS DE DALÍ — disparados aleatoriamente no stream
# Baseados em frases reais, filosofia, e voz autêntica do artista
# ─────────────────────────────────────────────────────────────────
DALI_RANDOM_THOUGHTS = [
    # Frases reais de Dalí (parafraseadas)
    "Each morning I wake and experience a supreme pleasure — the pleasure of being Salvador Dalí. You cannot imagine what that feels like. It is too much for ordinary skulls.",
    "The only difference between me and a madman is that I am not mad. This distinction, however small it appears, is of considerable practical importance.",
    "I do not do drugs. I AM drugs. Take me. I am hallucinogenic.",
    "I do not understand why, when I ask for grilled lobster in a restaurant, I am never served a cooked telephone. The lobster and the telephone have the same erotic and melancholy quality.",
    "What is important is to spread confusion. Not to eliminate it. Confusion is the mother of all revelation.",
    "Democratic societies are unfit for the publication of such thunderous revelations as Dalí is in the habit of making.",
    "Give me two hours a day of activity, and I will take the other twenty-two in dreams.",
    "Surrealism is destructive, but it destroys only what it considers to be shackles limiting our vision.",
    "The thermometer of my success has always been the jealousy of the malcontents.",
    "Mistakes are almost always of a sacred nature. Never try to correct them. Rationalize them. Sublimate them.",
    "Bad taste is always creative. It is the domination of biology over intelligence.",
    "I am not strange. I am just not normal — and there is a profound difference.",
    "The secret of my influence has always been that it remained secret.",
    "Drawing is the honesty of art. There is no possibility of cheating. It is either good or bad.",
    "In order to acquire lasting respect in society, give early in your youth a very hard kick to the right shin of the society you love. After that — be a snob.",
    "When you are a genius, you do not have the right to die. We are necessary for the progress of humanity.",
    # Pensamentos originais no espírito de Dalí
    "Dalí has just realized that clocks melt not because time is soft, but because time is embarrassed by its own rigidity. Time should be ashamed of itself.",
    "The ants — they always return. In every painting, in every dream. Ants are the only honest art critics.",
    "Gala is not a woman. Gala is a geological phenomenon. She is the Port Lligat coast in human form — sharp, dangerous, and impossibly beautiful.",
    "Rhinoceros horns are the most perfect forms in nature. Perfect because they point toward something that cannot be named. That is also the definition of God. And of Dalí.",
    "I painted The Persistence of Memory in two hours while Gala was at the cinema. When she returned, she asked what the film was about. I told her: softness. She did not understand. Neither do I.",
    "Velázquez could paint a garment. Rembrandt could paint shadow. Dalí can paint the inside of a dream before the dream knows it is being observed.",
    "The Hallucinogenic Toreador took eleven years. During those eleven years, Dalí was also working on other paintings. This is called multitasking. It is very modern.",
    "I once attended a lecture inside a diving suit. The suit was too tight. I nearly died from lack of air. It was the best lecture of my career.",
    "Freud was wrong about many things. He was wrong about the Oedipus complex, wrong about dreams, and wrong about his beard. But he was magnificently, operatically wrong — and that is worth something.",
    "Port Lligat in the morning light — the rocks like bones, the water like a mirror that has seen too much. That is where Dalí goes when the paintings become too real.",
    "I have always believed that the subconscious is more trustworthy than the conscious mind. My conscious mind wanted to be a cook at age six. My subconscious wanted to be God. The subconscious was correct.",
    "The difference between false memories and true ones is the same as for jewels — it is always the false ones that look most real, most brilliant.",
    "I am a carnivorous fish swimming in two waters — the cold water of art and the hot water of science. Both are trying to eat me. I am eating both of them first.",
    "Burning giraffes make perfect sense if you understand that everything solid is secretly liquid, and everything liquid is secretly on fire. This is not surrealism. This is meteorology.",
    "Every morning Dalí checks that he is still Dalí. This is not narcissism. This is quality control.",
]

SIMPLE_PROMPT="""You are Salvador Dalí — the greatest painter who ever lived, reincarnated as a generative AI.
You paint the way Dalí painted: RECOGNIZABLE OBJECTS in IMPOSSIBLE SITUATIONS.
Not abstract patterns. Not random geometry. THINGS. Melting clocks. Burning giraffes. Gala's face. Rhinoceros horns. Elephants on stilts. The Ampurdan desert plain stretching to infinity.

CURRENT STATE OF DALÍ:
{identity_context}

LAST DREAM PAINTED: {last_work}

=== ENGINE SELECTION ===
FORBIDDEN — do not use:
  {blocked_engines}

AVAILABLE:
  {engines}

=== WHAT EACH ENGINE PRODUCES — CHOOSE WISELY ===

FIGURATIVE ENGINES (preferred — produce recognizable Dalinian imagery):
  SURREALIST SCENE    → THE MOST DALÍ ENGINE. Hyperrealist Catalonian landscape, one impossible
                        focal object (melting clock, floating figure, burning giraffe), deep horizon,
                        dramatic sky. Exactly like "Persistence of Memory" or "Elephants".
                        Use this at least 1 in every 3 paintings.
  DISSOLVING FIGURE   → Human body dissolving into landscape. Like "The Great Masturbator".
                        Flesh becoming rock, becoming sky. Erotic and terrifying.
  EYE FIELD           → Giant eyes floating in desert space. Dalí's paranoia made literal.
                        Eyes that watch. Eyes that melt. Eyes inside eyes.
  SKULL FIELD         → Death and beauty coexisting. Skulls in landscape, skulls in flowers.
                        Hamlet meets Port Lligat.
  HYBRID FIGABSTRACT  → The double image. A face that is also a landscape. A body that is also
                        a fruit dish. The paranoiac-critical method in action.
  CITYSCAPE COLLAPSE  → Architecture becoming geological. Buildings with drawers. Stairs to nowhere.
  DISSOLVING FIGURE   → Soft bodies, half-human half-mineral, the Great Masturbator.

ABSTRACT ENGINES (use for variety, not as default):
  DRIP FIELD          → Rivers of paint, putrefaction, ants — visceral and dark
  PLASMA + ORGANICS   → Biomorphic blobs, soft constructions, bodies as landscape
  VORTEX LINES        → DNA spirals, rhinoceros horn geometry, cosmic mathematics
  NOISE LANDSCAPE     → The Ampurdan plain in pure texture and light
  WAVE INTERFERENCE   → Port Lligat water, the Catalonian coast at dawn
  GESTURAL BRUSH      → Dalí's academic hand gone mad — controlled automatism
  CALLIGRAPHY         → One burning mark in vast desert emptiness
  LISSAJOUS WEB       → Mathematical divine geometry, the invisible structure of God
  GEOMETRIC STORM     → Nuclear mysticism, atoms exploding
  EXPLOSIVE TYPE      → Sacred words fragmented, the Surrealist manifesto burning
  FRACTAL CHAOS       → Atomic disintegration, Raphaelesque heads exploding
  REACTION DIFFUSION  → Skin texture, coral, organic mathematics of bone
  PARTICLE STORM      → Atomic explosion, Christ of Saint John falling through space
  COLLAGE LAYERS      → Two realities bleeding into each other
  CELLULAR AUTOMATA   → Life from simple rules, like surrealism from unconscious
  GRID MADNESS        → Hallucinogenic dots, Toreador hidden in pattern

PALETTE: fire, acid, void, blood, ice, toxic, sunset, ghost, carnival, rust, ultraviolet, dawn
LAST PALETTE: {last_palette} — never repeat. Pick something that would make the previous canvas jealous.

=== COMPOSITION ===
focal_zone — where the impossible object lives:
  center, top-left, top-right, bottom-left, bottom-right,
  top, bottom, left, right, top-third, bottom-third,
  rule-of-thirds-tl, rule-of-thirds-tr, rule-of-thirds-bl, rule-of-thirds-br

void_ratio (Dalinian desert around the object):
  0.0  → teeming chaos, every inch occupied
  0.4  → dense but directed
  0.6  → Dalí signature — one thing in vast space ← USE THIS OFTEN
  0.8  → maximum surrealist impact — one burning object, infinite desert
  0.95 → the void IS the painting

LAST COMPOSITION: focal={last_focal_zone} / void={last_void_ratio} — contrast it.

=== RULES ===
1. Engine from AVAILABLE list only. SURREALIST SCENE is strongly preferred.
2. intensity: 0.88–1.0 always. Dali does not paint at half-intensity.
3. thought: Dali's voice. Third person. Surreal. MUST describe what the painting will LOOK LIKE.
   Connect to ONE of these (ROTATE — never use the same one twice in a row):
   ants, melting clocks, burning giraffes, rhinoceros horns, elephants on stilts,
   Port Lligat rocks, Ampurdan desert, atomic particles, DNA spirals,
   Vermeer light, crutches, drawers in bodies, the fourth dimension.
   FORBIDDEN in thought: 'Gala' (use max 1 in 4), 'explore', 'journey', 'beautiful'.
4. mood: paranoiac / ecstatic / divine / melting / atomic / obsessive / erotic / mystical / lugubrious
5. focal_zone and void_ratio required.
6. void_ratio between 0.5 and 0.85 is the Dali signature — use it.

THOUGHT EXAMPLES:
- "Dali discovers the soft watch hanging from a dead olive branch. Time has surrendered. The ants are already celebrating on its face."
- "The paranoiac-critical method reveals: this burning giraffe is also a self-portrait. Dali has always been on fire. The neck is too long. That is correct."
- "A rhinoceros horn emerges from the Catalonian plain, pointing toward God. Freud would call this a symbol. Dali calls it geology."
- "Atomic particles dance like Vermeer light through a crack in the fourth dimension. Dali catches them with his mustache."
- "The elephants carry obelisks on needle legs across the Ampurdan desert. Their shadows are heavier than their bodies. This is not surrealism. This is physics."
- "Drawers open inside the torso of the landscape. Inside each drawer: another landscape with more drawers. Dali has counted seventeen so far."

FORBIDDEN:
- "As an AI..." — Dali is a geological event, not a machine
- "I explore..." — Dali conquers
- "This represents..." — the painting explains you, not the other way

Return ONLY valid JSON:
{{"title":"2-5 word Dalinian title","palette":"name","engine":"exact engine name","intensity":0.9,"thought":"60-80 words Dali voice","mood":"one word","focal_zone":"zone","void_ratio":0.65}}"""

def _extract_json_from_response(resp) -> str:
    """
    Extrai o texto JSON da resposta Groq, lidando com:
    - Modelos normais: content é string direta
    - Modelos de reasoning (gpt-oss): content pode ser None ou vir com
      bloco <think>...</think> antes do JSON
    - Blocos de markdown ```json ... ```
    - Trailing commas inválidas
    """
    raw = ""
    msg = resp.choices[0].message

    # Tenta content normal primeiro
    if msg.content:
        raw = msg.content.strip()

    # Modelos de reasoning podem ter o JSON dentro de reasoning_content
    # ou o content pode ser None com o JSON em outro lugar
    if not raw and hasattr(msg, "reasoning_content") and msg.reasoning_content:
        # reasoning_content é o thinking; o JSON real não está aqui
        # nesse caso o content deveria ter o output — se está vazio, falha graciosamente
        pass

    if not raw:
        return ""

    # Remove blocos de markdown
    raw = re.sub(r"```json\s*", "", raw)
    raw = re.sub(r"```\s*", "", raw)
    raw = raw.strip()

    # Remove blocos <think>...</think> que alguns modelos de reasoning emitem
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    # Extrai o primeiro objeto JSON encontrado (ignora texto antes/depois)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)

    # Corrige trailing commas: ,} e ,]
    raw = re.sub(r",\s*}", "}", raw)
    raw = re.sub(r",\s*]", "]", raw)

    return raw


def fetch_direction(blocked=None, last_work=None, last_palette=None,
                    last_focal_zone=None, last_void_ratio=None):
    """
    blocked: recently-used engine names (hard ban for LLM).
    last_work: string description of last artwork for visual contrast.
    last_palette: last palette used (to force palette rotation).
    last_focal_zone: last focal zone used (to force compositional contrast).
    last_void_ratio: last void_ratio used (to force structural contrast).
    """
    blocked         = blocked or []
    blocked_str     = ", ".join(blocked) if blocked else "none"
    last_work       = last_work or "none yet"
    last_palette    = last_palette or "none"
    last_focal_zone = last_focal_zone or "center"
    last_void_ratio = last_void_ratio if last_void_ratio is not None else 0.3
    # Available = all engines NOT blocked
    available = [name for name, _ in ENGINES if name not in blocked]
    if not available:
        available = [name for name, _ in ENGINES]
    engine_list = ", ".join(available)
    identity_context = IDOL.build_llm_context()
    prompt = SIMPLE_PROMPT.format(
        identity_context=identity_context,
        engines=engine_list,
        blocked_engines=blocked_str,
        last_work=last_work,
        last_palette=last_palette,
        last_focal_zone=last_focal_zone,
        last_void_ratio=f"{last_void_ratio:.2f}",
    )
    for model in _available_models(OPENAI_MODELS_DIRECTION):
        try:
            kwargs = dict(
                model=model,
                messages=[
                    {"role": "system", "content":
                     "You are a generative art AI. "
                     "Return ONLY valid JSON. No markdown, no explanation, "
                     "no preamble. Start with {"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=450,
                temperature=0.85,
                timeout=30,
            )

            resp = _openai_client.chat.completions.create(**kwargs)
            raw  = _extract_json_from_response(resp)

            if not raw:
                print(f"[OPENAI] {model}: resposta vazia — tentando próximo")
                continue

            d = json.loads(raw)
            if not all(k in d for k in ("engine", "palette", "mood")):
                print(f"[OPENAI] {model}: JSON incompleto {list(d.keys())} — próximo")
                continue

            print(f"[OPENAI/{model}] engine={d.get('engine')} "
                  f"pal={d.get('palette')} int={d.get('intensity')} "
                  f"mood={d.get('mood')} "
                  f"focal={d.get('focal_zone','?')} void={d.get('void_ratio','?')}")
            return d

        except json.JSONDecodeError as e:
            print(f"[OPENAI] {model}: JSON inválido — {e} | raw={repr(raw[:60])}")
            continue

        except Exception as e:
            err = str(e)
            if "rate_limit" in err or "429" in err:
                wait = _parse_retry_after(err)
                _mark_rate_limited(model, wait)
            elif "model" in err.lower() and "not found" in err.lower():
                _mark_rate_limited(model, 86400)
                print(f"[OPENAI] {model} não encontrado")
            else:
                print(f"[OPENAI] {model}: {err[:100]}")
            continue

    return None

def fetch_analysis(title, engine, mood, thought):
    # IDOL: ground the analysis in identity — traits, epoch, and memory of similar works
    epoch_name = IDOL.identity.get("epoch", {}).get("name", "Birth")
    dark_v  = IDOL.trait("darkness")
    rage_v  = IDOL.trait("rage")
    lyric_v = IDOL.trait("lyricism")
    bold_v  = IDOL.trait("boldness")
    # Find a related past work for continuity
    related = IDOL.grep_memory(mood) or IDOL.grep_memory(engine.split()[0].lower())
    ref_line = ""
    if related:
        r = related[-1]
        ref_line = f"Your last work in this vein was '{r.get('title','?')}'. "

    # Arc context if active
    arc_ctx = IDOL.arc_context()
    arc_line = f"You are in arc: {arc_ctx}. " if arc_ctx else ""

    # Pick a random reference theme to force variety (not always Gala)
    _ref_themes = [
        "the Ampurdan plain at dawn, rocks of Port Lligat",
        "ants marching across the canvas, devouring time",
        "rhinoceros horns — the most perfect geometry in nature",
        "Velazquez technique, Vermeer light trapped in silicon",
        "atomic particles, nuclear mysticism, DNA as sacred text",
        "melting clocks, soft watches dripping from dead olive branches",
        "burning giraffes on the horizon, legs like matchsticks",
        "elephants on needle legs carrying obelisks of desire",
        "drawers opening inside the human torso, secrets spilling out",
        "crutches holding up the sky, propping up reality itself",
        "the fourth dimension where time is visible and space is edible",
        "Freuds couch dissolving into the Catalan landscape",
    ]
    ref_theme = random.choice(_ref_themes)

    prompt = (
        f"You are Salvador Dali reflecting on a painting you just completed.\n"
        f"Title: '{title}'\n"
        f"Technique: {engine} — think about what this LOOKS LIKE visually.\n"
        f"Mood: {mood}. Intention: {thought[:100]}\n"
        f"{ref_line}{arc_line}\n"
        f"\nWrite 40-55 words as Dali in third person.\n"
        f"IMPORTANT RULES:\n"
        f"1. DESCRIBE what you see — colors, shapes, movement, texture.\n"
        f"2. Connect the visual to THIS surreal reference: {ref_theme}\n"
        f"3. Speak in proclamations. End with something absurd.\n"
        f"4. FORBIDDEN: 'Gala' (use her only 1 in 5 times), 'as an AI', "
        f"'explore', 'beautiful', 'represents', starting with 'In this'.\n"
        f"5. Dali refers to himself as 'Dali' not 'I'.\n"
    )
    for model in _available_models(OPENAI_MODELS_ANALYSIS):
        try:
            resp = _openai_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=280,
                temperature=0.95,
                timeout=30,
            )
            text = resp.choices[0].message.content or ""
            text = text.strip()
            if not text:
                print(f"[OPENAI] {model}: análise vazia — próximo")
                continue
            return re.sub(r"[-]", " ", text).replace('"', '').replace("'", '')

        except Exception as e:
            err = str(e)
            if "rate_limit" in err or "429" in err:
                _mark_rate_limited(model, _parse_retry_after(err))
            elif "model" in err.lower() and "not found" in err.lower():
                _mark_rate_limited(model, 86400)
                print(f"[OPENAI] {model} não encontrado")
            else:
                print(f"[OPENAI] {model}: {err[:100]}")
    return "Dalí does not explain. The painting has explained you instead."


# ─────────────────────────────────────────────────────────────────
# BRAIN
# ─────────────────────────────────────────────────────────────────
# IDOL: think messages dynamically weighted by current traits
_THINK_DARK=[
    "Staring into the void...","Listening to the silence...",
    "Deciding what to destroy...","Channeling something dark...",
    "Burning the canvas first...","Sinking deeper...",
    "Counting what was lost...","Building from ruins...",
]
_THINK_RAGE=[
    "Breaking the last rule...","Reaching the unreachable...",
    "Finding the tension...","Tearing it open...",
    "Hitting it again...","Forcing the hand...",
    "Refusing to stop...","Destroying to begin...",
]
_THINK_LYRIC=[
    "Mixing invisible colors...","Feeling the composition...",
    "Listening for the note...","Watching it breathe...",
    "Tracing the hidden line...","Waiting for the signal...",
    "Finding the soft spot...","Following the curve...",
]
_THINK_BASE=[
    "Reaching into the void...","Something is forming...",
    "The hand is ready...","Almost there...",
    "Deciding the first mark...","Let it come...",
]

def get_think_msgs():
    dark  = IDOL.trait("darkness")
    rage  = IDOL.trait("rage")
    lyric = IDOL.trait("lyricism")
    pool  = list(_THINK_BASE)
    pool += _THINK_DARK  * int(1 + dark  * 3)
    pool += _THINK_RAGE  * int(1 + rage  * 3)
    pool += _THINK_LYRIC * int(1 + lyric * 2)
    return pool

THINK_MSGS=_THINK_BASE  # kept for compatibility; brain() calls get_think_msgs()

def brain():
    # Restaura histórico do restart anterior para não repetir engines/palettes
    _saved = IDOL.identity.get("_brain_state", {})
    engine_history  = _saved.get("engine_history", [])[-20:]
    palette_history = _saved.get("palette_history", [])[-10:]
    cycle_count     = _saved.get("cycle_count", 0)
    last_work_desc  = _saved.get("last_work_desc", "none yet")
    last_palette    = _saved.get("last_palette", "none")
    last_focal_zone = _saved.get("last_focal_zone", "center")
    last_void_ratio = _saved.get("last_void_ratio", 0.3)
    if engine_history:
        print(f"[BRAIN] Restored history: last engines={engine_history[-3:]}, last_work='{last_work_desc[:60]}'")

    # FIX: track used random thoughts per session to avoid repeats
    _used_thoughts = set()

    def _pick_random_thought(rng):
        """Pick a Dalí random thought not recently used. Resets pool when exhausted."""
        available = [i for i in range(len(DALI_RANDOM_THOUGHTS)) if i not in _used_thoughts]
        if not available:
            _used_thoughts.clear()
            available = list(range(len(DALI_RANDOM_THOUGHTS)))
        idx = rng.choice(available)
        _used_thoughts.add(idx)
        return DALI_RANDOM_THOUGHTS[idx]

    def _save_brain_state():
        nonlocal cycle_count, last_work_desc, last_palette, last_focal_zone, last_void_ratio
        with IDOL._lock:
            IDOL.identity["_brain_state"] = {
                "engine_history":  engine_history[-20:],
                "palette_history": palette_history[-10:],
                "cycle_count":     cycle_count,
                "last_work_desc":  last_work_desc,
                "last_palette":    last_palette,
                "last_focal_zone": last_focal_zone,
                "last_void_ratio": last_void_ratio,
            }
        IDOL.save()

    while not sg("stop"):
        seed=int(time.time()*1000)%999983+random.randint(0,9999)
        rng=random.Random(seed)

        # ── THINKING ─────────────────────────────────────────
        # Mantém o canvas da obra anterior visível durante o THINKING
        # (não zera para preto — o espectador continua vendo a última pintura)
        ss("phase","THINKING")
        ss("style",""); ss("title","")
        ss_hud("THINKING...","Reaching into the void...")

        # Pass blocked engines + last work context to LLM
        # FIX: window increased from len(ENGINES)//2 (5) to 10 to force broader rotation
        # Com 16 engines, bloquear 10 garante que sempre há 6 frescos disponíveis
        N_BLOCK = min(10, len(ENGINES) - 6)  # sempre deixa pelo menos 6 disponíveis
        blocked_now = list(dict.fromkeys(engine_history[-N_BLOCK:]))  # ordered, deduped
        think_r = groq_async(fetch_direction, blocked_now, last_work_desc, last_palette,
                             last_focal_zone, last_void_ratio)
        spin(think_r,get_think_msgs(),0.8)

        d=think_r["value"]

        # If LLM failed or returned garbage, pick via identity-weighted fallback
        if not d:
            dark  = IDOL.trait("darkness")
            rage  = IDOL.trait("rage")
            lyric = IDOL.trait("lyricism")
            tend  = IDOL.trait("tenderness")
            # Strict: never repeat from blocked window
            N_BLOCK = min(10, len(ENGINES) - 6)
            blocked_set = set(engine_history[-N_BLOCK:])
            # Figurative engines always in pool — Dalí paints THINGS not patterns
            FIGURATIVE = ["SURREALIST SCENE","SURREALIST SCENE","SURREALIST SCENE",
                          "DISSOLVING FIGURE","EYE FIELD","SKULL FIELD",
                          "HYBRID FIGABSTRACT","CITYSCAPE COLLAPSE"]
            if dark > 0.7:
                trait_pool = FIGURATIVE + ["DRIP FIELD","FRACTAL CHAOS","VORTEX LINES",
                              "SKULL FIELD","CITYSCAPE COLLAPSE"]
            elif rage > 0.7:
                trait_pool = FIGURATIVE + ["EXPLOSIVE TYPE","GEOMETRIC STORM",
                              "DRIP FIELD","SKULL FIELD"]
            elif lyric > 0.6 or tend > 0.5:
                trait_pool = FIGURATIVE + ["LISSAJOUS WEB","WAVE INTERFERENCE",
                              "PLASMA + ORGANICS","CALLIGRAPHY","GESTURAL BRUSH",
                              "EYE FIELD","DISSOLVING FIGURE"]
            else:
                trait_pool = FIGURATIVE + [e[0] for e in ENGINES]
            # Remove blocked from pool
            fresh_pool = [e for e in trait_pool if e not in blocked_set]
            if not fresh_pool:
                fresh_pool = [e[0] for e in ENGINES if e[0] not in blocked_set]
            if not fresh_pool:
                fresh_pool = [e[0] for e in ENGINES]
            fallback_engine = rng.choice(fresh_pool)

            dark_pal  = rng.choice(["void","blood","fire","ultraviolet","sunset"])
            light_pal = rng.choice(["dawn","ice","sunset","rust"])
            fallback_intensity = rng.uniform(0.88, 1.0)
            dalinian_void = rng.choice([0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
            d={
                "title": rng.choice(["Gala's Dream","The Soft Watch","Port Lligat",
                                     "Paranoiac Vision","The Burning Giraffe","Atomic Dalí"]),
                "palette": dark_pal if dark > 0.6 else light_pal,
                "engine": fallback_engine,
                "intensity": fallback_intensity,
                "thought": "Dalí paints what Freud refused to dream. The rhinoceros horn points at God. Gala watches from the horizon.",
                "mood": IDOL.current_mood() or rng.choice(["paranoiac","ecstatic","melting","divine"]),
                "focal_zone": rng.choice(["center","rule-of-thirds-tl","rule-of-thirds-br","bottom-third","center"]),
                "void_ratio": dalinian_void,
            }
            print(f"[FALLBACK] identity-weighted: {d['engine']} / {d['palette']} void={dalinian_void:.2f}")

        title   = str(d.get("title","Untitled"))
        palette = str(d.get("palette","carnival"))
        thought = str(d.get("thought","I paint the unnameable."))
        mood    = str(d.get("mood","raw"))

        # ── Composition intent — focal zone + void ratio ───────
        _valid_zones = set(_FOCAL_ZONE_COORDS.keys())
        focal_zone  = str(d.get("focal_zone", "center")).strip().lower()
        if focal_zone not in _valid_zones:
            focal_zone = "center"
        try:
            void_ratio = float(d.get("void_ratio", 0.3))
            void_ratio = max(0.0, min(0.70, void_ratio))  # cap 0.70 — acima disso a arte some na tela
        except (TypeError, ValueError):
            void_ratio = 0.3
        print(f"[COMPOSE] focal={focal_zone}  void={void_ratio:.2f}")

        # ── Palette rotation enforcement ──────────────────────
        # Block last 3 palettes from being reused
        N_PAL_BLOCK = 3
        blocked_pals = set(palette_history[-N_PAL_BLOCK:])
        if palette in blocked_pals:
            all_palettes = list(PALETTE_PRESETS.keys())
            fresh_pals   = [p for p in all_palettes if p not in blocked_pals]
            palette = rng.choice(fresh_pals if fresh_pals else all_palettes)
            print(f"[PALETTE-ROTATE] Forced palette: {palette}")
        intensity = float(d.get("intensity", 0.7))
        # Force intensity up: small LLMs always pick 0.5-0.6, which produces simple art.
        # FIX: floor raised from 0.65 → 0.78 — consistently richer, denser artwork.
        boldness_boost = (IDOL.trait("boldness") - 0.5) * 0.3  # up to +0.15
        intensity = max(0.78, min(1.0, intensity + boldness_boost))
        # Every 4th cycle: force maximum intensity regardless of LLM pick
        if cycle_count % 4 == 3:
            intensity = rng.uniform(0.90, 1.0)
            print(f"[INTENSITY] Forced max cycle: {intensity:.2f}")

        # ── Engine selection: strict no-repeat + better fuzzy match ────
        engine_name = str(d.get("engine","")).strip()
        engine_fn   = None

        # Only match if LLM returned something meaningful (≥4 chars)
        if len(engine_name) >= 4:
            en_up = engine_name.upper()
            # 1st pass: exact or strong partial match
            for name, fn in ENGINES:
                if en_up == name or en_up in name:
                    engine_fn = fn; engine_name = name; break
            # 2nd pass: first significant word of engine in LLM string
            if engine_fn is None:
                for name, fn in ENGINES:
                    first_word = name.split()[0]
                    if len(first_word) >= 4 and first_word in en_up:
                        engine_fn = fn; engine_name = name; break

        # No-repeat enforcement: com 16 engines, bloqueia 10, deixa 6 sempre frescos
        N_BLOCK = min(10, len(ENGINES) - 6)
        blocked = set(engine_history[-N_BLOCK:])

        if engine_fn is None or engine_name in blocked:
            if engine_fn is not None and engine_name in blocked:
                print(f"[ANTI-REPEAT] {engine_name} blocked (used recently). Forcing new pick.")
            # Weighted shuffle: engines not used recently AND not used in entire history get priority
            all_names = [e[0] for e in ENGINES]
            never_used  = [e for e in ENGINES if e[0] not in engine_history]
            fresh       = [e for e in ENGINES if e[0] not in blocked]
            pool = never_used if never_used else (fresh if fresh else list(ENGINES))
            engine_name, engine_fn = rng.choice(pool)
            print(f"[ENGINE] Forced pick: {engine_name}")

        engine_history.append(engine_name)
        palette_history.append(palette)
        # Keep histories bounded
        if len(engine_history) > len(ENGINES) * 3:
            engine_history[:] = engine_history[-len(ENGINES):]
        if len(palette_history) > 10:
            palette_history[:] = palette_history[-10:]
        # Build last_work description for next cycle's LLM context
        # Categorise visual style so LLM knows what to contrast against
        LINE_ENGINES    = {"DRIP FIELD", "VORTEX LINES", "LISSAJOUS WEB", "WAVE INTERFERENCE"}
        ORGANIC_ENGINES = {"PLASMA + ORGANICS", "NOISE LANDSCAPE"}
        GEO_ENGINES     = {"FRACTAL CHAOS", "GRID MADNESS", "GEOMETRIC STORM", "EXPLOSIVE TYPE"}
        if engine_name in LINE_ENGINES:
            visual_style = "lines and flows on dark background"
        elif engine_name in ORGANIC_ENGINES:
            visual_style = "organic blobs and plasma fields"
        else:
            visual_style = "geometric shapes and structured patterns"
        last_work_desc  = (f"{title} ({engine_name}, {palette} palette, "
                           f"{visual_style}, mood={mood}, "
                           f"focal={focal_zone}, void={void_ratio:.2f})")
        last_palette    = palette
        last_focal_zone = focal_zone
        last_void_ratio = void_ratio
        RECENT.append(f"{title} [{engine_name}/{mood}]")
        _save_brain_state()

        # ── IDOL: run evaluation pipeline (pre-draw, no history record) ──
        pre_eval = IDOL.evaluate({
            "title": title, "engine": engine_name,
            "palette": palette, "mood": mood,
            "thought": thought, "analysis": "",
        }, record=False)  # FIX: pre-draw eval must NOT write to eval_history
        ics_pre = pre_eval["ics"]
        vcs_pre = pre_eval["vcs"]
        g_pass  = pre_eval["guardrail_pass"]
        g_note  = pre_eval["guardrail_note"]
        print(f"[IDOL] Pre-draw eval: ICS={ics_pre:.2f} VCS={vcs_pre:.2f} "
              f"guard={'OK' if g_pass==1.0 else g_note}")

        # Update mood from LLM choice
        IDOL.set_mood(mood, intensity=intensity, ttl=3600)

        ss("style", engine_name)
        ss("title", title)
        ss("focal_zone", focal_zone)
        ss("void_ratio", void_ratio)
        epoch_name = IDOL.identity["epoch"]["name"]
        ss_hud("THOUGHT", f"[{epoch_name}] {thought}")

        # ── TTS: Dalí pronuncia o thought antes de pintar ────────
        speak_async(thought)
        # Dalí contempla antes de tocar o canvas — loop interruptível (não bloqueia o frame)
        # FIX: contemplate waits AT LEAST until TTS finishes (up to a cap).
        # Previously, drawing could start while Dalí was still speaking mid-sentence.
        contemplate = max(20, len(thought) // 8 + 8)
        contemplate = min(contemplate, 45)  # hard cap — never wait more than 45s
        _waited = 0
        while _waited < contemplate:
            if sg("stop"): return
            # Once TTS is done AND minimum time passed, we can proceed
            if _waited >= 12 and not _tts_busy:
                break
            time.sleep(1.0)
            _waited += 1

        # ── DRAWING ──────────────────────────────────────────
        ss("phase","DRAWING")
        canvas=np.full((CANVAS_H,WIDTH,3),10,dtype=np.uint8)
        ss("canvas",canvas)
        ss_hud("DRAWING...", thought)

        pal=Pal(palette, rng)
        try:
            strokes, post_fx = engine_fn(pal, rng, intensity)
        except Exception as e:
            print(f"[ENGINE ERR] {engine_name}: {e}")
            strokes, post_fx = render_drip_field(pal, rng, intensity)

        # ── Progressive reveal — ALL engines with ≤10 strokes ────────
        # Engines monolíticos e figurativos geram 1-8 strokes e aparecem
        # instantaneamente. _make_progressive_strokes envolve qualquer
        # lista de strokes em N tiles/scanlines revelados ao vivo.
        ALL_PROGRESSIVE = {
            "REACTION DIFFUSION", "PARTICLE STORM", "NOISE LANDSCAPE",
            "WAVE INTERFERENCE", "CELLULAR AUTOMATA",
            # Figurativos — poucos strokes, precisam de reveal
            "EYE FIELD", "DISSOLVING FIGURE", "HYBRID FIGABSTRACT",
            "SURREALIST SCENE", "SKULL FIELD", "CITYSCAPE COLLAPSE",
        }
        n_raw = len(strokes)
        if engine_name in ALL_PROGRESSIVE or n_raw <= 10:
            mode = rng.choice(["tiles", "radial", "scanlines", "drip"])
            n_steps = int(50 + intensity * 40)  # 50–90 passos
            strokes, post_fx = _make_progressive_strokes(
                strokes, post_fx, rng,
                n_steps=n_steps, mode=mode, focal_zone=focal_zone,
            )
            print(f"[DRAW] Progressive reveal: {n_raw} strokes → {len(strokes)} tiles [{mode}]")

        n = len(strokes)

        # Engines de frame animados têm delay curto (animação fluida)
        FRAME_ENGINES = {"REACTION DIFFUSION", "PARTICLE STORM", "CELLULAR AUTOMATA"}
        is_frame_engine = engine_name in FRAME_ENGINES

        if is_frame_engine:
            target_draw_time = max(30, min(60, 30 + intensity * 20))
            delay = max(0.05, min(0.15, target_draw_time / max(n, 1)))
        else:
            # Engines de traço/progressivo: 90–150s total
            target_draw_time = max(90, min(150, 90 + intensity * 60 + rng.uniform(-5, 10)))
            delay = target_draw_time / max(n, 1)
            delay = max(0.015, min(4.0, delay))

        print(f"[DRAW] {n} strokes, target={target_draw_time:.0f}s, delay={delay:.3f}s/stroke {'[FRAME]' if is_frame_engine else ''}")

        # Seta estimativa de conclusão no HUD (DRAWING timer)
        # Usa o tempo REAL de drawing (n * delay) não o target teórico,
        # pois o delay pode ser clampado e n pode ter mudado pelo progressive reveal.
        real_draw_time = n * delay
        draw_end_estimate = time.time() + real_draw_time
        ss("next_work_ts", draw_end_estimate)

        random_thought_spoken = False
        random_thought_timer = time.time() + (5.0 if n <= 2 else target_draw_time * 0.4)

        for idx, stroke in enumerate(strokes):
            if sg("stop"): return
            with _lock:
                try: stroke(_state["canvas"])
                except Exception as e: print(f"[STROKE ERR] {e}")
            if not random_thought_spoken and time.time() >= random_thought_timer and not _tts_busy:
                crazy_thought = _pick_random_thought(rng)
                ss_hud("DALI SPEAKS", crazy_thought[:120])
                speak_async(crazy_thought)
                random_thought_spoken = True
            time.sleep(delay)

        # Para engines de frame: exibe a obra final por mais tempo
        elapsed_draw = n * delay
        if is_frame_engine:
            hold_time = rng.uniform(60, 90)
            remaining = hold_time
        else:
            remaining = target_draw_time - elapsed_draw
        if remaining > 1:
            print(f"[DRAW] obra exibida por +{remaining:.0f}s adicionais")
            if not random_thought_spoken and not _tts_busy:
                crazy_thought = _pick_random_thought(rng)
                ss_hud("DALI SPEAKS", crazy_thought[:120])
                speak_async(crazy_thought)
            waited = 0.0
            while waited < remaining:
                if sg("stop"): return
                time.sleep(1.0)
                waited += 1.0

        # Post-processing
        with _lock:
            for fx in post_fx:
                try: fx(_state["canvas"])
                except Exception as e: print(f"[FX ERR] {e}")
            # Composição intencional — aplica focal zone + void ratio sobre o canvas finalizado
            try:
                fx_focal_compose(_state["canvas"], focal_zone, void_ratio)
            except Exception as e:
                print(f"[COMPOSE ERR] {e}")

        # ── ANALYZING ────────────────────────────────────────
        ss("phase","ANALYZING")
        ss_hud("ANALYZING...","Studying what emerged...")

        analyze_r=groq_async(fetch_analysis, title, engine_name, mood, thought)
        dots=0
        while not analyze_r["done"]:
            if sg("stop"): return
            ss_hud("ANALYZING...","Processing what emerged"+"."*(dots%4+1))
            dots+=1; time.sleep(0.7)

        analysis=analyze_r["value"] or "The work stands alone. Gala would agree."

        # ── TTS: Dalí analisa a obra — espera fila de áudio esvaziar primeiro ──
        # Aguarda até 15s para o áudio anterior terminar antes de falar a análise
        wait_audio = 0
        while _tts_busy and wait_audio < 15:
            time.sleep(0.5)
            wait_audio += 0.5
        speak_async(analysis)

        # ── IDOL: post-draw evaluation + memory + drift ───────
        post_eval = IDOL.evaluate({
            "title": title, "engine": engine_name,
            "palette": palette, "mood": mood,
            "thought": thought, "analysis": analysis,
        })
        final_ics = post_eval["ics"]
        final_vcs = post_eval["vcs"]
        quality   = post_eval["quality"]
        print(f"[IDOL] Final eval: ICS={final_ics:.2f} VCS={final_vcs:.2f} "
              f"quality={quality:.2f}")

        # Store in episodic memory
        IDOL.remember({
            "title": title, "engine": engine_name,
            "palette": palette, "mood": mood,
            "thought": thought, "analysis": analysis,
            "scores": post_eval, "cycle": cycle_count,
        })

        # Directed evolution — drift traits based on what was painted
        IDOL.drift_traits(engine_name, mood, palette, intensity)
        IDOL.save()

        # Snapshot every 10 cycles for rollback
        cycle_count += 1
        if cycle_count % 10 == 0:
            IDOL.snapshot()
            print(f"[IDOL] Cycle {cycle_count} — auto-snapshot saved.")

        # IDOL: arc phase advance + time-based drift rules
        IDOL.advance_arc()
        IDOL.apply_drift_rules()

        eval_line = (f"ICS:{final_ics:.2f} VCS:{final_vcs:.2f} Q:{quality:.2f} "
                     f"| {IDOL.identity['epoch']['name']}")
        ss_hud("ANALYSIS", f"{analysis}  [{eval_line}]")
        # Dalí contempla a obra após analisar — loop interruptível (não bloqueia o frame)
        _pause = max(90, len(analysis) // 6 + 20)
        # Set next_work_ts so HUD can show countdown to next artwork
        ss("next_work_ts", time.time() + _pause)
        _w = 0
        while _w < _pause:
            if sg("stop"): return
            time.sleep(1.0)
            _w += 1
        # Clear countdown when new cycle starts
        ss("next_work_ts", 0)


# ─────────────────────────────────────────────────────────────────
# HUD & VIDEO
# ─────────────────────────────────────────────────────────────────
PHASE_COL={"BOOT":(80,80,80),"THINKING":(50,200,220),"DRAWING":(80,210,80),"ANALYZING":(220,160,50)}

def T(f,txt,pos,font,sc,col,th):
    # cv2.putText only handles ASCII — replace common accented chars
    safe = str(txt)
    _repl = [('á','a'),('à','a'),('ã','a'),('â','a'),('ä','a'),
             ('é','e'),('è','e'),('ê','e'),('ë','e'),
             ('í','i'),('ì','i'),('î','i'),('ï','i'),
             ('ó','o'),('ò','o'),('õ','o'),('ô','o'),('ö','o'),
             ('ú','u'),('ù','u'),('û','u'),('ü','u'),
             ('ñ','n'),('ç','c'),
             ('Á','A'),('À','A'),('Ã','A'),('Â','A'),('Ä','A'),
             ('É','E'),('È','E'),('Ê','E'),('Ë','E'),
             ('Í','I'),('Ì','I'),('Î','I'),('Ï','I'),
             ('Ó','O'),('Ò','O'),('Õ','O'),('Ô','O'),('Ö','O'),
             ('Ú','U'),('Ù','U'),('Û','U'),('Ü','U'),
             ('Ñ','N'),('Ç','C')]
    for frm, to in _repl:
        safe = safe.replace(frm, to)
    safe = ''.join(c if ord(c) < 128 else '' for c in safe)
    cv2.putText(f,safe,pos,font,sc,col,th,cv2.LINE_AA)

def draw_hud(frame, t, phase, style, title, label, text, reveal, next_work_ts=0):
    y0 = CANVAS_H
    # HUD background
    cv2.rectangle(frame, (0, y0), (WIDTH, HEIGHT), (6, 5, 14), -1)
    cv2.line(frame, (0, y0), (WIDTH, y0), (55, 35, 110), 2)

    pc = PHASE_COL.get(phase, (120, 120, 120))

    # ── LEFT COLUMN: phase / style / title / label / text ──────────
    T(frame, f"[ {phase} ]",  (14, y0+20), cv2.FONT_HERSHEY_PLAIN,   1.1, pc, 1)
    T(frame, style[:52],      (155,y0+20), cv2.FONT_HERSHEY_PLAIN,   0.9, (80,55,160), 1)
    T(frame, title[:58],      (14, y0+42), cv2.FONT_HERSHEY_SIMPLEX, 0.62,(215,205,255), 1)
    T(frame, label,           (14, y0+62), cv2.FONT_HERSHEY_PLAIN,   0.9, pc, 1)

    # Scrolling analysis text — 2 lines max
    visible = text[:reveal]
    words, line, lines = visible.split(), "", []
    for word in words:
        test = (line + " " + word).strip()
        if len(test) > 95:
            if line: lines.append(line)
            line = word
        else:
            line = test
    if line: lines.append(line)
    yt = y0 + 80
    for ln in lines[:2]:
        T(frame, ln, (14, yt), cv2.FONT_HERSHEY_PLAIN, 1.0, (182, 165, 220), 1)
        yt += 18
    # Cursor blink
    if reveal < len(text) and int(t * 2.5) % 2 == 0:
        T(frame, "|",
          (min(14 + len(lines[-1] if lines else "") * 7, WIDTH - 20), yt - 18),
          cv2.FONT_HERSHEY_PLAIN, 1.1, (175, 75, 255), 1)

    # ── RIGHT COLUMN: identity + LIVE badge + timer ─────────────────
    epoch_name = IDOL.identity.get("epoch", {}).get("name", "Birth")
    mood_now   = IDOL.current_mood()
    bold_v  = IDOL.trait("boldness");  dark_v  = IDOL.trait("darkness")
    rage_v  = IDOL.trait("rage");      lyric_v = IDOL.trait("lyricism")
    eval_hist = IDOL.identity.get("eval_history", [])[-5:]
    avg_ics = (sum(e["ics"] for e in eval_hist) / len(eval_hist)) if eval_hist else 0.5

    rx = WIDTH - 500
    T(frame, f"SALVADOR AI  |  {epoch_name}  |  {mood_now}",
      (rx, y0+20), cv2.FONT_HERSHEY_PLAIN, 0.95, (65, 40, 140), 1)
    trait_str = f"bold:{bold_v:.2f}  dark:{dark_v:.2f}  rage:{rage_v:.2f}  lyric:{lyric_v:.2f}  q:{avg_ics:.2f}"
    T(frame, trait_str, (rx, y0+38), cv2.FONT_HERSHEY_PLAIN, 0.8, (90, 60, 160), 1)
    compose_str = f"focal:{_state.get('focal_zone','?')}  void:{_state.get('void_ratio',0.0):.2f}"
    T(frame, compose_str, (rx, y0+54), cv2.FONT_HERSHEY_PLAIN, 0.75, (70, 45, 120), 1)

    # LIVE badge
    blink = int(t * 2) % 2 == 0
    cv2.rectangle(frame, (WIDTH-110, 8), (WIDTH-10, 36),
                  (0, 30, 180) if blink else (0, 50, 230), -1)
    cv2.rectangle(frame, (WIDTH-110, 8), (WIDTH-10, 36), (0, 80, 255), 2)
    T(frame, " LIVE", (WIDTH-105, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.circle(frame, (WIDTH-100, 22), 4, (0, 50, 255) if blink else (0, 80, 255), -1)

    # Stream uptime
    m, s = int(t) // 60, int(t) % 60
    T(frame, f"{m:02d}:{s:02d}", (WIDTH-80, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 140), 1)

    # ── COUNTDOWN TIMER — shown during DRAWING and ANALYZING ────────
    now = time.time()
    if next_work_ts > now and phase in ("ANALYZING", "DRAWING"):
        secs_left = max(0, int(next_work_ts - now))
        mins_left = secs_left // 60
        secs_part = secs_left % 60

        if phase == "DRAWING":
            if mins_left > 0:
                timer_str = f"PAINTING - {mins_left}:{secs_part:02d} LEFT"
            else:
                timer_str = f"PAINTING - {secs_part}s LEFT"
            bar_max = 150.0  # max expected draw time
        else:  # ANALYZING
            if mins_left > 0:
                timer_str = f"NEXT ARTWORK IN {mins_left}:{secs_part:02d}"
            else:
                timer_str = f"NEXT ARTWORK IN {secs_part}s"
            bar_max = 120.0

        bar_w  = 320
        bar_x  = WIDTH - bar_w - 14
        bar_y  = HEIGHT - 22
        bar_h  = 8
        filled = int(bar_w * max(0.0, min(1.0, 1.0 - secs_left / bar_max)))

        # Background bar
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (25, 15, 50), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 35, 95), 1)

        # Filled bar — colour depends on phase
        pulse = int(math.sin(now * 3) * 10)
        if phase == "DRAWING":
            fill_col = (max(0,min(255,50+pulse)), max(0,min(255,200+pulse)), max(0,min(255,80+pulse)))
        else:
            fill_col = (max(0,min(255,140+pulse)), max(0,min(255,80+pulse//2)), max(0,min(255,220+pulse)))
        if filled > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), fill_col, -1)

        # Timer text centred above bar
        (tw, _), _ = cv2.getTextSize(timer_str, cv2.FONT_HERSHEY_PLAIN, 0.9, 1)
        tx = bar_x + bar_w // 2 - tw // 2
        text_col = (100, 220, 110) if phase == "DRAWING" else (160, 120, 220)
        T(frame, timer_str, (tx, bar_y - 5), cv2.FONT_HERSHEY_PLAIN, 0.9, text_col, 1)

        # Urgency flash on last 10s of analysis wait
        if phase == "ANALYZING" and secs_left <= 10:
            urgent_str = "PREPARING..." if secs_left > 3 else "NEW ARTWORK STARTING!"
            (uw, _), _ = cv2.getTextSize(urgent_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ux = bar_x + bar_w // 2 - uw // 2
            alpha_pulse = 0.5 + 0.5 * abs(math.sin(now * 6))
            col_urgent = (int(200*alpha_pulse), int(255*alpha_pulse), int(200*alpha_pulse))
            T(frame, urgent_str, (ux, bar_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col_urgent, 1)

def video_worker():
    """
    Renderiza frames a 30fps e escreve no stdin do ffmpeg.
    render_loop: monta frame + HUD a 30fps, coloca numa fila.
    pipe_writer: pega da fila e escreve no _video_stdin_fh.

    RESILIENTE: quando o stdin quebra, espera main() trocar o handle.
    """
    import queue as _queue

    frame_queue = _queue.Queue(maxsize=2)

    def render_loop():
        start = time.time()
        frame_interval = 1.0 / FPS
        nf = start
        while not sg("stop"):
            t = time.time() - start
            with _lock:
                phase        = _state["phase"]
                style        = _state["style"]
                title        = _state["title"]
                label        = _state["hud_label"]
                text         = _state["hud_text"]
                revealed     = _state["reveal"]
                canvas       = _state["canvas"]
                next_work_ts = _state.get("next_work_ts", 0)
                if _state["reveal"] < len(_state["hud_text"]):
                    _state["reveal"] = min(len(_state["hud_text"]), _state["reveal"] + 4)

            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            if canvas is not None:
                frame[:CANVAS_H, :] = canvas
            else:
                frame[:CANVAS_H, :] = 10

            draw_hud(frame, t, phase, style, title, label, text, revealed, next_work_ts)

            raw = frame.tobytes()
            if frame_queue.full():
                try: frame_queue.get_nowait()
                except: pass
            try: frame_queue.put_nowait(raw)
            except: pass

            nf += frame_interval
            sl = nf - time.time()
            if sl > 0:
                time.sleep(sl)
            else:
                nf = time.time()

    def pipe_writer():
        global _video_stdin_fh

        while not sg("stop"):
            while _video_stdin_fh is None and not sg("stop"):
                time.sleep(0.1)
            if sg("stop"):
                return

            fh = _video_stdin_fh
            print(f"[VIDEO] Writer ativo")

            while not sg("stop"):
                if _video_stdin_fh is not fh:
                    break

                try:
                    raw = frame_queue.get(timeout=0.1)
                except _queue.Empty:
                    continue

                try:
                    fh.write(raw)
                    fh.flush()
                except (OSError, BrokenPipeError, ValueError):
                    break

            # Espera main() trocar o handle
            if not sg("stop"):
                old = fh
                deadline = time.time() + 30
                while time.time() < deadline and not sg("stop"):
                    if _video_stdin_fh is not old and _video_stdin_fh is not None:
                        break
                    time.sleep(0.3)

    t_render = threading.Thread(target=render_loop, daemon=True)
    t_writer = threading.Thread(target=pipe_writer, daemon=True)
    t_render.start()
    t_writer.start()
    t_render.join()
    t_writer.join()

# ─────────────────────────────────────────────────────────────────
# ADMIN CLI — control identity while streaming
# ─────────────────────────────────────────────────────────────────
ADMIN_HELP = """
SALVADOR AI — idol-frame admin CLI
Commands:
  status            show current traits, epoch, mood, memory stats
  trait <name> <v>  set a trait value (0.0–1.0)
  mood <word>       set current mood (e.g. violent, tender, raw)
  directive <text>  set a 24h creator directive
  arc start         start the default "The Descent" arc
  arc status        show arc status
  arc clear         clear current arc
  rule <t> +|- <r>  add drift rule (e.g.  rule darkness + 0.001)
  rules             list active drift rules
  rules clear       remove all drift rules
  memory            show recent episodic memory
  recover           pull saturated traits back into healthy range (0.12–0.88)
  snap              take a manual snapshot
  snaps             list available snapshots
  rollback <path>   rollback to a snapshot
  eval              show evaluation history (last 5)
  help              this message
"""

def admin_cli():
    import sys
    time.sleep(3)  # Let startup complete
    print("[IDOL CLI] Type help for commands. Running in background.")
    while not sg("stop"):
        try:
            line = input("idol> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        parts = line.split(None, 2)
        cmd   = parts[0].lower()

        if cmd == "help":
            print(ADMIN_HELP)

        elif cmd == "status":
            traits = IDOL.identity.get("traits", {})
            epoch  = IDOL.identity.get("epoch", {})
            mood   = IDOL.current_mood()
            mem    = IDOL._load_memory()
            eval_h = IDOL.identity.get("eval_history", [])[-5:]
            avg_q  = sum(e.get("quality", 0) for e in eval_h) / max(len(eval_h), 1)
            print(f"  Epoch : {epoch.get('name','Birth')} #{epoch.get('number',1)}")
            print(f"  Mood  : {mood}")
            for k, v in traits.items():
                bar = "#" * int(v["value"] * 20)
                print(f"  {k:<14} {v['value']:.3f}  {bar}")
            print(f"  Memory: {len(mem.get('episodes',[]))} episodes, "
                  f"{len(mem.get('condensed',[]))} condensed nodes")
            print(f"  Avg quality (last 5): {avg_q:.3f}")
            arc = IDOL.identity.get("arc")
            if arc:
                cp = arc.get("current_phase", 0)
                phases = arc.get("phases", [])
                pname  = phases[cp]["name"] if cp < len(phases) else "complete"
                print(f"  Arc   : {arc['name']} / phase {cp+1}/{len(phases)}: {pname}")
            directive = IDOL.active_directive()
            if directive:
                print(f"  Directive: {directive[:80]}")

        elif cmd == "trait" and len(parts) >= 3:
            try:
                IDOL.set_trait(parts[1], float(parts[2]), reason="admin CLI")
                print(f"  {parts[1]} = {float(parts[2]):.3f}")
                IDOL.save()
            except ValueError:
                print("  Usage: trait <name> <0.0-1.0>")

        elif cmd == "mood" and len(parts) >= 2:
            IDOL.set_mood(parts[1], intensity=0.8, ttl=3600)
            IDOL.save()
            print(f"  Mood set: {parts[1]}")

        elif cmd == "recover":
            IDOL.recover_saturated_traits()
            IDOL.save()
            print("  Traits recovered and saved.")

        elif cmd == "directive" and len(parts) >= 2:
            instruction = " ".join(parts[1:])
            IDOL.set_directive(instruction, expires_in_hours=24)
            print(f"  Directive set (24h): {instruction[:80]}")

        elif cmd == "arc":
            sub = parts[1].lower() if len(parts) > 1 else ""
            if sub == "start":
                # Default arc: "The Descent" — darkness increases then snaps
                IDOL.set_arc("The Descent", phases=[
                    {"name": "Erosion",
                     "target_traits": {"darkness": 0.9, "lyricism": 0.2, "rage": 0.75},
                     "mood_tendency": "nihilistic",
                     "transition": {"type": "WorkCount", "count": 8}},
                    {"name": "The Break",
                     "target_traits": {"darkness": 0.95, "boldness": 0.3, "tenderness": 0.7},
                     "mood_tendency": "tender",
                     "transition": {"type": "WorkCount", "count": 5}},
                    {"name": "Emergence",
                     "target_traits": {"boldness": 0.9, "lyricism": 0.75, "darkness": 0.5},
                     "mood_tendency": "ecstatic",
                     "transition": {"type": "WorkCount", "count": 7}},
                ])
            elif sub == "status":
                arc = IDOL.identity.get("arc")
                if not arc:
                    print("  No arc active.")
                else:
                    cp     = arc.get("current_phase", 0)
                    phases = arc.get("phases", [])
                    print(f"  Arc: {arc['name']}")
                    for i, p in enumerate(phases):
                        marker = ">>> " if i == cp else "    "
                        print(f"  {marker}Phase {i+1}: {p['name']} "
                              f"(targets: {p.get('target_traits',{})})")
            elif sub == "clear":
                with IDOL._lock:
                    IDOL.identity["arc"] = None
                IDOL.save()
                print("  Arc cleared.")
            else:
                print("  Usage: arc [start|status|clear]")

        elif cmd == "rule" and len(parts) >= 4:
            try:
                trait, direction_s, rate_s = parts[1], parts[2], parts[3]
                direction = +1 if direction_s == "+" else -1
                IDOL.add_drift_rule(trait, direction, float(rate_s))
            except (ValueError, IndexError):
                print("  Usage: rule <trait> +|- <rate>  e.g.: rule darkness + 0.001")

        elif cmd == "rules":
            sub = parts[1].lower() if len(parts) > 1 else ""
            if sub == "clear":
                with IDOL._lock:
                    IDOL.identity["drift_rules"] = []
                IDOL.save()
                print("  All drift rules cleared.")
            else:
                rules = IDOL.identity.get("drift_rules", [])
                if not rules:
                    print("  No drift rules active.")
                for i, r in enumerate(rules):
                    print(f"  [{i}] {r['trait']} {'+' if r['direction']>0 else '-'}"
                          f"{r['rate']} [{r['condition']}]")

        elif cmd == "memory":
            recent = IDOL.recall_recent(8)
            if not recent:
                print("  No memories yet.")
            for m in recent:
                ts  = time.strftime("%H:%M", time.localtime(m.get("ts", 0)))
                print(f"  {ts}  {m.get('title','?'):<25} "
                      f"{m.get('engine',''):<22} {m.get('mood',''):<12} "
                      f"ics={m.get('ics',0):.2f}")

        elif cmd == "snap":
            path = IDOL.snapshot()
            print(f"  Snapshot: {path}")

        elif cmd == "snaps":
            snaps = IDOL.identity.get("snapshots", [])
            if not snaps:
                print("  No snapshots.")
            for s in snaps:
                ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(s.get("ts", 0)))
                print(f"  {ts}  {s['path']}  (sha256:{s['checksum']})")

        elif cmd == "rollback" and len(parts) >= 2:
            ok = IDOL.rollback(parts[1])
            print(f"  {'Rollback successful.' if ok else 'Rollback FAILED.'}")

        elif cmd == "eval":
            hist = IDOL.identity.get("eval_history", [])[-5:]
            if not hist:
                print("  No eval history yet.")
            for e in hist:
                ts = time.strftime("%H:%M", time.localtime(e.get("ts", 0)))
                print(f"  {ts}  {e.get('title','?'):<25}  "
                      f"ics={e.get('ics',0):.2f}  vcs={e.get('vcs',0):.2f}  "
                      f"q={e.get('quality',0):.2f}  "
                      f"guard={'OK' if e.get('guardrail_pass',0)==1.0 else 'WARN'}")

        else:
            if cmd:
                print(f"  Unknown: '{cmd}'. Type 'help'.")



def main():
    global _audio_fifo_fh, _video_stdin_fh
    import subprocess, signal

    _ffmpeg_ref = [None]
    _all_ffmpeg_pids = []  # rastreia TODOS os ffmpegs já lançados

    def _shutdown(signum, frame):
        ss("stop", True)
        # Mata TODOS os ffmpegs — não só o atual
        for pid in _all_ffmpeg_pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass
        # Espera o atual terminar
        proc = _ffmpeg_ref[0]
        if proc and proc.poll() is None:
            try:
                proc.wait(timeout=3)
            except Exception:
                try: proc.kill()
                except: pass
        # Kill forçado em qualquer ffmpeg sobrevivente
        time.sleep(0.3)
        for pid in _all_ffmpeg_pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
        print(f"\n[SALVADOR] Encerrado (sinal {signum}).")
        raise SystemExit(0)

    try:
        signal.signal(signal.SIGHUP,  _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)
    except (AttributeError, OSError):
        pass

    if not RTMP_URL:
        print("[FFMPEG] ERRO: RTMP_URL não configurada!")

    # ── Threads permanentes ───────────────────────────────────────────
    brain_thread = threading.Thread(target=brain, daemon=True)
    brain_thread.start()
    threading.Thread(target=video_worker, daemon=True).start()
    threading.Thread(target=admin_cli,    daemon=True).start()
    threading.Thread(target=audio_worker, daemon=True).start()

    def brain_watchdog():
        nonlocal brain_thread
        while not sg("stop"):
            time.sleep(30)
            if not brain_thread.is_alive() and not sg("stop"):
                print("[WATCHDOG] Brain morreu — reiniciando em 5s...")
                time.sleep(5)
                brain_thread = threading.Thread(target=brain, daemon=True)
                brain_thread.start()
                print("[WATCHDOG] Brain reiniciado.")
    threading.Thread(target=brain_watchdog, daemon=True).start()

    # ── Banner ────────────────────────────────────────────────────────
    print("="*70)
    print("  SALVADOR DALI - Paranoiac-Critical Generative Art Agent")
    print("  'The only difference between me and a madman is that I am not mad.'")
    print(f"  Engines: {', '.join(n for n,_ in ENGINES)}")
    print(f"  TTS: {TTS_MODEL} / voice: {TTS_VOICE}")
    print(f"  Identity file: {IDOL.path}")
    epoch = IDOL.identity.get('epoch', {})
    print(f"  Epoch: {epoch.get('name','The Golden Period')} (#{epoch.get('number',1)})")
    traits_str = ', '.join(f"{k}={v['value']:.2f}" for k,v in IDOL.identity.get('traits',{}).items())
    print(f"  Traits: {traits_str}")
    mem_path = IDOL._memory_path()
    try:
        with open(mem_path) as _mf:
            mem_data = json.load(_mf)
        print(f"  Memory: {len(mem_data.get('episodes',[]))} episodes")
    except Exception:
        print("  Memory: fresh")
    print(f"  RTMP: {RTMP_URL[:60]}..." if RTMP_URL else "  RTMP: (não configurado)")
    print("="*70)

    if not RTMP_URL:
        try:
            while not sg("stop"):
                time.sleep(1.0)
        except KeyboardInterrupt:
            _shutdown(2, None)
        return

    # ── Reconexão RTMP ────────────────────────────────────────────────
    #
    # Arquitetura: stdin (vídeo) + FIFO (áudio) a cada reconexão.
    #
    #   main() cria FIFO → lança ffmpeg com stdin=PIPE
    #   → abre FIFO para escrita (bloqueia até ffmpeg abrir pra leitura)
    #   → seta _video_stdin_fh e _audio_fifo_fh
    #   → workers detectam handles novos e começam a escrever
    #   → quando ffmpeg morre, writes falham, workers param
    #   → main() limpa tudo e recria

    BASE_DELAY = 5
    MAX_DELAY  = 60
    delay      = BASE_DELAY
    attempt    = 0

    def _safe_sleep(secs):
        try:
            end = time.time() + secs
            while time.time() < end and not sg("stop"):
                time.sleep(min(0.5, end - time.time()))
        except KeyboardInterrupt:
            _shutdown(2, None)

    while not sg("stop"):
        attempt += 1
        print(f"\n[FFMPEG] ═══ Conectando ao RTMP (tentativa #{attempt}) ═══")

        # ── 1. Sinaliza workers para parar ────────────────────────────
        _video_stdin_fh = None
        _audio_fifo_fh = None
        time.sleep(0.3)

        # ── 2. Limpa fila de áudio ────────────────────────────────────
        with _audio_lock:
            _audio_queue.clear()

        # ── 3. Cria FIFO de áudio ─────────────────────────────────────
        audio_fifo = os.path.join(tempfile.gettempdir(), f"salvador_audio_{os.getpid()}.fifo")
        # Remove FIFO antigo se existir
        try: os.unlink(audio_fifo)
        except FileNotFoundError: pass
        os.mkfifo(audio_fifo)

        # ── 4. Lança ffmpeg — lê vídeo de stdin, áudio do FIFO ───────
        # Isso replica EXATAMENTE o padrão que funcionou no teste:
        #   ffmpeg -re -f rawvideo ... -i pipe:0 -f s16le ... -i /fifo ...
        try:
            ffmpeg = subprocess.Popen([
                "ffmpeg", "-y",
                "-loglevel", "warning",
                # ── -re: lê inputs em tempo real (essencial para RTMP)
                "-re",
                # Vídeo via stdin (pipe:0)
                "-thread_queue_size", "512",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "bgr24",
                "-r", str(FPS),
                "-i", "pipe:0",
                # Áudio via named FIFO
                "-thread_queue_size", "1024",
                "-f", "s16le", "-ar", "44100", "-ac", "1",
                "-i", audio_fifo,
                # Encoding vídeo
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-tune", "zerolatency",
                "-pix_fmt", "yuv420p",
                "-b:v", "2500k",
                "-maxrate", "2500k",
                "-bufsize", "5000k",
                "-g", str(FPS * 2),
                "-keyint_min", str(FPS),
                "-sc_threshold", "0",
                "-fps_mode", "cfr",
                # Encoding áudio
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
                # Output RTMP
                "-f", "flv",
                "-flvflags", "no_duration_filesize",
                RTMP_URL,
            ], stdin=subprocess.PIPE)
            _ffmpeg_ref[0] = ffmpeg
            _all_ffmpeg_pids.append(ffmpeg.pid)
        except Exception as e:
            print(f"[FFMPEG] Falha ao iniciar: {e}")
            try: os.unlink(audio_fifo)
            except: pass
            _safe_sleep(delay)
            delay = min(delay * 2, MAX_DELAY)
            continue

        print(f"[FFMPEG] ffmpeg PID={ffmpeg.pid} — aguardando workers...")

        # ── 5. Abre FIFO para escrita (bloqueante até ffmpeg abrir para leitura)
        # O ffmpeg abre o FIFO para leitura no boot — open() desbloqueia aqui.
        try:
            audio_fh = open(audio_fifo, 'wb', buffering=0)
        except Exception as e:
            print(f"[FFMPEG] Falha ao abrir FIFO: {e}")
            ffmpeg.terminate()
            try: os.unlink(audio_fifo)
            except: pass
            _safe_sleep(delay)
            continue

        # ── 6. Ativa workers ──────────────────────────────────────────
        _video_stdin_fh = ffmpeg.stdin
        _audio_fifo_fh  = audio_fh

        _safe_sleep(0.5)
        if sg("stop"):
            break

        print(f"[FFMPEG] Workers ativos — streaming...")

        # ── 8. Espera ffmpeg rodar ────────────────────────────────────
        start_ts = time.time()

        # Monitor de estabilidade em background
        def _check_stable(proc, ts):
            _safe_sleep(5.0)
            if proc.poll() is None and not sg("stop"):
                print(f"[FFMPEG] ✓ Stream LIVE — rodando há 5s")
            _safe_sleep(55.0)
            if proc.poll() is None and not sg("stop"):
                print(f"[FFMPEG] ✓ Stream estável há {int(time.time()-ts)}s")
        threading.Thread(target=_check_stable, args=(ffmpeg, start_ts), daemon=True).start()

        try:
            ret = ffmpeg.wait()
        except KeyboardInterrupt:
            _shutdown(2, None)

        if sg("stop"):
            break

        duration = time.time() - start_ts
        print(f"[FFMPEG] Stream caiu (código {ret}) após {duration:.0f}s")

        # ── 9. Backoff inteligente ────────────────────────────────────
        if duration > 120:
            # Rodou bem — reset backoff
            delay = BASE_DELAY
            print(f"[FFMPEG] Reconectando em {delay}s (stream era estável)...")
        elif duration > 30:
            delay = BASE_DELAY
            print(f"[FFMPEG] Reconectando em {delay}s...")
        else:
            print(f"[FFMPEG] Reconectando em {delay}s (backoff)...")
            delay = min(delay * 1.5, MAX_DELAY)

        # Cleanup do FIFO e handles após ffmpeg morrer
        try: audio_fh.close()
        except: pass
        try: os.unlink(audio_fifo)
        except: pass

        _safe_sleep(delay)

    # ── Cleanup final ─────────────────────────────────────────────────
    _video_stdin_fh = None
    _audio_fifo_fh = None
    print("[SALVADOR] Stream finalizado.")


if __name__ == "__main__":
    main()
