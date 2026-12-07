#!/usr/bin/env python3
"""Made-up but realistic tool outputs for all 13 tools, for the eval fixtures and the LoRA dataset.

Stack outputs go through stack.py's own formatters with fake data, so the text is exactly what the real
tools return. Nothing real (titles in the library, torrents, users) goes into the public repo or to the
teacher API. Each generator takes a random.Random and returns (args, output_text).
Self-check: python3 train/fakes.py --test   |   sample: python3 train/fakes.py media_library
"""
import os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import stack  # noqa: E402
from websearch_mcp import NUDGE  # noqa: E402

GB, MB = 1 << 30, 1 << 20

SHOWS = ["Harbor Lights", "The Quiet Ward", "Neon Ronin", "Saltmarsh", "Orbital Kitchen", "Dust & Copper",
         "The Glasshouse Files", "Kitsune Express", "Northbound", "Paper Lanterns", "Iron Meridian", "Small Gods of Ohio",
         "Velvet Static", "The Cartographers", "Moonbase Delta", "Ashfall Academy", "Rook & Raven", "Tidewater"]
MOVIES = ["The Last Lighthouse", "Copper Sky", "Midnight Tram", "A Quiet Frequency", "Stormglass", "The Ninth Orchard",
          "Paper Tigers", "Low Orbit", "Blue Hour Heist", "The Salt Road", "Ember Valley", "Night Shift at Kepler",
          "Glass Animals", "The Long Thaw", "Arcade Kings", "Juniper Falls", "Red Meridian", "The Hollow Crown"]
ARTISTS = ["The Velvet Hours", "Mira Sol", "Northern Static", "Kaito Mori", "Lana Brightwater", "The Paper Kites Club",
           "DJ Ferrous", "Amber & the Owls", "Hollow Pines", "Rei Takahashi", "Cobalt Youth", "Sunday Engines"]
SONGS = ["Golden Static", "Neon Rain", "Paper Moon", "Slow Burn", "Midnight Drive", "Lighthouse", "Satellite Heart",
         "Cold Coffee", "Wildfire", "Echoes", "Summer Ghost", "Glass Hearts", "Runaway Train", "Blue Velvet Sky"]
USERS = ["dv", "mom", "dad", "guest", "riya", "arjun"]
DEVICES = [("Living Room TV", "Android TV"), ("iPhone", "Jellyfin iOS"), ("Laptop", "Jellyfin Web"),
           ("Bedroom Fire Stick", "Jellyfin for Fire TV"), ("iPad", "Infuse"), ("Pixel 8", "Jellyfin Android")]
LANGS = ["eng", "jpn", "spa", "fra", "deu", "hin", "kor", "ita", "por", "zho"]
CONTAINERS = ["jellyfin", "immich_server", "immich_machine_learning", "immich_postgres", "immich_redis", "komga",
              "mylar3", "qbittorrent", "sonarr", "radarr", "prowlarr", "navidrome", "feishin", "trilium", "vaultwarden",
              "yamtrack", "yamtrack-redis", "uptime-kuma", "calibre-web", "homelab-stack-audiobookshelf-1",
              "cloudflared-jellyfin", "trilium-saver", "digest", "stack-info", "docker-proxy", "ml-relay"]
CMD = {"jellyfin": "/jellyfin/jellyfin", "immich_server": "immich", "immich_machine_learning": "python3 -m immich_ml",
       "immich_postgres": "postgres", "immich_redis": "valkey-server", "komga": "java -Dspring.profiles.include=docker",
       "mylar3": "python3 /app/mylar3/Mylar.py", "qbittorrent": "/app/qbittorrent-nox --webui-port=8081",
       "sonarr": "/app/sonarr/bin/Sonarr -nobrowser", "radarr": "/app/radarr/bin/Radarr -nobrowser",
       "prowlarr": "/app/prowlarr/bin/Prowlarr -nobrowser", "navidrome": "/app/navidrome", "feishin": "nginx: master",
       "trilium": "node /usr/src/app/main.cjs", "vaultwarden": "/vaultwarden", "yamtrack": "gunicorn config.wsgi",
       "yamtrack-redis": "redis-server", "uptime-kuma": "node server/server.js", "calibre-web": "python3 /app/calibre-web/cps.py",
       "homelab-stack-audiobookshelf-1": "node index.js", "cloudflared-jellyfin": "cloudflared tunnel run",
       "trilium-saver": "python3 /app/saver.py", "digest": "python3 /app/digest.py --daily", "stack-info": "python3 /app/stack.py",
       "docker-proxy": "haproxy -f /usr/local/etc/haproxy/haproxy.cfg", "ml-relay": "socat TCP-LISTEN:3003",
       "minicpm": "/app/llama-server -m /models/MiniCPM5-1B-Q8_0.gguf"}
HOST_PROCS = ["/usr/bin/dockerd", "/usr/sbin/tailscaled", "python3 /usr/local/lib/lanstats/collector",
              "/usr/lib/systemd/systemd-journald", "/usr/bin/containerd", "/usr/bin/cloudflared tunnel run", "sshd: dvpi"]


def _cid(name):
    return (name.encode().hex() * 8)[:64]


def _snapshot(r, extra=None):
    """fake lanstats snapshot + docker names + pid->container map"""
    names, owner, procs, pid = {}, {}, [], 100
    running = [c for c in CONTAINERS if r.random() > 0.08] + ["minicpm"]
    for c in running:
        status = f"Up {r.choice([2, 5, 9, 14, 30])} {r.choice(['hours', 'days'])}" + r.choice(["", "", " (healthy)"])
        names[_cid(c)] = (c, "running", status)
    for c in set(CONTAINERS) - set(running):
        names[_cid(c)] = (c, "exited", f"Exited (137) {r.choice([2, 3, 5])} weeks ago")
    for n, st, status in (extra or []):
        names[_cid(n)] = (n, st, status)
        if st == "running":
            running.append(n)
    busy = r.choice([0.1, 0.3, 1, 1, 2.5])  # idle Pi .. something really working (e.g. a transcode)
    for c in running:
        for _ in range(1 if c == "minicpm" else r.choice([1, 1, 2])):
            ram = 2100 * MB + r.randint(-60, 60) * MB if c == "minicpm" else int(r.lognormvariate(4.3, 1.0) * MB)
            cpu = r.uniform(0, 3) if c == "minicpm" else min(95.0, busy * r.choice([0, 0, 0.1, 0.4, 1.5, 3.2, 12.5, 48.0]) * r.random())
            procs.append([pid, "1000", 20, 0, ram * 3, ram, 0, "S", round(cpu, 1),
                          0, 0, 4, CMD.get(c, c)])
            owner[pid] = _cid(c)
            pid += r.randint(1, 50)
    for cmd in HOST_PROCS:
        procs.append([pid, "root", 20, 0, 0, int(r.uniform(8, 90) * MB), 0, "S", round(r.uniform(0, 4), 1), 0, 0, 2, cmd])
        owner[pid] = None
        pid += 7
    total = 8 * GB - 360 * MB
    used = sum(p[5] for p in procs) + r.randint(300, 900) * MB
    snap = {"mem": {"total": total, "used": min(used, total - 200 * MB), "available": max(total - used - r.randint(0, 400) * MB, 150 * MB),
                    "swap_total": 0, "swap_used": 0},
            "cpu": _cpu(r, procs), "load": [round(r.uniform(0.1, 3.5), 2) for _ in range(3)],
            "temp": round(r.uniform(42, 79), 1), "uptime": r.randint(600, 40 * 86400), "procs": procs}
    return snap, names, owner


def _cpu(r, procs):
    """lanstats layout: whole machine first, then 4 cores; consistent with the per-core process cpu%"""
    total = min(99.0, sum(p[8] for p in procs) / 4 + r.uniform(0, 8))
    split = lambda t: {"user": t * 0.8, "system": t * 0.2}
    return [split(total)] + [split(min(100.0, total * r.uniform(0.7, 1.3))) for _ in range(4)]


def _disks(r):
    out = []
    for label, total in (("SD card (system)", 116.7 * GB), ("USB drive /mnt/drive", 1.8 * 1024 * GB),
                         ("USB HDD /mnt/hdd", 931.5 * GB), ("media pool /mnt/data", 2.7 * 1024 * GB)):
        if "USB" in label and r.random() < 0.06:
            out.append(f"{label}: " + r.choice(["NOT MOUNTED", "ERROR Transport endpoint is not connected"]))
            continue
        used = total * r.uniform(0.3, 0.97)
        out.append(f"{label}: {stack.size(used)} used of {stack.size(total)} ({100 * used / total:.0f}%), {stack.size(total - used)} free")
    return ["Disks: " + "; ".join(out)]


def system_status(r):
    snap, names, owner = _snapshot(r)
    return {}, stack.system_status(snap, names, owner.get, disks=_disks(r)) + NUDGE


def containers(r, name="?"):
    extra = []
    if r.random() < 0.3:
        extra.append((r.choice(["jellyfin2", "photoprism", "pihole", "grafana"]), "running",
                      r.choice(["Up 3 hours (unhealthy)", "Restarting (1) 10 seconds ago"])))
    snap, names, owner = _snapshot(r, extra)
    if name == "?":
        name = r.choice([None, None, None, r.choice(CONTAINERS), r.choice(["jelly", "immich", "torrent", "kuma", "nextcloud"])])
    return ({"name": name} if name else {}), stack.containers(name, snap, names, owner.get) + NUDGE


def _ticks(minutes):
    return int(minutes * 60 * 10**7)


def media_activity(r):
    sessions = []
    for _ in range(r.choice([0, 0, 1, 1, 2, 3])):
        dev, client = r.choice(DEVICES)
        ep = r.random() < 0.6
        item = ({"Type": "Episode", "SeriesName": r.choice(SHOWS), "ParentIndexNumber": r.randint(1, 5),
                 "IndexNumber": r.randint(1, 12), "Name": r.choice(["Pilot", "The Return", "Low Tide", "Ghosts", "Endgame"]),
                 "RunTimeTicks": _ticks(r.choice([22, 24, 45, 52]))} if ep else
                {"Type": "Movie", "Name": r.choice(MOVIES), "ProductionYear": r.randint(1985, 2026), "RunTimeTicks": _ticks(r.randint(85, 170))})
        transcode = r.random() < 0.3
        sessions.append({"UserName": r.choice(USERS), "DeviceName": dev, "Client": client, "NowPlayingItem": item,
                         "PlayState": {"PositionTicks": int(item["RunTimeTicks"] * r.random()), "IsPaused": r.random() < 0.25,
                                       "PlayMethod": "Transcode" if transcode else "DirectPlay"},
                         **({"TranscodingInfo": {"TranscodeReasons": [r.choice(["AudioCodecNotSupported", "VideoCodecNotSupported",
                                                                                 "ContainerBitrateExceedsLimit"])]}} if transcode else {})})
    sessions += [{"UserName": r.choice(USERS)} for _ in range(r.choice([0, 1, 2]))]
    playing = [{"username": r.choice(USERS), "title": r.choice(SONGS), "artist": r.choice(ARTISTS),
                "playerName": r.choice(["Feishin", "Symfonium", "DSub", "Navidrome UI"])} for _ in range(r.choice([0, 0, 1]))]
    torrents = [{"name": f"{r.choice(SHOWS + MOVIES)}.{r.choice(['S01', 'S02', '2023', '1080p'])}.{r.choice(['WEB-DL', 'BluRay'])}.x265",
                 "state": r.choice(["downloading", "downloading", "stalledDL"]), "progress": r.random(),
                 "size": int(r.uniform(0.7, 30) * GB), "dlspeed": int(r.uniform(0, 12) * MB), "eta": r.choice([300, 1800, 7200, 30000, 8640000])}
                for _ in range(r.choice([0, 0, 1, 2, 3]))]
    torrents += [{"name": f"{r.choice(SHOWS + MOVIES)}.{r.choice(['S01', 'S02', 'S03', '2019', '2024', '1080p', '2160p'])}."
                          f"{r.choice(['WEB-DL', 'BluRay', 'WEBRip'])}.{r.choice(['x265', 'x264', 'HEVC'])}",
                  "state": r.choice(["stalledUP", "stalledUP", "uploading"]), "progress": 1, "size": int(r.uniform(0.7, 40) * GB),
                  "dlspeed": 0, "eta": 8640000, "ratio": round(r.uniform(0.05, 4.5), 2),
                  "upspeed": r.choice([0, 0, int(r.uniform(10, 900) * 1024)])} for _ in range(r.randint(0, 6))]
    parts = [stack.jellyfin_sessions(sessions), stack.navidrome_playing({"nowPlaying": {"entry": playing}}),
             stack.qbit_torrents(torrents)]
    if r.random() < 0.05:
        parts[r.randrange(3)] = r.choice(["Jellyfin", "Navidrome", "qBittorrent"]) + ": not available (URLError: timed out)"
    return {}, "\n".join(parts) + NUDGE


def _streams(r, w):
    subs = r.sample(LANGS, r.choice([0, 0, 1, 2, 4]))
    return ([{"Type": "Video", "Width": w, "Height": w * 9 // 16, "Codec": r.choice(["h264", "hevc", "av1"]),
              "VideoRange": "HDR" if w >= 3840 and r.random() < 0.5 else "SDR"}]
            + [{"Type": "Audio", "Language": l} for l in r.sample(LANGS[:3], r.choice([1, 1, 2]))]
            + [{"Type": "Subtitle", "Language": l, "IsExternal": r.random() < 0.3} for l in subs])


def _movie(r, title):
    w = r.choice([1280, 1920, 1920, 3840])
    return {"Type": "Movie", "Name": title, "ProductionYear": r.randint(1975, 2026), "RunTimeTicks": _ticks(r.randint(80, 180)),
            "Genres": r.sample(["Drama", "Thriller", "Comedy", "Sci-Fi", "Animation", "Horror", "Adventure"], 2),
            "MediaSources": [{"Size": int(r.uniform(0.8, 25) * GB)}], "MediaStreams": _streams(r, w)}


def _episodes(r):
    eps, w = [], r.choice([1280, 1920, 1920, 3840])
    base, odd = _streams(r, w), _streams(r, r.choice([1280, 1920]))  # real shows are mostly uniform
    for s in range(1, r.choice([1, 1, 2, 3, 5]) + 1):
        for n in range(1, r.choice([6, 8, 10, 12, 13, 24]) + 1):
            if r.random() < 0.04:
                eps.append({"ParentIndexNumber": s, "IndexNumber": n, "LocationType": "Virtual"})
                continue
            eps.append({"ParentIndexNumber": s, "IndexNumber": n, "RunTimeTicks": _ticks(r.choice([22, 24, 42, 48, 55]) + r.uniform(-2, 2)),
                        "MediaStreams": base if r.random() > 0.08 else odd})
    return eps


def media_library(r, title="?", kind=None):
    """kind: totals | none | show | movie (random if not given); title forces the searched title"""
    mode = {"totals": 0, "none": 0.18, "show": 0.3, "movie": 0.9}.get(kind, r.random())
    if mode < 0.15:
        latest = [{"Type": "Episode", "SeriesName": r.choice(SHOWS), "ParentIndexNumber": 1, "IndexNumber": i, "Name": "Ep"}
                  for i in range(r.randint(0, 6))] + [{"Type": "Movie", "Name": m, "ProductionYear": r.randint(1990, 2026)}
                                                      for m in r.sample(MOVIES, 3)]
        r.shuffle(latest)
        return {}, (f"Jellyfin library: {r.randint(40, 900)} movies, {r.randint(5, 120)} shows, {r.randint(200, 9000)} episodes\n"
                    "Recently added: " + "; ".join(stack.recent(latest))) + NUDGE
    if mode < 0.22:
        q = title if title not in ("?", None) else r.choice(["Harbour Light", "Starfield Kids", "The Morning Crew", "zzz"])
        return {"title": q}, f"Nothing in the Jellyfin library matches \"{q}\"." + NUDGE
    is_show = kind == "show" if kind else r.random() < 0.55
    forced = title not in ("?", None)
    title = title if forced else r.choice(SHOWS if is_show else MOVIES)
    out = [stack.series_text({"Name": title, "ProductionYear": r.randint(1995, 2026), "Genres": ["Drama", "Mystery"]}, _episodes(r))
           if is_show else stack.movie_text(_movie(r, title))]
    if r.random() < 0.2:  # a second, similar match
        out.append(stack.movie_text(_movie(r, title + r.choice([" II", ": Reloaded", " (Director's Cut)"]))))
    query = title if forced else r.choice([title, title.lower(), title.split()[-1], title.replace("The ", "")])
    return {"title": query}, "\n".join(out) + NUDGE


def _song(r, title=None):
    flac = r.random() < 0.6
    return {"title": title or r.choice(SONGS), "artist": r.choice(ARTISTS), "album": r.choice(["Night Drive", "Paper Planets",
            "Greatest Hits", "Lowlands", "Coastal", "Hearts on Fire", "Live at the Roxy"]), "year": r.randint(1965, 2026),
            "duration": r.randint(150, 420), "genre": r.choice(["Pop", "Rock", "Indie", "Electronic", "Jazz", "Hip-Hop", "Anime"]),
            "size": int(r.uniform(4, 90) * MB), "playCount": r.choice([0, 0, 1, 4, 17, 52]),
            **({"suffix": "flac", "bitDepth": r.choice([16, 16, 24]), "samplingRate": r.choice([44100, 48000, 96000])} if flac
               else {"suffix": r.choice(["mp3", "m4a", "opus"]), "bitRate": r.choice([128, 192, 256, 320])})}


def music_library(r, query="?", kind=None):
    """kind: totals | none | song | artist; query forces the searched name"""
    mode = {"totals": 0, "none": 0.15, "song": 0.5, "artist": 0.5}.get(kind, r.random())
    if mode < 0.12:
        return {}, (f"Navidrome music library: {r.randint(200, 20000)} songs, {r.randint(20, 900)} artists\n"
                    "Recently added albums: " + "; ".join(f"{a} by {r.choice(ARTISTS)}" for a in r.sample(
                        ["Night Drive", "Paper Planets", "Lowlands", "Coastal", "Afterglow", "Static Bloom"], 4))) + NUDGE
    if mode < 0.2:
        q = query if query not in ("?", None) else r.choice(["Dancing Queen", "lofi beats", "zzz"])
        return {"query": q}, f"Nothing in the Navidrome music library matches \"{q}\"." + NUDGE
    q = query if query not in ("?", None) else r.choice(ARTISTS if kind == "artist" else SONGS if kind == "song" else SONGS + ARTISTS)
    res = {"song": [_song(r, q if q in SONGS and i == 0 else None) for i in range(r.choice([1, 1, 2, 3, 5]))]}
    if q in ARTISTS:
        res["artist"] = [{"name": q, "albumCount": r.randint(1, 9)}]
        for s in res["song"]:
            s["artist"] = q
    if r.random() < 0.3:
        res["album"] = [{"name": res["song"][0]["album"], "artist": res["song"][0]["artist"], "year": res["song"][0]["year"],
                         "songCount": r.randint(1, 14), "duration": r.randint(1200, 3600)}]
    return {"query": q if query not in ("?", None) else r.choice([q, q.lower()])}, stack.music_text({"searchResult3": res}, q) + NUDGE


MONITORS = ["Jellyfin", "Navidrome", "Trilium", "Sonarr", "Radarr", "Prowlarr", "qBittorrent", "Komga", "Mylar3", "Yamtrack",
            "Audiobookshelf", "Calibre-Web", "Vaultwarden", "Feishin", "Immich", "Immich ML", "MiniCPM", "lanstats"]


def service_health(r):
    down = r.sample(MONITORS, r.choice([0, 0, 0, 1, 1, 2, 3]))
    pending = r.choice(MONITORS) if r.random() < 0.1 else None
    metrics = "".join(f'monitor_status{{monitor_name="{m}",monitor_type="http"}} {0 if m in down else 2 if m == pending else 1}\n'
                      for m in MONITORS)
    bad = [f"{c} ({r.choice(['Up 2 hours (unhealthy)', 'Restarting (1) 5 seconds ago'])})" for c in r.sample(CONTAINERS, r.choice([0, 0, 0, 1]))]
    return {}, (stack.kuma_text(metrics) + "\nContainers: " + (", ".join(bad) if bad else "none unhealthy or restarting")) + NUDGE


def photo_library(r):
    jobs = {j: {"jobCounts": {"active": r.choice([0, 0, 0, 1, 2]), "waiting": r.choice([0, 0, 0, 12, 340])}}
            for j in ["thumbnailGeneration", "metadataExtraction", "smartSearch", "faceDetection", "videoConversion"]}
    users = [{"userName": u, "photos": r.randint(100, 9000), "videos": r.randint(0, 900)} for u in r.sample(USERS[:3], r.choice([1, 1, 2]))]
    stats = {"photos": sum(u["photos"] for u in users), "videos": sum(u["videos"] for u in users),
             "usage": int(r.uniform(2, 400) * GB), "usageByUser": users}
    return {}, stack.immich_text(stats, jobs) + NUDGE


ARTICLES = [("How we cut our p99 latency in half with request hedging", "Request hedging sends a second copy of a slow request..."),
            ("Postmortem: 47 minutes of DNS failures", "On Tuesday at 14:02 UTC a configuration push removed..."),
            ("A gentle introduction to state space models", "State space models (SSMs) process sequences with a recurrence..."),
            ("Why we moved off Kubernetes", "After three years we migrated our 40 services to plain VMs managed with..."),
            ("Speculative decoding explained", "A small draft model proposes several tokens which the large model verifies...")]


def _article(r):
    title, lede = r.choice(ARTICLES)
    url = f"https://{r.choice(['blog.example.dev', 'engineering.acme.io', 'notes.someone.net', 'tech.bigco.com'])}/posts/{r.randint(100, 999)}"
    body = lede + " " + " ".join(r.choice(["The team measured the effect over two weeks.", "The key insight was to bound the work per request.",
                                           "Results improved by 38% on the main benchmark.", "The approach has trade-offs in memory use.",
                                           "Rollback took nine minutes once the cause was clear.", "Costs fell by roughly a third."])
                                 for _ in range(r.randint(8, 25)))
    return url, f"{title}\n{body}"


def _paper(r):
    pid = f"{r.randint(2301, 2612)}.{r.randint(10000, 29999)}"
    title = r.choice(["Sparse Mixture of Recurrent Experts", "Looped Transformers Learn Algorithms", "Tiny Agents: Tool Use at 1B Scale",
                      "Diffusion Policies for Household Robots", "Scaling Laws for Retrieval-Augmented Models"])
    abstract = ("We propose " + title.lower() + ". " + " ".join(r.choice(["Our method outperforms strong baselines on four benchmarks.",
                "We train models from 125M to 7B parameters.", "Ablations show the gating mechanism is essential.",
                "Code and weights are released.", "Inference cost drops by 2.4x at equal quality."]) for _ in range(5)))
    return pid, (f"{title}\nAuthors: {', '.join(r.sample(['A. Chen', 'M. Rossi', 'K. Tanaka', 'P. Singh', 'L. Okafor', 'J. Müller'], 3))}\n"
                 f"Published: 20{pid[:2]}-{pid[2:4]}-{r.randint(10, 28)}\nhttps://arxiv.org/abs/{pid}\n\nAbstract: {abstract}")


def web_lookup(r):
    kind = r.random()
    if kind < 0.45:
        q = r.choice(["capital of Kazakhstan", "who invented the transistor", "Raspberry Pi 5", "tallest mountain in Africa",
                      "what is a mergerfs", "Treaty of Westphalia", "population of Japan", "Ada Lovelace"])
        hits = "\n\n".join(f"{t}\nhttps://en.wikipedia.org/wiki/{t.replace(' ', '_')}\n{t} is a topic with a three-sentence intro. "
                           f"It was established in {r.randint(1600, 2020)}. It is known for several notable facts."
                           for t in [q.title()] + r.sample(["History", "Geography", "Technology", "Science"], 3))
        return {"query": q}, hits + NUDGE
    if kind < 0.7:
        pid, text = _paper(r)
        return {"query": r.choice([f"https://arxiv.org/abs/{pid}", pid])}, text + NUDGE
    url, text = _article(r)
    return {"query": url}, text + NUDGE


def trilium_save(r):
    if r.random() < 0.4:
        pid, text = _paper(r)
        title = text.split("\n")[0]
        return {"url": f"https://arxiv.org/abs/{pid}"}, r.choice([
            f"Saved to Trilium in \"Papers\": \"{title}\" with {pid}.pdf attached.",
            f"Already in Trilium: \"{title}\", under \"Papers\" (nothing new saved).",
            f"\"{title}\" is in the Daily Feed; marked it Keep, so it moves into Knowledge Base (Blogs or Papers) within 5 minutes."])
    url, text = _article(r)
    title = text.split("\n")[0]
    return {"url": url}, r.choice([f"Saved to Trilium in \"Blogs\": \"{title}\".", f"Saved to Trilium in \"Blogs\": \"{title}\".",
                                   f"Already in Trilium: \"{title}\", under \"Blogs\" (nothing new saved).",
                                   "error: HTTP Error 403: Forbidden"])


FILES = ["Movies/Copper Sky (2019)/Copper Sky (2019).mkv", "Books/The Long Thaw.epub", "Music/Mira Sol/Coastal/01 Neon Rain.flac",
         "torrents/Comics/Iron Meridian 012.cbz", "Shows/Saltmarsh/Season 01/Saltmarsh S01E03.mkv", "README.txt", "notes/todo.txt",
         "audio/Books/Paper Tigers/Paper Tigers.m4b", "Comics/Neon Ronin/Neon Ronin v01.cbz", "Movies/Low Orbit (2024)/Low Orbit.mkv"]


def file_glob_search(r):
    pat = r.choice(["*.mkv", "*.epub", "*.flac", "*.cbz", "*.txt", "*Saltmarsh*", "*.m4b"])
    root = r.choice(["/mnt/data", "/data"])
    ext = pat.strip("*")
    hits = [f for f in FILES if ext in f] or []
    hits = hits + [f.replace("0", str(r.randint(1, 9))) for f in hits][: r.randint(0, 3)]
    return ({"path": root, "include": pat},
            ("\n".join(hits) + "\n" if hits else "") + f"\n---\nTotal matches: {len(hits)}\n")


def grep_search(r):
    word = r.choice(["milk", "password", "wifi", "TODO", "dentist", "invoice"])
    lines = [f"notes/todo.txt:{r.randint(1, 40)}:buy {word} and eggs", f"README.txt:{r.randint(1, 5)}:{word} goes here"][: r.choice([0, 1, 2])]
    return ({"path": "/data", "pattern": word, "ignore_case": True},
            ("\n".join(lines) + "\n" if lines else "") + f"\n---\nTotal matches: {len(lines)}\n")


def read_file(r):
    path = r.choice(["/data/README.txt", "/data/notes/todo.txt", "/data/notes/wifi-guests.txt"])
    body = {"/data/README.txt": "Drop files here for MiniCPM to list and read (read-only to the model).\n",
            "/data/notes/todo.txt": "- renew domain dvflix.uk before March\n- buy milk and eggs\n- back up trilium\n- call dentist\n",
            "/data/notes/wifi-guests.txt": "Guest network: piFi-guest\nAsk dv for the password.\n"}[path]
    return {"path": path}, body


GENERATORS = {"stack_system_status": system_status, "stack_containers": containers, "stack_media_activity": media_activity,
              "stack_media_library": media_library, "stack_music_library": music_library, "stack_service_health": service_health,
              "stack_photo_library": photo_library, "web_lookup": web_lookup,
              "trilium_save": trilium_save, "file_glob_search": file_glob_search, "grep_search": grep_search, "read_file": read_file}


def test():
    for name, gen in GENERATORS.items():
        for seed in range(40):
            args, out = gen(random.Random(seed))
            assert isinstance(args, dict) and isinstance(out, str) and len(out) > 20, (name, seed)
            if name == "stack_system_status":  # MiniCPM must only appear in the footer
                assert "minicpm" not in "".join(l for l in out.split("\n") if l.startswith("Top")).lower(), (seed, out)
    a, out = system_status(random.Random(1))
    assert "Top processes by RAM: 1." in out and "(MiniCPM itself:" in out, out
    print("ok")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        name = sys.argv[1] if len(sys.argv) > 1 else "stack_system_status"
        name = name if name in GENERATORS else "stack_" + name
        args, out = GENERATORS[name](random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0))
        print(args, "\n" + out)
