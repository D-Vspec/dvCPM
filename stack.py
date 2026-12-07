#!/usr/bin/env python3
"""stack-info sidecar: POST /tool {"name": ..., "args": {...}} -> plain-text facts about the homelab. Stdlib only.

Holds the service credentials (stack.env), so the MiniCPM container never sees them; the model can only
call the fixed read-only tools below. Sources:
  processes  /lanstats/system.json (the lanstats collector's htop-style snapshot, refreshed every few s)
  container  /proc/<pid>/cgroup (pid: host) -> docker id -> name via a read-only docker-socket-proxy
             (per-pid, because the Pi's memory cgroup is off and `docker stats` reports 0 B)
  disks      statvfs on read-only bind mounts under /disks
  services   Jellyfin, qBittorrent, Navidrome, Uptime Kuma, Immich APIs by container name
Self-check: python3 stack.py --test
"""
import hashlib, http.cookiejar, json, os, re, secrets, sys, threading, time, urllib.parse, urllib.request
from collections import Counter, defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

E = os.environ.get
LANSTATS = E("LANSTATS", "/lanstats/system.json")
DOCKER = E("DOCKER_API", "http://docker-proxy:2375")
JELLYFIN, QBIT, NAVIDROME = E("JELLYFIN_URL", "http://jellyfin:8096"), E("QBIT_URL", "http://qbittorrent:8081"), E("NAVIDROME_URL", "http://navidrome:4533")
KUMA, IMMICH = E("KUMA_URL", "http://uptime-kuma:3001"), E("IMMICH_URL", "http://immich_server:2283")
DISKS = {"SD card (system)": "/disks/root", "USB drive /mnt/drive": "/disks/drive",
         "USB HDD /mnt/hdd": "/disks/hdd", "media pool /mnt/data": "/disks/data"}
SELF = "minicpm"  # the model's own container: left out of rankings, reported in a footer


def fetch(url, headers=None, data=None, opener=None, timeout=8):
    req = urllib.request.Request(url, data, headers or {})
    with (opener.open if opener else urllib.request.urlopen)(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
        return json.loads(body) if "json" in (r.headers.get_content_type() or "") else body


def size(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB", "MB") else f"{n:.1f} {unit}"
        n /= 1024


def duration(seconds):
    m = round(seconds / 60)
    return f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"


def section(title, fn):
    """One source failing must not sink the whole answer."""
    try:
        return fn()
    except Exception as e:
        return f"{title}: not available ({type(e).__name__}: {str(e)[:80]})"


# ---- processes and containers ----------------------------------------------------------------

def docker_names():
    """{full id: (name, state, status)} for all containers"""
    return {c["Id"]: (c["Names"][0].lstrip("/"), c["State"], c["Status"])
            for c in fetch(f"{DOCKER}/containers/json?all=1")}


def container_of(pid, proc="/proc"):
    try:
        m = re.search(r"docker-([0-9a-f]{64})\.scope", open(f"{proc}/{pid}/cgroup").read())
        return m.group(1) if m else None
    except OSError:
        return None


def short_cmd(cmd):
    """'/usr/bin/python3 /app/digest.py --daily' -> 'python3 digest.py'"""
    parts = [p.rsplit("/", 1)[-1] for p in cmd.split()[:2] if not p.startswith("-")]
    return " ".join(parts)[:40] or cmd[:40]


def processes(snapshot, names, owner=container_of):
    """lanstats rows (pid user pri ni virt res shr state cpu% mem% time threads cmd) -> dicts with container"""
    out = []
    for r in snapshot["procs"]:
        cid = owner(r[0])
        out.append({"pid": r[0], "res": r[5], "cpu": r[8], "cmd": r[12],
                    "container": names[cid][0] if cid in names else ("host" if cid is None else cid[:12])})
    return out


def load_snapshot():
    return json.load(open(LANSTATS))["system"]


# The tool runs right after MiniCPM used every core to write the tool call, so "now" always looks busy.
# Keep 2 min of lanstats snapshots (written every 2 s) and report the Pi as it was before MiniCPM started.
HISTORY = deque(maxlen=60)  # (time, snapshot, MiniCPM cpu% summed over its processes)


def watch():
    names, named_at = {}, 0.0
    while True:
        try:
            if time.time() - named_at > 60:
                names, named_at = section_names(), time.time()
            snap = load_snapshot()
            HISTORY.append((time.time(), snap, sum(p["cpu"] for p in processes(snap, names) if p["container"] == SELF)))
        except Exception:
            pass  # lanstats restarting: just a gap in the history
        time.sleep(2)


def quiet_snapshot(history=HISTORY, idle=20.0):
    """-> (snapshot, note): the newest one where MiniCPM was idle; the latest with a note if it has been busy throughout"""
    for _, snap, cpu in reversed(history):
        if cpu < idle:
            return snap, ""
    if history:
        return history[-1][1], "(MiniCPM has been busy for 2+ minutes, so CPU, load and temperature include it)"
    return load_snapshot(), ""  # --call / just started


def system_status(snap=None, names=None, owner=container_of, disks=None):
    note = ""
    if snap is None:
        snap, note = quiet_snapshot()
    names = names if names is not None else section_names()
    m = snap["mem"]
    up = snap["uptime"]
    procs = processes(snap, names, owner)
    mine = [p for p in procs if p["container"] == SELF]
    rest = [p for p in procs if p["container"] != SELF]
    lines = [f"RAM: {size(m['used'])} used of {size(m['total'])} ({size(m['available'])} available)"
             + (f", swap {size(m['swap_used'])} of {size(m['swap_total'])}" if m["swap_total"] else ", no swap"),
             f"CPU: {snap['cpu'][0]['user'] + snap['cpu'][0]['system']:.0f}% busy, load {' '.join(f'{x:.2f}' for x in snap['load'])}"
             + (f", temperature {snap['temp']:.0f} °C" if snap.get("temp") else ""),
             f"Uptime: {int(up // 86400)} d {int(up % 86400 // 3600)} h"]
    lines += disk_lines() if disks is None else disks
    label = lambda p: f"{short_cmd(p['cmd'])} ({p['container']})"
    lines.append("Top processes by RAM: " + "; ".join(f"{i}. {label(p)} {size(p['res'])}"
                 for i, p in enumerate(sorted(rest, key=lambda p: -p["res"])[:5], 1)))
    lines.append("Top processes by CPU: " + "; ".join(f"{i}. {label(p)} {p['cpu']:.1f}%"
                 for i, p in enumerate(sorted(rest, key=lambda p: -p["cpu"])[:5], 1)))
    if mine:
        lines.append(f"(MiniCPM itself: {size(sum(p['res'] for p in mine))} RAM, not listed above)")
    if note:
        lines.append(note)
    return "\n".join(lines)


def section_names():
    try:
        return docker_names()
    except Exception:
        return {}  # processes still listed, labelled by short container id


def disk_lines():
    out, root = [], None
    for label, path in DISKS.items():
        try:
            st = os.stat(path)
            if root is None:
                root = st.st_dev
            elif st.st_dev == root:  # the bind mount shows the SD card: the drive isn't mounted
                out.append(f"{label}: NOT MOUNTED")
                continue
            v = os.statvfs(path)
            total, free = v.f_blocks * v.f_frsize, v.f_bavail * v.f_frsize
            out.append(f"{label}: {size(total - free)} used of {size(total)} ({100 * (total - free) / total:.0f}%), {size(free)} free")
        except OSError as e:
            out.append(f"{label}: ERROR {e.strerror}")  # e.g. a USB drive that dropped out
    return ["Disks: " + "; ".join(out)]


def containers(name=None, snap=None, names=None, owner=container_of):
    snap = snap or load_snapshot()
    names = names if names is not None else docker_names()
    use = defaultdict(lambda: [0, 0.0])
    for p in processes(snap, names, owner):
        use[p["container"]][0] += p["res"]
        use[p["container"]][1] += p["cpu"]
    rows = [(n, state, status, *use[n]) for n, state, status in names.values()]
    bad = lambda r: "unhealthy" in r[2] or r[1] in ("restarting", "dead")
    if name:
        q = name.lower().replace(" ", "")
        hits = [r for r in rows if q in r[0].lower().replace("_", "").replace("-", "")]
        if not hits:
            return f"No container matching '{name}'. Running: " + ", ".join(sorted(r[0] for r in rows if r[1] == "running"))
        return "\n".join(f"{n}: {state}, {status}, RAM {size(ram)}, CPU {cpu:.1f}%" for n, state, status, ram, cpu in hits)
    problems = [r for r in rows if bad(r)]
    stopped = [r for r in rows if r[1] in ("exited", "created")]  # docker lists newest first
    lines = [f"{sum(r[1] == 'running' for r in rows)} containers running"
             + (f"; PROBLEMS: {', '.join(f'{r[0]} ({r[2]})' for r in problems)}" if problems else "; none unhealthy")
             + (f"; {len(stopped)} stopped (e.g. {', '.join(r[0] for r in stopped[:5])})" if stopped else "")]
    lines += [f"{n}: {status}, RAM {size(ram)}, CPU {cpu:.1f}%" for n, state, status, ram, cpu
              in sorted(rows, key=lambda r: -r[3]) if state == "running" and n != SELF and not bad((n, state, status))]
    if SELF in use:
        lines.append(f"(MiniCPM itself: RAM {size(use[SELF][0])}, CPU {use[SELF][1]:.1f}%; not ranked above)")
    return "\n".join(lines)


# ---- media -----------------------------------------------------------------------------------

def jf(path):
    return fetch(JELLYFIN + path, {"Authorization": f'MediaBrowser Token="{E("JELLYFIN_API_KEY", "")}"'})


def item_name(i):
    if i.get("Type") == "Episode":
        return f"{i.get('SeriesName')} S{i.get('ParentIndexNumber', 0):02d}E{i.get('IndexNumber', 0):02d} \"{i.get('Name')}\""
    return f"{i.get('Name')}" + (f" ({i['ProductionYear']})" if i.get("ProductionYear") else "")


def jellyfin_sessions(sessions):
    playing = [s for s in sessions if s.get("NowPlayingItem")]
    lines = [f"Jellyfin: {len(playing)} playing" + (f", {len(sessions) - len(playing)} other devices connected and idle"
                                                    if len(sessions) > len(playing) else "")]
    for s in playing:
        i, ps = s["NowPlayingItem"], s.get("PlayState", {})
        pos, total = ps.get("PositionTicks", 0) / 1e7, i.get("RunTimeTicks", 0) / 1e7
        method = ps.get("PlayMethod", "")
        if method == "Transcode":
            reasons = ", ".join(s.get("TranscodingInfo", {}).get("TranscodeReasons", []))
            method = "transcoding" + (f" ({reasons})" if reasons else "")
        else:
            method = "direct play" if method == "DirectPlay" else method.lower()
        lines.append(f"- {s.get('UserName', '?')} {'paused' if ps.get('IsPaused') else 'watching'} {item_name(i)} "
                     f"on {s.get('DeviceName', '?')} ({s.get('Client', '?')}), {duration(pos)} of {duration(total)}, {method}")
    return "\n".join(lines)


def subsonic(method, **params):
    """Navidrome Subsonic API -> the inner "subsonic-response" dict; raises on an API error"""
    salt = secrets.token_hex(6)
    q = urllib.parse.urlencode({"u": E("NAVIDROME_USER", ""), "s": salt, "v": "1.16.1", "c": "minicpm", "f": "json",
                                "t": hashlib.md5((E("NAVIDROME_PASS", "") + salt).encode()).hexdigest(), **params})
    r = fetch(f"{NAVIDROME}/rest/{method}?{q}")["subsonic-response"]
    if r.get("status") == "failed":
        raise RuntimeError(r.get("error", {}).get("message", "request failed"))
    return r


def navidrome_playing(r):
    entries = r.get("nowPlaying", {}).get("entry", [])
    if not entries:
        return "Navidrome: nobody listening"
    return "Navidrome: " + "; ".join(f"{e.get('username')} listening to \"{e.get('title')}\" by {e.get('artist')} "
                                     f"on {e.get('playerName', '?')}" for e in entries)


LOSSLESS = {"flac", "alac", "wav", "aif", "aiff", "ape", "wv", "dsf", "dff"}


def audio_quality(song):
    """'FLAC lossless, 24-bit/96 kHz' or 'MP3 320 kbps'"""
    fmt = (song.get("suffix") or "?").lower()
    if fmt in LOSSLESS or (fmt == "m4a" and "alac" in (song.get("contentType") or "")):
        detail = "/".join(x for x in (f"{song['bitDepth']}-bit" if song.get("bitDepth") else "",
                                      f"{song['samplingRate'] / 1000:g} kHz" if song.get("samplingRate") else "") if x)
        return f"{fmt.upper()} lossless" + (f", {detail}" if detail else "")
    return f"{fmt.upper()} {song.get('bitRate', '?')} kbps (lossy)"


def song_text(x):
    return (f"\"{x.get('title')}\" by {x.get('artist')} on {x.get('album')}" + (f" ({x['year']})" if x.get("year") else "")
            + f", {duration(x.get('duration', 0)) if x.get('duration', 0) >= 60 else str(x.get('duration', 0)) + ' s'}"
            + f", {audio_quality(x)}" + (f", {size(x['size'])}" if x.get("size") else "")
            + (f", genre {x['genre']}" if x.get("genre") else "") + (f", played {x['playCount']} times" if x.get("playCount") else ""))


def music_text(r, query):
    res = r.get("searchResult3", {})
    songs, albums, artists = res.get("song", []), res.get("album", []), res.get("artist", [])
    if not (songs or albums or artists):
        return f"Nothing in the Navidrome music library matches \"{query}\"."
    lines = []
    if artists:
        lines.append("Artists: " + "; ".join(f"{a.get('name')} ({a.get('albumCount', 0)} albums)" for a in artists))
    if albums:
        lines.append("Albums: " + "; ".join(f"{a.get('name')} by {a.get('artist')}" + (f" ({a['year']})" if a.get("year") else "")
                                            + f", {a.get('songCount', 0)} song{'s' * (a.get('songCount', 0) != 1)}, {duration(a.get('duration', 0))}" for a in albums))
    lines += [f"Song: {song_text(x)}" for x in songs]
    if len(songs) > 1:
        lossless = sum(audio_quality(x).split(" ")[1].startswith("lossless") for x in songs)
        lines.append(f"({lossless} of these {len(songs)} songs are lossless)")
    return "\n".join(lines)


def music_library(query=None):
    query = specific(query)
    if query:
        return music_text(subsonic("search3", query=query, songCount=5, albumCount=3, artistCount=3), query)
    scan = subsonic("getScanStatus").get("scanStatus", {})
    artists = sum(len(i.get("artist", [])) for i in subsonic("getArtists").get("artists", {}).get("index", []))
    new = subsonic("getAlbumList2", type="newest", size=8).get("albumList2", {}).get("album", [])
    return (f"Navidrome music library: {scan.get('count', '?')} songs, {artists} artists\n"
            "Recently added albums: " + "; ".join(f"{a.get('name')} by {a.get('artist')}" for a in new))


RELEASE_JUNK = re.compile(r"[\s.\-_]*(\[|\(|\b(\d{3,4}p|4K|UHD|WEB(-?DL|Rip)?|Blu-?Ray|BDRip|HDTV|DVDRip|x26[45]|H\.?26[45]|"
                          r"HEVC|AVC|AAC|DDP?5\.1|REPACK|PROPER|10bit|HDR)\b).*$", re.I)


def torrent_title(name):
    """'[Erai-raws] Dragon Ball Super - 07 (REPACK) [1080p' -> 'Dragon Ball Super - 07': release junk confuses the 1B model"""
    n = RELEASE_JUNK.sub("", re.sub(r"^(\[[^\]]*\]\s*)+", "", name))
    n = re.sub(r"(?<=\w)[._](?=\w)", " ", n).strip(" -._")
    return (n or name)[:60]


def qbit_torrents(torrents):
    down = [t for t in torrents if t["state"] in ("downloading", "stalledDL", "metaDL", "forcedDL", "queuedDL")]
    seed = [t for t in torrents if t["state"] in ("uploading", "stalledUP", "forcedUP")]
    lines = [f"qBittorrent: {len(down)} downloading, {len(seed)} seeding"]
    for t in sorted(down, key=lambda t: -t["progress"]):
        eta = "unknown" if t["eta"] >= 8640000 else duration(t["eta"])
        lines.append(f"- {torrent_title(t['name'])}: {100 * t['progress']:.0f}% of {size(t['size'])}, "
                     f"{size(t['dlspeed'])}/s, ETA {eta}" + (" (stalled)" if t["state"] == "stalledDL" else ""))
    if seed:  # names too, or the model invents them for "which torrents are seeding"
        lines.append("Seeding:")
        lines += [f"- {torrent_title(t['name'])} ({size(t['size'])}, ratio {t.get('ratio', 0):.2f})"
                  for t in sorted(seed, key=lambda t: -t.get("upspeed", 0))[:10]]
        if len(seed) > 10:
            lines.append(f"- and {len(seed) - 10} more")
    return "\n".join(lines)


def qbit_query():
    o = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    login = urllib.parse.urlencode({"username": E("QBIT_USER", ""), "password": E("QBIT_PASS", "")}).encode()
    if fetch(f"{QBIT}/api/v2/auth/login", {"Referer": QBIT}, login, o).strip() not in ("Ok.", ""):  # newer: 204 + empty
        raise RuntimeError("login refused")
    return fetch(f"{QBIT}/api/v2/torrents/info", opener=o)


def media_activity():
    return "\n".join([section("Jellyfin", lambda: jellyfin_sessions(jf("/Sessions?activeWithinSeconds=960"))),
                      section("Navidrome", lambda: navidrome_playing(subsonic("getNowPlaying"))),
                      section("qBittorrent", lambda: qbit_torrents(qbit_query()))])


def resolution(v):
    w, h = v.get("Width", 0), v.get("Height", 0)
    for name, minw, minh in (("4K", 3200, 1500), ("1440p", 2200, 1300), ("1080p", 1700, 900), ("720p", 1100, 600)):
        if w >= minw or h >= minh:
            return name
    return f"{h}p" if h else "unknown"


def streams(item):
    """-> (resolution, hdr, codec, audio langs, subtitle langs with (ext) marker)"""
    ss = item.get("MediaStreams") or []
    v = next((s for s in ss if s.get("Type") == "Video"), {})
    lang = lambda s: s.get("Language") if s.get("Language") not in (None, "", "und") else "unknown"
    subs = sorted({lang(s) + (" (external)" if s.get("IsExternal") else "") for s in ss if s.get("Type") == "Subtitle"})
    return (resolution(v) if v else "no video", v.get("VideoRange", "SDR") not in ("SDR", "Unknown", None),
            (v.get("Codec") or "?").upper(), sorted({lang(s) for s in ss if s.get("Type") == "Audio"}), subs)


def movie_text(i):
    res, hdr, codec, audio, subs = streams(i)
    src = (i.get("MediaSources") or [{}])[0]
    return (f"Movie: {item_name(i)}, {duration(i.get('RunTimeTicks', 0) / 1e7)}"
            + (f", {', '.join(i['Genres'][:3])}" if i.get("Genres") else "")
            + f"\n  Video: {res}{' HDR' if hdr else ''} {codec}" + (f", file {size(src['Size'])}" if src.get("Size") else "")
            + f"\n  Audio: {', '.join(audio) or 'none'}\n  Subtitles: {', '.join(subs) or 'none'}")


def series_text(s, episodes):
    real = [e for e in episodes if e.get("LocationType") != "Virtual"]
    missing = len(episodes) - len(real)
    per = Counter(e.get("ParentIndexNumber", 0) for e in real)
    run = [e["RunTimeTicks"] / 1e7 for e in real if e.get("RunTimeTicks")]
    lines = [f"Series: {item_name(s)}" + (f", {', '.join(s['Genres'][:3])}" if s.get("Genres") else ""),
             f"  {len(real)} episodes in {len(per)} season{'s' * (len(per) != 1)} ("
             + ", ".join(f"S{k}: {v}" for k, v in sorted(per.items())) + ")"
             + (f"; {missing} episodes missing from the library" if missing else "")]
    if run:
        lines.append(f"  Episode length about {duration(sum(run) / len(run))}, total {duration(sum(run))}")
    if real:
        info = [streams(e) for e in real]
        count = lambda vals: ", ".join(f"{k} ({n}/{len(real)})" if n < len(real) else k for k, n in Counter(vals).most_common())
        lines.append(f"  Video: {count(r[0] + (' HDR' if r[1] else '') + ' ' + r[2] for r in info)}")
        lines.append(f"  Audio: {per_lang([r[3] for r in info])}")
        lines.append(f"  Subtitles: {per_lang([r[4] for r in info])}")
    return "\n".join(lines)


def per_lang(sets):
    """[[eng, jpn], [eng]] -> 'eng, jpn (1/2)': languages in every episode plain, others with a count"""
    n, c = len(sets), Counter(l for s in sets for l in s)
    out = [l if k == n else f"{l} ({k}/{n})" for l, k in sorted(c.items(), key=lambda x: (-x[1], x[0]))]
    empty = sum(not s for s in sets)
    return ", ".join(out + ([f"none in {empty}/{n}"] if empty and out else [])) or "none"


FIELDS = "MediaStreams,MediaSources,Genres,ProductionYear"


def recent(items):
    """newest first; episodes of one show collapse into 'Show (N new episodes)'"""
    groups = {}
    for i in items:
        key = i.get("SeriesName") if i.get("Type") == "Episode" else item_name(i)
        groups.setdefault(key, []).append(i)
    return [k if g[0].get("Type") != "Episode" else
            (f"{k} ({len(g)} new episodes)" if len(g) > 1 else item_name(g[0])) for k, g in groups.items()][:10]


# "how many shows in jellyfin" -> the 1B model passes title="Jellyfin": treat non-titles as a totals request
GENERIC = re.compile(r"(my |the |all |whole |entire )*(jellyfin|navidrome|plex|library|libraries|media|movies?|films?|shows?|"
                     r"tv|series|episodes?|music|songs?|tracks?|albums?|artists?|everything|all|totals?)( library| server)?", re.I)


def specific(title):
    return None if not title or GENERIC.fullmatch(title.strip(" ?.!'\"")) else title


def media_library(title=None):
    title = specific(title)
    if not title:
        c = jf("/Items/Counts")
        latest = jf("/Items?" + urllib.parse.urlencode({"SortBy": "DateCreated", "SortOrder": "Descending", "Recursive": "true",
                                                         "IncludeItemTypes": "Movie,Episode", "Limit": 30}))["Items"]
        return (f"Jellyfin library: {c.get('MovieCount', 0)} movies, {c.get('SeriesCount', 0)} shows, {c.get('EpisodeCount', 0)} episodes\n"
                "Recently added: " + "; ".join(recent(latest)))
    hits = jf("/Items?" + urllib.parse.urlencode({"searchTerm": title, "Recursive": "true", "IncludeItemTypes": "Movie,Series",
                                                   "Limit": 3, "Fields": FIELDS}))["Items"]
    if not hits:
        return f"Nothing in the Jellyfin library matches \"{title}\"."
    out = []
    for i in hits:
        if i["Type"] == "Series":
            eps = jf(f"/Shows/{i['Id']}/Episodes?Fields={FIELDS}")["Items"]
            out.append(series_text(i, eps))
        else:
            out.append(movie_text(i))
    return "\n".join(out)


# ---- health and photos -----------------------------------------------------------------------

KUMA_STATUS = {"0": "DOWN", "1": "up", "2": "pending", "3": "maintenance"}


def kuma_text(metrics):
    status = {}
    for m in re.finditer(r'^monitor_status\{([^}]*)\}\s+(\S+)', metrics, re.M):
        name = re.search(r'monitor_name="([^"]*)"', m.group(1))
        status[name.group(1) if name else "?"] = KUMA_STATUS.get(m.group(2).split(".")[0], m.group(2))
    if not status:
        return "Uptime Kuma: no monitors"
    bad = {n: s for n, s in status.items() if s != "up"}
    return (f"Uptime Kuma: {len(status) - len(bad)} of {len(status)} monitors up"
            + ("; " + ", ".join(f"{n} is {s}" for n, s in sorted(bad.items())) if bad else ", nothing down"))


def kuma_query():
    import base64
    auth = base64.b64encode(f":{E('UPTIME_KUMA_API_KEY', '')}".encode()).decode()
    return fetch(f"{KUMA}/metrics", {"Authorization": f"Basic {auth}"})


def service_health():
    def docker_problems():
        bad = [f"{n} ({st})" for n, state, st in docker_names().values()
               if "unhealthy" in st or "Restarting" in st or state in ("dead", "restarting")]
        return "Containers: " + (", ".join(bad) if bad else "none unhealthy or restarting")
    return "\n".join([section("Uptime Kuma", lambda: kuma_text(kuma_query())), section("Docker", docker_problems)])


def immich(path):
    return fetch(IMMICH + path, {"x-api-key": E("IMMICH_API_KEY", ""), "Accept": "application/json"})


def immich_text(stats, jobs):
    lines = [f"Immich: {stats.get('photos', 0)} photos, {stats.get('videos', 0)} videos, {size(stats.get('usage', 0))} used"]
    users = stats.get("usageByUser") or []
    if len(users) > 1:
        lines.append("By user: " + "; ".join(f"{u.get('userName')}: {u.get('photos', 0)} photos, {u.get('videos', 0)} videos"
                                              for u in users))
    busy = []
    for name, j in (jobs or {}).items():
        c = j.get("jobCounts") or j.get("statistics") or {}
        if c.get("active") or c.get("waiting"):
            busy.append(f"{name} ({c.get('active', 0)} running, {c.get('waiting', 0)} waiting)")
    lines.append("Jobs: " + (", ".join(busy) if busy else "idle"))
    return "\n".join(lines)


def photo_library():
    def jobs():
        for path in ("/api/jobs", "/api/queues"):  # renamed across Immich versions
            try:
                return immich(path)
            except urllib.error.HTTPError:
                continue
        return {}
    return section("Immich", lambda: immich_text(immich("/api/server/statistics"), jobs()))


TOOLS = {"system_status": lambda a: system_status(),
         "containers": lambda a: containers(a.get("name") or None),
         "media_activity": lambda a: media_activity(),
         "music_library": lambda a: music_library(a.get("query") or a.get("title") or None),
         "media_library": lambda a: media_library(a.get("title") or a.get("query") or None),
         "service_health": lambda a: service_health(),
         "photo_library": lambda a: photo_library()}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path != "/tool" or body.get("name") not in TOOLS:
                raise ValueError(f"unknown tool {body.get('name')}")
            code, out = 200, TOOLS[body["name"]](body.get("args") or {})
        except Exception as e:
            code, out = 400, f"error: {e}"
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{self.command} {self.path} {args[1] if len(args) > 1 else ''}\n")


def test():
    assert specific("Jellyfin") is None and specific("my movies") is None and specific("navidrome library") is None
    assert specific("Saltmarsh") == "Saltmarsh" and specific("The Office") == "The Office" and specific("") is None
    q = qbit_torrents([{"name": "A", "state": "stalledUP", "size": 2 ** 30, "ratio": 1.5, "upspeed": 0}])
    assert "1 seeding" in q and "Seeding:\n- A (1.0 GB, ratio 1.50)" in q, q
    h = deque([(1, "before", 3.0), (2, "busy1", 380.0), (3, "busy2", 350.0)])
    assert quiet_snapshot(h) == ("before", "")
    assert quiet_snapshot(deque([(1, "busy", 390.0)]))[1].startswith("(MiniCPM has been busy")
    names = {"a" * 64: ("komga", "running", "Up 3 days"), "b" * 64: ("minicpm", "running", "Up 2 hours"),
             "c" * 64: ("jellyfin", "running", "Up 3 days (unhealthy)")}
    own = {1: "a" * 64, 2: "b" * 64, 3: "c" * 64, 4: None}
    snap = {"mem": {"total": 8 << 30, "used": 5 << 30, "available": 3 << 30, "swap_total": 0, "swap_used": 0},
            "cpu": [{"user": 10.0, "system": 5.0}], "load": [0.5, 0.4, 0.3], "temp": 59.5, "uptime": 90000,
            "procs": [[1, "u", 0, 0, 0, 476 << 20, 0, "S", 1.0, 0, 0, 1, "java -jar komga.jar"],
                      [2, "u", 0, 0, 0, 2119 << 20, 0, "S", 50.0, 0, 0, 1, "/app/llama-server -m x"],
                      [3, "u", 0, 0, 0, 318 << 20, 0, "S", 2.5, 0, 0, 1, "/jellyfin/jellyfin"],
                      [4, "root", 0, 0, 0, 30 << 20, 0, "S", 0.1, 0, 0, 1, "/usr/bin/python3 /usr/local/lib/lanstats/collector"]]}
    s = system_status(snap, names, own.get, disks=[])
    assert "1. java (komga) 476 MB" in s and "llama" not in s.split("(MiniCPM")[0], s
    assert "(MiniCPM itself: 2.1 GB RAM, not listed" in s and "python3 collector (host)" in s, s
    c = containers(snap=snap, names=names, owner=own.get)
    assert c.splitlines()[0] == "3 containers running; PROBLEMS: jellyfin (Up 3 days (unhealthy))", c
    assert c.splitlines()[1].startswith("komga:") and "MiniCPM itself: RAM 2.1 GB" in c, c
    assert containers("Jelly Fin", snap, names, own.get).startswith("jellyfin: running"), containers("Jelly Fin", snap, names, own.get)
    assert container_of(os.getpid()) is None or len(container_of(os.getpid())) == 64

    sess = [{"UserName": "dv", "DeviceName": "TV", "Client": "Android TV",
             "NowPlayingItem": {"Type": "Episode", "SeriesName": "Show", "ParentIndexNumber": 1, "IndexNumber": 2,
                                "Name": "Pilot", "RunTimeTicks": 2700 * 10**7},
             "PlayState": {"PositionTicks": 600 * 10**7, "IsPaused": False, "PlayMethod": "Transcode"},
             "TranscodingInfo": {"TranscodeReasons": ["AudioCodecNotSupported"]}}, {"UserName": "x"}]
    j = jellyfin_sessions(sess)
    assert j == ("Jellyfin: 1 playing, 1 other devices connected and idle\n- dv watching Show S01E02 \"Pilot\" on TV "
                 "(Android TV), 10 min of 45 min, transcoding (AudioCodecNotSupported)"), j

    ep = lambda s, n, subs, w=1920: {"ParentIndexNumber": s, "IndexNumber": n, "RunTimeTicks": 2640 * 10**7,
                                     "MediaStreams": [{"Type": "Video", "Width": w, "Height": w * 9 // 16, "Codec": "hevc"},
                                                      {"Type": "Audio", "Language": "eng"}]
                                     + [{"Type": "Subtitle", "Language": l} for l in subs]}
    eps = [ep(1, 1, ["eng"]), ep(1, 2, ["eng"]), ep(2, 1, [], 1280), {"ParentIndexNumber": 2, "IndexNumber": 2, "LocationType": "Virtual"}]
    t = series_text({"Name": "Show", "ProductionYear": 2020, "Genres": ["Drama"]}, eps)
    assert "3 episodes in 2 seasons (S1: 2, S2: 1); 1 episodes missing" in t and "total 2 h 12 min" in t, t
    assert "Video: 1080p HEVC (2/3), 720p HEVC (1/3)" in t and "Subtitles: eng (2/3), none in 1/3" in t, t
    mv = movie_text({"Name": "Film", "ProductionYear": 1999, "RunTimeTicks": 8160 * 10**7, "MediaSources": [{"Size": 4 << 30}],
                     "MediaStreams": [{"Type": "Video", "Width": 3840, "Height": 1600, "Codec": "hevc", "VideoRange": "HDR"},
                                      {"Type": "Audio", "Language": "eng"}, {"Type": "Subtitle", "Language": "spa", "IsExternal": True}]})
    assert mv == "Movie: Film (1999), 2 h 16 min\n  Video: 4K HDR HEVC, file 4.0 GB\n  Audio: eng\n  Subtitles: spa (external)", mv

    q = qbit_torrents([{"name": "A", "state": "downloading", "progress": 0.5, "size": 2 << 30, "dlspeed": 3 << 20, "eta": 700},
                       {"name": "B", "state": "stalledUP", "progress": 1, "size": 1, "dlspeed": 0, "eta": 8640000}])
    assert q == "qBittorrent: 1 downloading, 1 seeding\n- A: 50% of 2.0 GB, 3 MB/s, ETA 12 min\nSeeding:\n- B (1 B, ratio 0.00)", q
    for raw, want in (("[Erai-raws] Dragon Ball Super: Beerus - 07 (REPACK) [1080p C", "Dragon Ball Super: Beerus - 07"),
                      ("Hells Kitchen US S25E10 1080p WEB H264-HOTDOGWATER", "Hells Kitchen US S25E10"),
                      ("Abbott Elementary S06E07 1080p WEB H264-CAKES", "Abbott Elementary S06E07"),
                      ("The.Quiet.Ward.2160p.BluRay.HEVC", "The Quiet Ward"), ("Ember Valley.S02.BluRay.x265", "Ember Valley S02")):
        assert torrent_title(raw) == want, (raw, torrent_title(raw))
    assert navidrome_playing({"status": "ok"}) == "Navidrome: nobody listening"
    k = kuma_text('# HELP\nmonitor_status{monitor_name="Jellyfin",monitor_type="http"} 1\n'
                  'monitor_status{monitor_name="Vault",monitor_type="http"} 0\n')
    assert k == "Uptime Kuma: 1 of 2 monitors up; Vault is DOWN", k
    im = immich_text({"photos": 10, "videos": 2, "usage": 3 << 30},
                     {"thumbnailGeneration": {"jobCounts": {"active": 1, "waiting": 4}}, "smartSearch": {"jobCounts": {}}})
    assert im == "Immich: 10 photos, 2 videos, 3.0 GB used\nJobs: thumbnailGeneration (1 running, 4 waiting)", im
    ep2 = lambda n: {"Type": "Episode", "SeriesName": "Show", "ParentIndexNumber": 1, "IndexNumber": n, "Name": "E"}
    assert recent([ep2(3), {"Type": "Movie", "Name": "Film"}, ep2(2)]) == ["Show (2 new episodes)", "Film"]
    fl = {"title": "Song", "artist": "Band", "album": "LP", "year": 1977, "duration": 245, "suffix": "flac",
          "bitDepth": 24, "samplingRate": 96000, "size": 60 << 20}
    mp = {"title": "Song", "artist": "Band", "album": "Best Of", "duration": 240, "suffix": "mp3", "bitRate": 320}
    m = music_text({"searchResult3": {"song": [fl, mp], "album": [{"name": "LP", "artist": "Band", "year": 1977, "songCount": 9, "duration": 2400}]}}, "song")
    assert m == ('Albums: LP by Band (1977), 9 songs, 40 min\nSong: "Song" by Band on LP (1977), 4 min, FLAC lossless, 24-bit/96 kHz, 60 MB\n'
                 'Song: "Song" by Band on Best Of, 4 min, MP3 320 kbps (lossy)\n(1 of these 2 songs are lossless)'), m
    assert music_text({}, "zz") == 'Nothing in the Navidrome music library matches "zz".'
    assert section("X", lambda: 1 / 0).startswith("X: not available (ZeroDivisionError")
    print("ok")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
        sys.exit()
    if "--call" in sys.argv:  # debugging: python3 stack.py --call media_library '{"title": "x"}'
        i = sys.argv.index("--call")
        print(TOOLS[sys.argv[i + 1]](json.loads(sys.argv[i + 2]) if len(sys.argv) > i + 2 else {}))
        sys.exit()
    threading.Thread(target=watch, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
