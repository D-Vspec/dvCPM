"""Held-out eval cases. Never put these (or close paraphrases) in the training data: train/gen.py filters them.

Each case:
  q       the user message
  tool    expected tool name, None (no tool), a list (all must be called, any order) or a tuple (any one of them)
  arg     regex the main argument must match (title / query / name / url / path / pattern), case-insensitive
  fx      kwargs for the fakes.py generator that makes the tool output (e.g. a forced title)
  expect  checks on the final answer. A regex is run on the tool output; the answer must contain one of its
          captured groups (numbers compared by value, text case-insensitively). "any:" prefix = any findall hit.
          "=text" = the answer must contain text. Checks whose regex doesn't match the output are skipped.
"""
import json

S, CT, MA, ML, MU, SH, PH = ("stack_system_status", "stack_containers", "stack_media_activity", "stack_media_library",
                             "stack_music_library", "stack_service_health", "stack_photo_library")
TOP_RAM = r"by RAM: 1\. (\S+)[^(]*\(([^)]+)\)"
TOP_CPU = r"by CPU: 1\. (\S+)[^(]*\(([^)]+)\)"

CASES = [
    # --- system_status
    {"q": "whats using the most ram right now? dont count yourself", "tool": (S, CT), "expect": [TOP_RAM]},
    {"q": "which process is hogging the cpu", "tool": S, "expect": [TOP_CPU]},
    {"q": "how hot is the pi running", "tool": S, "expect": [r"temperature (\d+)"]},
    {"q": "how much memory is free on the server?", "tool": S, "expect": [r"\(([\d.]+) [GM]B available"]},
    {"q": "is the cpu busy at the moment", "tool": S, "expect": [r"CPU: (\d+)% busy"]},
    {"q": "how long has the server been up", "tool": S, "expect": [r"Uptime: (\d+) d"]},
    {"q": "how much space is left on the media pool", "tool": S, "expect": [r"/mnt/data: [^;]*?([\d.]+) [GT]B free"]},
    {"q": "are both usb drives mounted?", "tool": S, "expect": []},
    {"q": "how much ram are you using yourself", "tool": S, "expect": [r"MiniCPM itself: ([\d.]+) GB"]},
    {"q": "server load?", "tool": S, "expect": [r"load ([\d.]+)"]},

    # --- containers
    {"q": "is jellyfin running?", "tool": CT, "arg": r"jelly", "fx": {"name": "jellyfin"}, "expect": [r"^jellyfin: (running|exited)"]},
    {"q": "which docker container uses the most memory", "tool": CT, "fx": {"name": None},
     "expect": [r"\n([\w-]+): Up"]},
    {"q": "how many containers are running", "tool": CT, "fx": {"name": None}, "expect": [r"^(\d+) containers running"]},
    {"q": "any unhealthy containers?", "tool": (CT, SH), "fx": {"name": None}, "expect": []},
    {"q": "how much ram is immich using", "tool": CT, "arg": r"immich", "fx": {"name": "immich"},
     "expect": [r"immich_server: running, [^,]*, RAM ([\d.]+)"]},
    {"q": "is the qbittorrent container up", "tool": CT, "arg": r"qbit|torrent", "fx": {"name": "qbittorrent"}, "expect": []},
    {"q": "is vaultwarden still running", "tool": CT, "arg": r"vault", "fx": {"name": "vaultwarden"}, "expect": []},
    {"q": "list the containers by ram", "tool": CT, "fx": {"name": None}, "expect": [r"\n([\w-]+): Up"]},
    {"q": "when did sonarr last restart", "tool": CT, "arg": r"sonarr", "fx": {"name": "sonarr"}, "expect": [r"Up (\d+)"]},

    # --- media_activity
    {"q": "how many jellyfin sessions are active", "tool": MA, "expect": [r"Jellyfin: (\d+) playing"]},
    {"q": "is anyone watching something right now", "tool": MA, "expect": [r"- (\w+) (?:watching|paused)"]},
    {"q": "whats downloading", "tool": MA, "expect": [r"qBittorrent: (\d+) downloading"]},
    {"q": "how long until my downloads finish", "tool": MA, "expect": [r"ETA ([\d]+ (?:min|h))"]},
    {"q": "is anything transcoding on jellyfin", "tool": MA, "expect": []},
    {"q": "is anyone listening to music on navidrome", "tool": MA, "expect": [r"Navidrome: (?:\w+ listening to \"([^\"]+)\"|(nobody) listening)"]},
    {"q": "what's playing on the living room tv", "tool": MA, "expect": []},
    {"q": "how many torrents are seeding", "tool": MA, "expect": [r"(\d+) seeding"]},
    {"q": "who's using jellyfin", "tool": MA, "expect": [r"- (\w+) (?:watching|paused)"]},

    # --- media_library
    {"q": "how many episodes of Saltmarsh do I have", "tool": ML, "arg": r"saltmarsh", "fx": {"title": "Saltmarsh", "kind": "show"},
     "expect": [r"(\d+) episodes in"]},
    {"q": "how many seasons of neon ronin are there", "tool": ML, "arg": r"neon ronin", "fx": {"title": "Neon Ronin", "kind": "show"},
     "expect": [r"in (\d+) seasons?"]},
    {"q": "is copper sky in 4k?", "tool": ML, "arg": r"copper sky", "fx": {"title": "Copper Sky", "kind": "movie"},
     "expect": [r"Video: (\S+)"]},
    {"q": "does The Quiet Ward have english subtitles", "tool": ML, "arg": r"quiet ward", "fx": {"title": "The Quiet Ward", "kind": "show"}, "expect": []},
    {"q": "how long is midnight tram", "tool": ML, "arg": r"midnight tram", "fx": {"title": "Midnight Tram", "kind": "movie"},
     "expect": [r"\), (\d+ h \d+ min|\d+ min)"]},
    {"q": "what resolution is Harbor Lights", "tool": ML, "arg": r"harbor lights", "fx": {"title": "Harbor Lights", "kind": "show"},
     "expect": [r"Video: (\d+p|4K)"]},
    {"q": "how many movies are in my jellyfin library", "tool": ML, "fx": {"kind": "totals"}, "expect": [r"library: (\d+) movies"]},
    {"q": "what was added to jellyfin recently", "tool": ML, "fx": {"kind": "totals"}, "expect": [r"Recently added: ([^;(]+)"]},
    {"q": "do I have Starfield Kids", "tool": (ML, MU), "arg": r"starfield", "fx": {"title": "Starfield Kids", "kind": "none"}, "expect": []},
    {"q": "what audio languages does Kitsune Express have", "tool": ML, "arg": r"kitsune", "fx": {"title": "Kitsune Express", "kind": "show"},
     "expect": [r"Audio: (\w+)"]},
    {"q": "how big is the file for stormglass", "tool": ML, "arg": r"stormglass", "fx": {"title": "Stormglass", "kind": "movie"},
     "expect": [r"file ([\d.]+) GB"]},
    {"q": "total runtime of orbital kitchen?", "tool": ML, "arg": r"orbital", "fx": {"title": "Orbital Kitchen", "kind": "show"},
     "expect": [r"total (\d+) h"]},

    # --- music_library
    {"q": "is Neon Rain lossless?", "tool": MU, "arg": r"neon rain", "fx": {"query": "Neon Rain", "kind": "song"},
     "expect": [r"Song: \"Neon Rain\"[^\n]*?(lossless|lossy)"]},
    {"q": "find the song Paper Moon", "tool": MU, "arg": r"paper moon", "fx": {"query": "Paper Moon", "kind": "song"},
     "expect": [r"Song: \"Paper Moon\" by ([^\n]+?) on"]},
    {"q": "what album is Slow Burn on", "tool": MU, "arg": r"slow burn", "fx": {"query": "Slow Burn", "kind": "song"},
     "expect": [r"Song: \"Slow Burn\" by [^\n]+? on ([^\n(]+?) \("]},
    {"q": "how many albums by Mira Sol do i have", "tool": MU, "arg": r"mira sol", "fx": {"query": "Mira Sol", "kind": "artist"},
     "expect": [r"Mira Sol \((\d+) albums"]},
    {"q": "what bitrate is Wildfire", "tool": MU, "arg": r"wildfire", "fx": {"query": "Wildfire", "kind": "song"},
     "expect": [r"Song: \"Wildfire\"[^\n]*?(\d+ kbps|\d+-bit)"]},
    {"q": "how many songs are in navidrome", "tool": MU, "fx": {"kind": "totals"}, "expect": [r"library: (\d+) songs"]},
    {"q": "do i have any Cobalt Youth songs", "tool": MU, "arg": r"cobalt", "fx": {"query": "Cobalt Youth", "kind": "artist"}, "expect": []},
    {"q": "is satellite heart flac or mp3", "tool": MU, "arg": r"satellite", "fx": {"query": "Satellite Heart", "kind": "song"},
     "expect": [r"Song: \"Satellite Heart\"[^\n]*?, (FLAC|MP3|M4A|OPUS)"]},
    {"q": "do i have dancing queen", "tool": MU, "arg": r"dancing queen", "fx": {"query": "Dancing Queen", "kind": "none"}, "expect": []},
    {"q": "new music added recently?", "tool": MU, "fx": {"kind": "totals"}, "expect": [r"albums: ([^;]+?) by"]},

    # --- service_health
    {"q": "is anything down?", "tool": SH, "expect": [r"(\d+) of \d+ monitors up", r"any:(\w[\w ]*) is DOWN"]},
    {"q": "are all my services up", "tool": SH, "expect": [r"(\d+) of \d+ monitors up"]},
    {"q": "is vaultwarden working", "tool": SH, "expect": []},
    {"q": "any outages?", "tool": SH, "expect": [r"(\d+) of \d+ monitors up"]},
    {"q": "check uptime kuma for me", "tool": SH, "expect": [r"(\d+) of \d+ monitors up"]},
    {"q": "is the homelab healthy", "tool": (SH, CT), "expect": []},
    {"q": "which services are offline", "tool": SH, "expect": [r"any:(\w[\w ]*) is DOWN"]},
    {"q": "is immich up?", "tool": (SH, CT), "expect": []},

    # --- photo_library
    {"q": "how many photos are in immich", "tool": PH, "expect": [r"Immich: (\d+) photos"]},
    {"q": "how much space do my photos take", "tool": PH, "expect": [r"videos, ([\d.]+) GB"]},
    {"q": "is immich still processing anything", "tool": PH, "expect": []},
    {"q": "how many videos have i backed up", "tool": PH, "expect": [r"(\d+) videos"]},
    {"q": "is face detection done in immich", "tool": PH, "expect": []},
    {"q": "photo library stats", "tool": PH, "expect": [r"Immich: (\d+) photos"]},
    {"q": "is immich generating thumbnails right now", "tool": PH, "expect": []},
    {"q": "how many photos does mom have in immich", "tool": PH, "expect": []},

    # --- web_lookup
    {"q": "who was the first ruler of Liechtenstein", "tool": "web_lookup", "arg": r"liechtenstein", "expect": []},
    {"q": "look up the population of Japan", "tool": "web_lookup", "arg": r"japan", "expect": []},
    {"q": "search for the history of the Treaty of Westphalia", "tool": "web_lookup", "arg": r"westphalia", "expect": []},
    {"q": "what is mergerfs? look it up", "tool": "web_lookup", "arg": r"mergerfs", "expect": []},
    {"q": "find info on Ada Lovelace", "tool": "web_lookup", "arg": r"lovelace", "expect": []},
    {"q": "what does https://engineering.acme.io/posts/412 say", "tool": "web_lookup", "arg": r"acme\.io/posts/412", "expect": []},
    {"q": "read this paper 2405.21060", "tool": "web_lookup", "arg": r"2405\.21060", "expect": []},
    {"q": "look up who invented the transistor", "tool": "web_lookup", "arg": r"transistor", "expect": []},

    # --- links / summaries (web_lookup since web_summarize was merged into it)
    {"q": "summarize https://blog.example.dev/posts/233", "tool": "web_lookup", "arg": r"example\.dev/posts/233", "expect": []},
    {"q": "tldr of https://arxiv.org/abs/2311.12424", "tool": "web_lookup", "arg": r"2311\.12424", "expect": []},
    {"q": "can you summarise this for me https://tech.bigco.com/posts/771", "tool": "web_lookup", "arg": r"bigco\.com/posts/771", "expect": []},
    {"q": "explain this paper in simple words https://arxiv.org/abs/2502.13923", "tool": "web_lookup", "arg": r"2502\.13923", "expect": []},
    {"q": "give me the key points of https://notes.someone.net/posts/150", "tool": "web_lookup", "arg": r"someone\.net/posts/150", "expect": []},
    {"q": "summarize arxiv 2401.04088", "tool": "web_lookup", "arg": r"2401\.04088", "expect": []},
    {"q": "what's this blog post about? https://engineering.acme.io/posts/905", "tool": "web_lookup", "arg": r"acme\.io/posts/905", "expect": []},
    {"q": "short summary pls https://arxiv.org/pdf/2312.00752", "tool": "web_lookup", "arg": r"2312\.00752", "expect": []},

    # --- trilium_save
    {"q": "save this to trilium https://blog.example.dev/posts/518", "tool": "trilium_save", "arg": r"example\.dev/posts/518", "expect": []},
    {"q": "add https://arxiv.org/abs/2406.01234 to my notes", "tool": "trilium_save", "arg": r"2406\.01234", "expect": []},
    {"q": "clip this blog into trilium https://tech.bigco.com/posts/302", "tool": "trilium_save", "arg": r"bigco\.com/posts/302", "expect": []},
    {"q": "keep this paper for later 2409.11111", "tool": "trilium_save", "arg": r"2409\.11111", "expect": []},
    {"q": "put https://notes.someone.net/posts/777 in my knowledge base", "tool": "trilium_save", "arg": r"someone\.net/posts/777", "expect": []},
    {"q": "save arxiv.org/abs/2501.00042", "tool": "trilium_save", "arg": r"2501\.00042", "expect": []},
    {"q": "store this in trilium: https://engineering.acme.io/posts/640", "tool": "trilium_save", "arg": r"acme\.io/posts/640", "expect": []},
    {"q": "bookmark this to my notes https://blog.example.dev/posts/909", "tool": "trilium_save", "arg": r"example\.dev/posts/909", "expect": []},

    # --- file tools
    {"q": "find all the epub files on the media drive", "tool": "file_glob_search", "arg": r"epub", "expect": []},
    {"q": "list the mkv files in /mnt/data", "tool": "file_glob_search", "arg": r"mkv", "expect": []},
    {"q": "do I have any m4b audiobooks in /mnt/data", "tool": "file_glob_search", "arg": r"m4b", "expect": []},
    {"q": "what files are in /data", "tool": "file_glob_search", "arg": r".", "expect": []},
    {"q": "search my notes in /data for the word dentist", "tool": "grep_search", "arg": r"dentist", "expect": []},
    {"q": "grep /data for wifi", "tool": "grep_search", "arg": r"wifi", "expect": []},
    {"q": "which file in /data mentions invoice", "tool": "grep_search", "arg": r"invoice", "expect": []},
    {"q": "read /data/notes/todo.txt", "tool": "read_file", "arg": r"todo\.txt", "expect": ["=milk"]},
    {"q": "show me what's in /data/README.txt", "tool": "read_file", "arg": r"README\.txt", "expect": []},
    {"q": "open the file /data/notes/wifi-guests.txt", "tool": "read_file", "arg": r"wifi-guests", "expect": ["=piFi-guest"]},

    # --- no tool (the user's rule: factual questions always get looked up, so these are small talk,
    #     writing, arithmetic and questions about the assistant)
    {"q": "hi!", "tool": None, "expect": []},
    {"q": "thanks, that's all", "tool": None, "expect": []},
    {"q": "who are you?", "tool": None, "expect": []},
    {"q": "explain what a docker container is in two sentences", "tool": "web_lookup", "arg": r"docker|container", "expect": []},
    {"q": "what's the difference between RAM and storage", "tool": "web_lookup", "arg": r"ram|memory|storage", "expect": []},
    {"q": "what does FLAC stand for", "tool": "web_lookup", "arg": r"flac", "expect": []},
    {"q": "is 1080p better than 720p", "tool": "web_lookup", "arg": r"1080p|720p|resolution", "expect": []},
    {"q": "how do I restart a docker container from the command line", "tool": "web_lookup", "arg": r"docker", "expect": []},
    {"q": "what is a LoRA in machine learning", "tool": "web_lookup", "arg": r"lora|low-rank", "expect": []},
    {"q": "ok cool", "tool": None, "expect": []},

    # --- two tools
    {"q": "is anything down, and what's using the most ram?", "tool": [SH, S], "expect": [TOP_RAM]},
    {"q": "whats playing right now and how hot is the pi", "tool": [MA, S], "expect": [r"temperature (\d+)"]},
    {"q": "how many photos are in immich and how many movies in jellyfin", "tool": [PH, ML], "fx": {"kind": "totals"},
     "expect": [r"Immich: (\d+) photos", r"library: (\d+) movies"]},
    {"q": "is jellyfin up and is anyone watching", "tool": [MA], "expect": [r"Jellyfin: (\d+) playing"]},

]


def turn(q, tool, args, output, answer):
    """a finished earlier exchange, for follow-up cases"""
    call = {"id": "c0", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}
    return [{"role": "user", "content": q}, {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c0", "content": output}, {"role": "assistant", "content": answer}]


QB = turn("are there any ongoing downloads in qbittorrent?", MA, {},
          "Jellyfin: nobody watching\nNavidrome: nobody listening\nqBittorrent: 0 downloading, 3 seeding", 
          "No downloads going right now. qBittorrent has 0 downloading and 3 seeding.")
SHOWS = turn("how many shows in jellyfin", ML, {}, "Jellyfin library: 162 movies, 48 shows, 2766 episodes\nRecently added: x",
             "You have 48 shows, along with 162 movies and 2766 episodes.")
RAM = turn("how much ram is free", S, {}, "RAM: 5.0 GB used of 7.7 GB (2.7 GB available), no swap", "About 2.7 GB is free.")
# follow-ups: the earlier reply never holds the answer, so a fresh tool call is needed (base/v1 invented names here)
CASES += [
    {"before": QB, "q": "which torrents are currently seeding", "tool": MA, "expect": [r"Seeding: ([^(;]+?) \("]},
    {"before": QB, "q": "and is anyone watching jellyfin?", "tool": MA, "expect": []},
    {"before": SHOWS, "q": "how many episodes of saltmarsh do i have", "tool": ML, "arg": r"saltmarsh",
     "fx": {"title": "Saltmarsh", "kind": "show"}, "expect": [r"(\d+) episodes in"]},
    {"before": SHOWS, "q": "what about music?", "tool": MU, "fx": {"kind": "totals"}, "expect": [r"library: (\d+) songs"]},
    {"before": RAM, "q": "which app is using the most?", "tool": (CT, S), "expect": []},
    {"before": RAM, "q": "is anything down?", "tool": SH, "expect": []},
]
