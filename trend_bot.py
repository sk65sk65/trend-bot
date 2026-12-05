"""チャンネルの月間流行語大賞を発表する Discord ボット。

毎月1回だけ動き、先月の発言を読んで集計し、同じチャンネルに発表して終わる。

環境変数
  DISCORD_TOKEN  ボットのトークン（必須）
  TARGET_MONTH   集計する月 YYYY-MM（省略すると先月）
  DRY_RUN        1 にすると投稿せず、発表内容を画面に出すだけ
"""

import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from janome.tokenizer import Tokenizer

JST = timezone(timedelta(hours=9))
API = "https://discord.com/api/v10"
DISCORD_EPOCH_MS = 1420070400000
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
HISTORY_PATH = BASE_DIR / "history.json"


# ---------------------------------------------------------------- 設定・履歴

def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.setdefault("top_n", 10)
    cfg.setdefault("compare_months", 3)
    cfg.setdefault("min_users", 2)
    cfg.setdefault("min_length", 2)
    cfg.setdefault("stopwords", [])
    return cfg


def load_history():
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_history(history):
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


# ---------------------------------------------------------------- 月の計算

def month_key(dt):
    return f"{dt.year:04d}-{dt.month:02d}"


def month_start(key):
    y, m = map(int, key.split("-"))
    return datetime(y, m, 1, tzinfo=JST)


def shift_month(key, delta):
    y, m = map(int, key.split("-"))
    total = y * 12 + (m - 1) + delta
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def default_target_month():
    return shift_month(month_key(datetime.now(JST)), -1)


def to_snowflake(dt):
    ms = int(dt.timestamp() * 1000)
    return str((ms - DISCORD_EPOCH_MS) << 22)


# ---------------------------------------------------------------- Discord API

class Discord:
    def __init__(self, token):
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": f"Bot {token}",
            "User-Agent": "DiscordBot (trend-bot, 1.0)",
        })

    def _request(self, method, path, **kw):
        for _ in range(10):
            r = self.s.request(method, API + path, timeout=30, **kw)
            if r.status_code == 429:
                wait = float(r.json().get("retry_after", 1))
                time.sleep(wait + 0.2)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Discord API エラー {r.status_code}: {r.text}")
            return r.json()
        raise RuntimeError("Discord API の回数制限が解除されませんでした")

    def fetch_messages(self, channel_id, start, end):
        """start 以上 end 未満の発言を、新しい順に全部取る。"""
        before = to_snowflake(end)
        out = []
        while True:
            batch = self._request(
                "GET", f"/channels/{channel_id}/messages",
                params={"limit": 100, "before": before},
            )
            if not batch:
                break
            done = False
            for msg in batch:
                ts = datetime.fromisoformat(msg["timestamp"])
                if ts < start:
                    done = True
                    break
                out.append(msg)
            if done:
                break
            before = batch[-1]["id"]
        return out

    def post_embed(self, channel_id, embed):
        return self._request(
            "POST", f"/channels/{channel_id}/messages",
            json={"embeds": [embed], "allowed_mentions": {"parse": []}},
        )


# ---------------------------------------------------------------- 言葉の取り出し

RE_CODEBLOCK = re.compile(r"```.*?```", re.S)
RE_INLINE_CODE = re.compile(r"`[^`]*`")
RE_URL = re.compile(r"https?://\S+")
RE_MENTION = re.compile(r"<(?:@[!&]?|#)\d+>|<a?:\w+:\d+>|<t:\d+(?::\w)?>")
RE_ONLY_DIGITS_SYMBOLS = re.compile(r"^[\d\W_]+$")

# 複合語の部品として使える名詞の種類
NOUN_PARTS = {"一般", "固有名詞", "サ変接続", "形容動詞語幹", "ナイ形容詞語幹"}
MAX_COMPOUND_TOKENS = 4
MAX_WORD_LENGTH = 20
LONGER_WORD_RATIO = 0.7  # 長い言葉を優先する目安（短い言葉を使った人の7割以上）


def clean_text(text):
    text = RE_CODEBLOCK.sub(" ", text)
    text = RE_INLINE_CODE.sub(" ", text)
    text = RE_URL.sub(" ", text)
    text = RE_MENTION.sub(" ", text)
    return unicodedata.normalize("NFKC", text)


class WordExtractor:
    def __init__(self, cfg):
        self.t = Tokenizer()
        self.min_len = cfg["min_length"]
        self.stop = {unicodedata.normalize("NFKC", w).lower() for w in cfg["stopwords"]}

    def _ok(self, w):
        if len(w) < self.min_len or len(w) > MAX_WORD_LENGTH:
            return False
        if RE_ONLY_DIGITS_SYMBOLS.match(w):
            return False
        if len(set(w)) == 1:  # 「www」「ーーー」など
            return False
        return w.lower() not in self.stop

    def words(self, text):
        """1つの発言に出てくる言葉（同じ発言で何回出ても1回）。{数える形: 書かれた形}"""
        found = set()
        for line in clean_text(text).splitlines():
            run = []  # 連続する名詞（複合語の候補）
            for tok in self.t.tokenize(line):
                pos = tok.part_of_speech.split(",")
                surf = tok.surface.strip()
                is_part = False
                if pos[0] == "名詞" and pos[1] in NOUN_PARTS:
                    is_part = True
                    if self._ok(surf):
                        found.add(surf)
                elif pos[0] == "名詞" and pos[1] == "接尾" and run:
                    is_part = True  # 「〜箱」「〜さん」のように前の名詞にくっつく
                elif pos[0] == "接頭詞" and pos[1] == "名詞接続":
                    self._flush(run, found)
                    run = [surf]
                    continue
                if is_part and surf:
                    run.append(surf)
                else:
                    self._flush(run, found)
                    run = []
            self._flush(run, found)
        # 英字は大文字・小文字を区別せずに数える（表示は最初に書かれた形）
        return {(w.lower() if w.isascii() else w): w for w in found}

    def _flush(self, run, found):
        if 2 <= len(run) <= MAX_COMPOUND_TOKENS:
            w = "".join(run)
            if self._ok(w):
                found.add(w)


# ---------------------------------------------------------------- 集計

def display_name(author):
    return author.get("global_name") or author.get("username") or "?"


def aggregate(messages, extractor):
    """月ごと・言葉ごとに、使った人と発言数を数える。最初に言った人も記録する。"""
    users = defaultdict(lambda: defaultdict(set))   # month -> word -> {user_id}
    counts = defaultdict(lambda: defaultdict(int))  # month -> word -> 発言数
    first = {}                                      # word -> (時刻, user_id, 名前)
    stats = defaultdict(lambda: {"messages": 0, "users": set()})
    skipped_empty = 0

    for msg in sorted(messages, key=lambda m: m["timestamp"]):
        author = msg.get("author", {})
        if author.get("bot") or msg.get("webhook_id"):
            continue
        if msg.get("type", 0) not in (0, 19):  # 通常の発言と返信だけ
            continue
        content = msg.get("content") or ""
        if not content.strip():
            skipped_empty += 1
            continue
        ts = datetime.fromisoformat(msg["timestamp"]).astimezone(JST)
        mk = month_key(ts)
        uid = author["id"]
        stats[mk]["messages"] += 1
        stats[mk]["users"].add(uid)
        for w, surface in extractor.words(content).items():
            users[mk][w].add(uid)
            counts[mk][w] += 1
            if w not in first:
                first[w] = (ts, uid, display_name(author), surface)
    return users, counts, first, stats, skipped_empty


def rank(target, users, counts, cfg):
    """先月より前と比べて、急に増えた言葉ほど上にする。"""
    base_months = [shift_month(target, -i) for i in range(1, cfg["compare_months"] + 1)]
    cur_users = users.get(target, {})
    scored = []
    for w, us in cur_users.items():
        u = len(us)
        if u < cfg["min_users"]:
            continue
        b = sum(len(users.get(m, {}).get(w, ())) for m in base_months) / len(base_months)
        score = u * math.log((u + 1) / (b + 1))
        if score <= 0:
            continue
        scored.append((score, u, counts[target][w], w))
    scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))

    by_word = {w: (score, u, c) for score, u, c, w in scored}
    picked = []
    for score, u, c, w in scored:
        # 「経験」より「経験値箱」のように、ほぼ同じ人が使っている長い言葉があればそちらにする
        longer = [
            (lw, v) for lw, v in by_word.items()
            if w in lw and lw != w and v[1] >= u * LONGER_WORD_RATIO
        ]
        if longer:
            w, (score, u, c) = max(longer, key=lambda x: (x[1][1], len(x[0])))
        # 「経験値箱」が選ばれていたら「経験値」は出さない（逆も同じ）
        if any(w in p["word"] or p["word"] in w for p in picked):
            continue
        picked.append({"word": w, "users": u, "count": c, "score": score})
        if len(picked) >= cfg["top_n"]:
            break
    return picked


# ---------------------------------------------------------------- 発表

def champion_streak(history, target, word):
    """大賞が何か月続けて同じ言葉か（今回を含む）。"""
    streak = 1
    m = shift_month(target, -1)
    while history.get(m) and history[m][0] == word:
        streak += 1
        m = shift_month(m, -1)
    return streak


def list_streak(history, target, word):
    """何か月続けてランクインしているか（今回を含む）。"""
    streak = 1
    m = shift_month(target, -1)
    while word in history.get(m, []):
        streak += 1
        m = shift_month(m, -1)
    return streak


RE_MARKDOWN = re.compile(r"([\\*_~`|>#\[\]()-])")


def escape_markdown(text):
    """名前に * や _ があっても、太字などにならないようにする。"""
    return RE_MARKDOWN.sub(r"\\\1", text)


def first_speaker_text(first, word):
    ts, _uid, name, _surface = first[word]
    return f"第一発言者 {escape_markdown(name)}（{ts.year}/{ts.month}/{ts.day}）"


def build_embed(target, ranking, first, stats, history):
    y, m = map(int, target.split("-"))
    title = f"🏆 {y}年{m}月 流行語大賞 🏆"
    st = stats.get(target, {"messages": 0, "users": set()})
    footer = {"text": f"集計対象：発言 {st['messages']}件・{len(st['users'])}人"}

    if not ranking:
        return {
            "title": title,
            "description": "今月は流行語が見つかりませんでした。",
            "color": 0xF1C40F,
            "footer": footer,
        }

    def shown(word):
        return first[word][3]

    top = ranking[0]
    lines = [f"**大賞 「{shown(top['word'])}」**"]
    note = f"{top['users']}人が{top['count']}回使用"
    cs = champion_streak(history, target, top["word"])
    if cs >= 2:
        note += f"　👑 {cs}連覇"
    lines.append(note)
    lines.append(first_speaker_text(first, top["word"]))

    if len(ranking) > 1:
        lines.append("")
        for i, r in enumerate(ranking[1:], start=2):
            line = f"**{i}位** 「{shown(r['word'])}」 {r['users']}人・{r['count']}回"
            ls = list_streak(history, target, r["word"])
            if ls >= 2:
                line += f"　🔁 {ls}か月連続"
            lines.append(line)
            lines.append(f"　{first_speaker_text(first, r['word'])}")

    return {
        "title": title,
        "description": "\n".join(lines),
        "color": 0xF1C40F,
        "footer": footer,
    }


def print_embed(embed):
    print("=" * 40)
    print(embed["title"])
    print("-" * 40)
    print(embed["description"])
    print("-" * 40)
    print(embed["footer"]["text"])
    print("=" * 40)


# ---------------------------------------------------------------- 本体

def run(messages, target, cfg, history):
    extractor = WordExtractor(cfg)
    users, counts, first, stats, skipped_empty = aggregate(messages, extractor)
    ranking = rank(target, users, counts, cfg)
    embed = build_embed(target, ranking, first, stats, history)
    return embed, ranking, skipped_empty, stats


def main():
    token = os.environ.get("DISCORD_TOKEN", "").strip()
    if not token:
        sys.exit("DISCORD_TOKEN が設定されていません")
    cfg = load_config()
    channel_id = str(cfg.get("channel_id", "")).strip()
    if not channel_id.isdigit():
        sys.exit("config.json の channel_id にチャンネルIDを書いてください")

    target = os.environ.get("TARGET_MONTH", "").strip() or default_target_month()
    if not re.fullmatch(r"\d{4}-\d{2}", target):
        sys.exit(f"TARGET_MONTH は YYYY-MM の形で指定してください（今の値：{target}）")
    dry_run = os.environ.get("DRY_RUN", "").strip() in ("1", "true", "True")

    start = month_start(shift_month(target, -cfg["compare_months"]))
    end = month_start(shift_month(target, 1))
    print(f"集計する月：{target}（比べる期間：{month_key(start)} から）")

    dc = Discord(token)
    messages = dc.fetch_messages(channel_id, start, end)
    print(f"読んだ発言：{len(messages)}件")

    history = load_history()
    embed, ranking, skipped_empty, stats = run(messages, target, cfg, history)

    counted = sum(s["messages"] for s in stats.values())
    if skipped_empty and counted == 0:
        sys.exit(
            "発言の中身が全部空でした。Developer Portal の Bot 設定で "
            "Message Content Intent が ON になっているか確認してください。"
        )

    print_embed(embed)
    if dry_run:
        print("DRY_RUN のため投稿しませんでした（履歴も保存していません）")
        return

    dc.post_embed(channel_id, embed)
    history[target] = [r["word"] for r in ranking]
    save_history(history)
    print("発表しました")


if __name__ == "__main__":
    main()
