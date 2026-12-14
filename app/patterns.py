"""Search rules ("beauty"): parsing, GPU packing, CPU scoring (mirror of derive.cu) and odds.

Addresses are matched on their *body*:
  ETH  - the 40 hex chars after "0x" (lowercase, or EIP-55 mixed case when case-sensitive)
  TRON - the 33 base58 chars after the fixed leading "T"
"""
import itertools
import math
import struct

from crypto_ref import B58

KIND = {"pattern": 1, "run": 2, "count": 3}
POS = {"start": 0, "end": 1, "any": 2, "both": 3}
# `ch` of a run / count rule: 0 = any one character (run only), a character code, or one of the classes.
# CLASS_SET: several wanted characters, in any order and mix ("8B" accepts 888BB88BBBB); `value` holds them.
CLASS_DIGIT, CLASS_LETTER, CLASS_SET = 1, 2, 3
BODY_LEN = {"eth": 40, "tron": 33}
HEX = "0123456789abcdef"
MAX_RULES = 8
LANGS = ("ru", "en")    # languages of the texts shown to the user: rule descriptions and error messages


class RuleError(ValueError):
    pass


def lang_of(value):
    """The language a request asks for, or the default one (Russian)."""
    return value if value in LANGS else LANGS[0]


def _t(lang, ru, en):
    return en if lang == "en" else ru


def _bad_char(c, network, lang):
    if lang == "en":
        return (f"character '{c}' cannot occur in {'a TRON' if network == 'tron' else 'an ETH'} address"
                + (" (base58 has no 0, O, I, l)" if network == "tron" else " (only 0-9, a-f)"))
    return (f"символ '{c}' невозможен в адресе {network.upper()}"
            + (" (base58 не содержит 0, O, I, l)" if network == "tron" else " (только 0-9, a-f)"))


def _alphabet(network, icase):
    if network == "eth":
        return HEX if icase else HEX + "ABCDEF"
    return "".join(sorted(set(c.lower() for c in B58))) if icase else B58


def _parse_chars(value, network, icase, lang="ru"):
    """The wanted characters of a run / count rule: distinct characters of the address alphabet in the
    order they were typed (spaces and commas between them are ignored)."""
    alpha = _alphabet(network, icase)
    out = []
    for c in (value.lower() if icase else value):
        if c in " ,;":
            continue
        if c not in alpha:
            raise RuleError(_bad_char(c, network, lang))
        if c not in out:
            out.append(c)
    if len(out) >= len(alpha):
        raise RuleError(_t(lang, "набор содержит все символы адреса — под него подходит любой адрес",
                           "the set contains every character of the address — any address would match"))
    return "".join(out)


def is_set(rule):
    """True for a run / count rule over several characters."""
    return rule["type"] != "pattern" and rule["ch"] == CLASS_SET


def parse_rule(spec: dict, network: str, lang: str = "ru") -> dict:
    """Validate a rule coming from the UI and normalise it. `lang` is the language of the error messages."""
    kind = spec.get("type", "pattern")
    pos = spec.get("position", "start")
    if kind not in KIND:
        raise RuleError(_t(lang, f"неизвестный тип правила: {kind}", f"unknown rule type: {kind}"))
    if pos not in POS:
        raise RuleError(_t(lang, f"неизвестная позиция: {pos}", f"unknown position: {pos}"))
    # ETH: lowercase hex unless exact EIP-55 case is asked for; TRON (base58) is case-sensitive by default
    icase = not spec.get("case_sensitive", network == "tron")
    value = str(spec.get("value", "")).strip()
    bl = BODY_LEN[network]
    # A pattern has no "better" match to wait for: every match is saved and the search goes on (the UI
    # offers the two modes for runs and counts only). Whatever mode a pattern rule comes with is ignored.
    rule = {"type": kind, "position": pos, "icase": icase, "value": value, "ch": 0,
            "mode": "collect" if kind == "pattern" else spec.get("mode") or "improve"}
    if rule["mode"] not in ("collect", "improve"):
        raise RuleError(_t(lang, "режим должен быть collect или improve", "mode must be collect or improve"))
    alpha = _alphabet(network, icase)

    if kind == "pattern":
        if network == "eth" and value.lower().startswith("0x") and pos == "start":
            value = value[2:]
        if network == "tron" and pos == "start" and value[:1] == "T" and len(value) > 1 and spec.get("strip_t", True):
            value = value[1:]
        if pos == "both":
            raise RuleError(_t(lang, "для паттерна позиция 'both' не поддерживается; используйте маску с '?'",
                               "position 'both' is not supported for a pattern; use a mask with '?'"))
        if not value:
            raise RuleError(_t(lang, "пустой паттерн", "empty pattern"))
        if len(value) > bl:
            raise RuleError(_t(lang, f"паттерн длиннее адреса ({bl} символов)",
                               f"the pattern is longer than the address ({bl} characters)"))
        norm = value.lower() if icase else value
        for c in norm:
            if c != "?" and c not in alpha:
                raise RuleError(_bad_char(c, network, lang))
        if norm.strip("?") == "":
            raise RuleError(_t(lang, "паттерн состоит только из '?'", "the pattern consists of '?' only"))
        rule["value"] = norm
        rule["len"] = len(norm)
        default_min = len(norm)
    elif kind == "run":
        # no characters = a run of any one character; one = of that character; several = of any mix of them
        chars = _parse_chars(value, network, icase, lang)
        rule["value"] = chars
        rule["ch"] = 0 if not chars else ord(chars) if len(chars) == 1 else CLASS_SET
        rule["len"] = 0
        default_min = 4
    else:  # count
        cls = spec.get("class", "char")
        if cls == "digits":
            rule["ch"], rule["value"] = CLASS_DIGIT, ""
        elif cls == "letters":
            rule["ch"], rule["value"] = CLASS_LETTER, ""
        else:
            chars = _parse_chars(value, network, icase, lang)
            if not chars:
                raise RuleError(_t(lang, "для подсчёта задайте символы или класс",
                                   "give the characters or a class to count"))
            rule["ch"], rule["value"] = (ord(chars) if len(chars) == 1 else CLASS_SET), chars
        rule["class"] = cls
        rule["len"] = 0
        if pos not in ("any",):
            rule["position"] = "any"
        default_min = 10 if network == "eth" else 4
    try:
        rule["min"] = max(1, min(bl, int(spec.get("min") or default_min)))
    except (TypeError, ValueError):
        raise RuleError(_t(lang, "min должен быть числом", "min must be a number"))
    if kind == "pattern":   # "anywhere" matches whole or not at all; at the start / end `min` characters may do
        rule["min"] = rule["len"] if pos == "any" else min(rule["min"], rule["len"])
    return rule


def describe(rule, network, lang="ru"):
    """The rule in words, in Russian or English: shown in the UI and saved with every found wallet."""
    value = rule["value"]
    if lang == "en":
        pos = {"start": "at the start", "end": "at the end", "any": "anywhere", "both": "at the start + end"}[rule["position"]]
        cs = "" if rule["icase"] else ", case-sensitive"
        if rule["type"] == "pattern":
            shown = ("T" if network == "tron" and rule["position"] == "start" else "") + value
            return f"pattern “{shown}” {pos}{cs}"
        if rule["type"] == "run":
            ch = (f"characters “{value}” in any order" if is_set(rule) else f"“{value}”" if value else "any character")
            return f"run of {ch} {pos}{cs}"
        cls = {"digits": "digits", "letters": "letters"}.get(rule.get("class"), f"characters “{value}”")
        return f"number of {cls}{cs}"
    pos = {"start": "в начале", "end": "в конце", "any": "где угодно", "both": "в начале + в конце"}[rule["position"]]
    cs = "" if rule["icase"] else ", с учётом регистра"
    if rule["type"] == "pattern":
        shown = ("T" if network == "tron" and rule["position"] == "start" else "") + value
        return f"паттерн «{shown}» {pos}{cs}"
    if rule["type"] == "run":
        ch = (f"символов «{value}» в любом порядке" if is_set(rule) else f"«{value}»" if value else "любого символа")
        return f"повтор {ch} {pos}{cs}"
    cls = {"digits": "цифр", "letters": "букв"}.get(rule.get("class"), f"символов «{value}»")
    return f"количество {cls}{cs}"


# What `describe` reads of a rule. Saved with every found wallet (`rule_def`), so that the rule that found it
# can be named in either language later, whatever language the search was started in.
_DEF_KEYS = ("type", "position", "icase", "value", "ch", "class")


def rule_def(rule):
    return {k: rule[k] for k in _DEF_KEYS if k in rule}


def record_for(rec, lang):
    """A found-wallet record as the UI gets it: its rule named in `lang`. Records saved before `rule_def`
    existed keep the text they were saved with."""
    d = rec.get("rule_def")
    if not d:
        return rec
    out = {k: v for k, v in rec.items() if k != "rule_def"}
    try:
        out["rule"] = describe(d, rec["network"], lang)
    except (KeyError, TypeError):
        pass
    return out


def need_checksum(rules, network):
    return network == "eth" and any(not r["icase"] for r in rules)


def _set_maps(chars):
    """Two 128-bit maps (bit = character code) of a character set: as given, and with every character
    folded by | 0x20 - what the GPU looks a character up in when it compares case-insensitively."""
    exact = sum(1 << ord(c) for c in chars)
    folded = sum(1 << code for code in {ord(c) | 0x20 for c in chars})
    return exact.to_bytes(16, "little") + folded.to_bytes(16, "little")


def pack(rule, thr):
    pat = rule["value"].encode() if rule["type"] == "pattern" else _set_maps(rule["value"]) if is_set(rule) else b""
    return struct.pack("<8I48s", KIND[rule["type"]], POS[rule["position"]], 1 if rule["icase"] else 0,
                       rule["len"], rule["ch"], thr, 0, 0, pat)

# ------------------------------------------------------------------ CPU scoring (mirror of score_rules)

def bodies(address, network):
    """(lowercase body, cased body) as compared by the GPU."""
    if network == "eth":
        cas = address[2:]
        return cas.lower(), cas
    cas = address[1:]
    return "".join(chr(ord(c) | 0x20) for c in cas), cas


def score(rule, address, network):
    """Returns (score, spans) where spans are [start, end) ranges in full-address coordinates."""
    low, cas = bodies(address, network)
    s = low if rule["icase"] else cas
    bl = len(s)
    off0 = 2 if network == "eth" else 1
    kind, pos = rule["type"], rule["position"]
    spans = []
    sc = 0
    if kind == "pattern":
        pat, n = rule["value"], rule["len"]
        if pos == "start":
            while sc < n and (pat[sc] == "?" or pat[sc] == s[sc]):
                sc += 1
            spans = [(0, sc)]
        elif pos == "end":
            while sc < n and (pat[n - 1 - sc] == "?" or pat[n - 1 - sc] == s[bl - 1 - sc]):
                sc += 1
            spans = [(bl - sc, bl)]
        else:
            for o in range(bl - n + 1):
                if all(p == "?" or p == s[o + k] for k, p in enumerate(pat)):
                    sc, spans = n, [(o, o + n)]
                    break
    elif kind == "run" and is_set(rule):
        members = set(rule["value"])       # any mix of these characters counts as one run
        if pos in ("start", "end", "both"):
            lead = trail = 0
            if pos != "end":
                while lead < bl and s[lead] in members:
                    lead += 1
            if pos != "start":
                while trail < bl and s[bl - 1 - trail] in members:
                    trail += 1
            sc, spans = min(bl, lead + trail), [(0, lead), (bl - trail, bl)]
        else:
            cur = 0
            for k, c in enumerate(s):
                cur = cur + 1 if c in members else 0
                if cur > sc:
                    sc, spans = cur, [(k + 1 - cur, k + 1)]
    elif kind == "run":
        ch = chr(rule["ch"]) if rule["ch"] else None
        if pos in ("start", "end", "both"):
            best, bspans = 0, []
            for c in ([ch] if ch else [s[0], s[-1]]):
                lead = trail = 0
                if pos != "end":
                    while lead < bl and s[lead] == c:
                        lead += 1
                if pos != "start":
                    while trail < bl and s[bl - 1 - trail] == c:
                        trail += 1
                v = min(bl, lead + trail)
                if v > best:
                    best, bspans = v, [(0, lead), (bl - trail, bl)]
            sc, spans = best, bspans
        else:
            cur, prev, start = 0, None, 0
            for k, c in enumerate(s):
                if ch and c != ch:
                    cur, prev = 0, None
                    continue
                if c == prev:
                    cur += 1
                else:
                    cur, start = 1, k
                prev = c
                if cur > sc:
                    sc, spans = cur, [(start, k + 1)]
    else:
        idx = []
        members = set(rule["value"])
        for k, c in enumerate(s):
            if rule["ch"] == CLASS_DIGIT:
                m = "0" <= c <= "9"
            elif rule["ch"] == CLASS_LETTER:
                m = c >= "A"
            else:
                m = c in members
            if m:
                idx.append(k)
        sc = len(idx)
        spans = [(k, k + 1) for k in idx]
    spans = [(a + off0, b + off0) for a, b in spans if b > a]
    return sc, spans

# ------------------------------------------------------------------ odds

_TRON_LO = 0x41 << 192
_TRON_HI = 0x42 << 192


def _char_prob(c, network, icase):
    """Probability that one (uniformly random) body position equals c under the rule's comparison."""
    if c == "?":
        return 1.0
    if network == "eth":
        if icase or c.isdigit():
            return 1 / 16
        return 1 / 32           # hex letter with a specific EIP-55 case
    if icase:
        return sum(1 for a in B58 if chr(ord(a) | 0x20) == c) / 58
    return 1 / 58


def _tron_prefix_prob(body_prefix, icase):
    """Exact probability that a TRON address starts with 'T' + body_prefix (no wildcards)."""
    variants = [""]
    for c in body_prefix:
        opts = [a for a in B58 if (chr(ord(a) | 0x20) == c if icase else a == c)]
        variants = [v + o for v in variants for o in opts]
        if len(variants) > 4096:
            return None
    total = 0
    for v in variants:
        digits = "T" + v
        p = 0
        for ch in digits:
            p = p * 58 + B58.index(ch)
        span = 58 ** (34 - len(digits))
        lo, hi = p * span, (p + 1) * span
        total += max(0, min(hi, _TRON_HI) - max(lo, _TRON_LO))
    return total / (_TRON_HI - _TRON_LO)


def _pattern_prob_start(pat, network, icase):
    if network == "tron":
        fixed = pat.split("?")[0]
        rest = pat[len(fixed):]
        p = _tron_prefix_prob(fixed, icase) if fixed else 1.0
        if p is None:
            # Too many case variants to enumerate. Preserve the nonuniform
            # leading digit, including prefixes that cannot occur at all.
            p = _tron_prefix_prob(fixed[:1], icase)
            p *= math.prod(_char_prob(c, network, icase) for c in fixed[1:])
        return p * math.prod(_char_prob(c, network, icase) for c in rest)
    return math.prod(_char_prob(c, network, icase) for c in pat)


def _binom_tail(n, p, k):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def probability(rule, network, sc=None):
    """Probability that a random address scores >= sc (default: the rule's min) for this rule."""
    sc = rule["min"] if sc is None else sc
    bl = BODY_LEN[network]
    if sc > bl:
        return 0.0
    kind, pos, icase = rule["type"], rule["position"], rule["icase"]
    if kind == "pattern":
        pat = rule["value"]
        if sc > len(pat):       # no address matches more characters than the pattern has
            return 0.0
        if pos == "start":
            return _pattern_prob_start(pat[:sc], network, icase)
        if pos == "end":
            return math.prod(_char_prob(c, network, icase) for c in pat[len(pat) - sc:])
        p = math.prod(_char_prob(c, network, icase) for c in pat)
        # 1 - p rounds to 1 for rare but valid patterns. A zero estimate
        # would cause the search controller to reject the rule.
        return 1.0 if p >= 1 else -math.expm1((bl - len(pat) + 1) * math.log1p(-p))
    if kind == "run" and is_set(rule):
        q = sum(_char_prob(c, network, icase) for c in rule["value"])    # one position is in the set
        if pos == "start":
            if network == "tron":   # the first character after 'T' is far from uniform
                return sum((_tron_prefix_prob(c, icase) or 0) for c in rule["value"]) * q ** (sc - 1)
            return q ** sc
        if pos == "end":
            return q ** sc
        if pos == "both":
            return min(1.0, q ** sc * (1 + sc * (1 - q)))
        return min(1.0, q ** sc * (1 + (bl - sc) * (1 - q)))
    if kind == "run":
        alpha = _alphabet(network, icase)
        chars = [rule["value"]] if rule["value"] else list(alpha)
        if pos == "start":
            if network == "tron":
                return sum(_pattern_prob_start(c * sc, network, icase) for c in chars)
            return sum(_char_prob(c, network, icase) ** sc for c in chars)
        total = 0.0
        for c in chars:
            q = _char_prob(c, network, icase)
            if pos == "end":
                total += q ** sc
            elif pos == "both":
                total += q ** sc * (1 + sc * (1 - q))
            else:
                total += min(1.0, q ** sc * (1 + (bl - sc) * (1 - q)))
        return min(1.0, total)
    # count
    if rule["ch"] == CLASS_DIGIT:
        q = 10 / 16 if network == "eth" else 9 / 58
    elif rule["ch"] == CLASS_LETTER:
        q = 6 / 16 if network == "eth" else 49 / 58
    else:
        q = sum(_char_prob(c, network, icase) for c in rule["value"])
    return _binom_tail(bl, q, sc)


# ------------------------------------------------------------------ GPU prefilter (necessary condition)
PF_NONE, PF_MASK, PF_RANGES, PF_NEVER, PF_EQ_HEAD, PF_EQ_TAIL = range(6)
PF_MAXIV = 32
_M160 = (1 << 160) - 1


def _words160(x):
    return [(x >> (128 - 32 * i)) & 0xFFFFFFFF for i in range(5)]


def _tron_variants(chars, icase):
    out = [""]
    for c in chars:
        opts = [a for a in B58 if (chr(ord(a) | 0x20) == c if icase else a == c)]
        out = [v + o for v in out for o in opts]
        if len(out) > PF_MAXIV:
            return None
    return out


def _tron_ranges(prefixes):
    """Inclusive ranges of the 160-bit address body for TRON addresses starting with 'T' + prefix.
    The 4 checksum bytes shift the base58 number by < 2^32, so dropping them gives a superset."""
    rng = []
    for pre in prefixes:
        p = 0
        for ch in "T" + pre:
            p = p * 58 + B58.index(ch)
        span = 58 ** (33 - len(pre))
        lo, hi = max(p * span, _TRON_LO), min((p + 1) * span, _TRON_HI)
        if lo >= hi:
            continue
        a_lo = max(0, (lo >> 32) - (0x41 << 160))
        a_hi = min(_M160, ((hi - 1) >> 32) - (0x41 << 160))
        rng.append([a_lo, a_hi])
    rng.sort()
    merged = []
    for a, b in rng:
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


# TRON endings. An address is base58(N), N = (0x41 * 2^160 + A) * 2^32 + C with the 160-bit address A and
# the 32-bit checksum C, and its last k characters are N mod 58^k. From k = 6 on the modulus is above
# 2^32, so a wanted ending T leaves at most one possible C: (T - (0x41 * 2^160 + A) * 2^32) mod 58^k, and
# only if that is below 2^32. The GPU tests just that - no SHA-256, no base58 - and it rules out all but
# 2^32 / 58^k of the keys (11.3% pass for 6 characters and 0.2% for 7).
PF_TMOD = 6
PF_SET_HEAD, PF_SET_TAIL = 7, 8  # ETH: the first / last n hex digits all belong to a set (val = bit per digit)
PF_HEX_ANY, PF_HEX_RUN, PF_HEX_COUNT, PF_TRON_RUN, PF_HEX_BOTH = range(9, 14)
TMOD_MIN, TMOD_MAX = 6, 10      # 58^6 > 2^32, and 20 * 58^10 still fits in 64 bits
TMOD_MAXT = 64                  # endings per rule set


def _tron_tails(rule, thr):
    """TRON, position "end": the strings one of which every address scoring >= thr ends with (all of one
    length, at most TMOD_MAX), or None when there is no short list of them."""
    if rule["type"] == "pattern":
        pat = rule["value"]
        tail = pat[len(pat) - thr:].rsplit("?", 1)[-1][-TMOD_MAX:]
        tails = _tron_variants(tail, rule["icase"]) if tail else None
    elif is_set(rule):
        tails = None        # every mix of the characters: far too many endings
    elif rule["type"] == "run" and rule["ch"]:
        tails = _tron_variants(chr(rule["ch"]) * min(thr, TMOD_MAX), rule["icase"])
    elif rule["type"] == "run" and not rule["icase"]:
        tails = [c * min(thr, TMOD_MAX) for c in B58]       # a run of any one character
    else:
        tails = None
    return sorted(set(tails)) if tails else None


def prefilter(rule, network, thr):
    """(type, n, mask, val, ranges) - a cheap test the GPU runs on the raw address before scoring.
    It must pass for every address that scores >= thr (it may also pass for others).
    PF_TMOD: n = length of the endings, ranges = the endings (see pack_filters)."""
    kind, pos = rule["type"], rule["position"]
    none = (PF_NONE, 0, 0, 0, [])
    if kind == "pattern" and thr > rule["len"] or thr > BODY_LEN[network]:
        return (PF_NEVER, 0, 0, 0, [])
    if network == "eth":
        if kind == "pattern" and pos == "any":
            # The densest 8-nibble window has to occur somewhere in the raw address.
            pat = rule["value"]
            part = min((pat[i:i + 8] for i in range(max(1, len(pat) - 7))), key=lambda s: s.count("?"))
            mask = int("".join("0" if c == "?" else "f" for c in part).ljust(8, "0"), 16)
            val = int(part.replace("?", "0").ljust(8, "0"), 16)
            return (PF_HEX_ANY, 0, mask, val, [])
        if kind == "run" and pos == "any" and not is_set(rule) and thr >= 7:
            return (PF_HEX_RUN, thr, 0, 0, [])
        if kind == "run" and pos == "both" and not is_set(rule):
            return (PF_HEX_BOTH, (thr + 1) // 2, 0, 0, [])
        if kind == "count" and not is_set(rule):
            cls = rule["ch"]
            val = 0 if cls in (CLASS_DIGIT, CLASS_LETTER) else int(rule["value"], 16) * 0x11111111
            return (PF_HEX_COUNT, thr, cls, val, [])
    elif kind == "run" and pos == "any" and not rule["icase"] and not is_set(rule) and thr >= 8:
        return (PF_TRON_RUN, thr, 0, 0, [])
    if pos not in ("start", "end") or kind == "count":
        return none
    if network == "tron" and pos == "end":
        tails = _tron_tails(rule, thr)
        if tails and (len(tails[0]) > TMOD_MIN or len(tails[0]) == TMOD_MIN and len(tails) == 1):
            return (PF_TMOD, len(tails[0]), 0, 0, tails)
        return none   # shorter endings: nearly every key has a checksum that could fit
    if is_set(rule):    # a run of several characters at the start / end
        if network == "eth":    # val = the allowed hex digits, one bit each (case is checked by the scoring)
            allowed = sum(1 << d for d in {int(c, 16) for c in rule["value"]})
            return (PF_SET_HEAD if pos == "start" else PF_SET_TAIL, thr, 0, allowed, [])
        # TRON, start: the ranges of all prefixes built from the set, while they stay few
        opts = sorted({a for c in rule["value"] for a in B58 if (chr(ord(a) | 0x20) == c if rule["icase"] else a == c)})
        for m in range(min(thr, 5), 0, -1):
            if len(opts) ** m > 1024:
                continue
            ranges = _tron_ranges(["".join(p) for p in itertools.product(opts, repeat=m)])
            if not ranges:
                return (PF_NEVER, 0, 0, 0, [])
            if len(ranges) <= PF_MAXIV:
                return (PF_RANGES, len(ranges), 0, 0, ranges)
        return none
    if kind == "run" and not rule["ch"]:
        if network == "eth":
            return (PF_EQ_HEAD if pos == "start" else PF_EQ_TAIL, thr, 0, 0, [])
        if pos == "end" or rule["icase"]:
            return none
    if kind == "pattern":
        pat = rule["value"]
        chars = pat[:thr] if pos == "start" else pat[len(pat) - thr:]
    else:
        chars = chr(rule["ch"]) * thr if rule["ch"] else None
    if network == "eth":
        mask = val = 0
        first = 0 if pos == "start" else 40 - len(chars)
        for i, c in enumerate(chars):
            if c != "?":
                sh = 160 - 4 * (first + i + 1)
                mask |= 0xF << sh
                val |= int(c.lower(), 16) << sh
        return (PF_MASK, 0, mask, val, [])
    if chars is None:   # run of any char at the start: one prefix per possible character
        for m in range(thr, 0, -1):
            prefixes = [c * m for c in B58]
            ranges = _tron_ranges(prefixes)
            if len(ranges) <= PF_MAXIV:
                return (PF_RANGES, len(ranges), 0, 0, ranges) if ranges else (PF_NEVER, 0, 0, 0, [])
        return none
    fixed = chars.split("?")[0]
    for m in range(len(fixed), 0, -1):
        variants = _tron_variants(fixed[:m], rule["icase"])
        if variants is None:
            continue
        ranges = _tron_ranges(variants)
        if not ranges:
            return (PF_NEVER, 0, 0, 0, [])
        if len(ranges) <= PF_MAXIV:
            return (PF_RANGES, len(ranges), 0, 0, ranges)
    return none


def pack_prefilter(pf):
    t, n, mask, val, ranges = pf
    out = struct.pack("<4I", t, n, 0, 0) + struct.pack("<5I", *_words160(mask)) + struct.pack("<5I", *_words160(val))
    lo = [_words160(a) for a, _ in ranges] + [[0] * 5] * (PF_MAXIV - len(ranges))
    hi = [_words160(b) for _, b in ranges] + [[0] * 5] * (PF_MAXIV - len(ranges))
    out += b"".join(struct.pack("<5I", *w) for w in lo) + b"".join(struct.pack("<5I", *w) for w in hi)
    return out


# ------------------------------------------------------------------ GPU level-0 filter (private-key mode)
# Two 65536-bit maps indexed by the first / the last 16 bits of the 20-byte address. A key is looked at
# more closely only if one of its two bits is set, so every rule must set the bits of all addresses its
# prefilter can accept - in one of the maps (a rule that cannot be narrowed down sets a whole map).
L0_BITS = 1 << 16
_L0_ALL = (1 << L0_BITS) - 1
# _L0_BIT[i]: map of all 16-bit values that have bit i set
_L0_BIT = [(_L0_ALL // ((1 << (2 << i)) - 1) * ((1 << (1 << i)) - 1)) << (1 << i) for i in range(16)]


def _l0_mask(mask16, val16):
    """Map of the 16-bit values b with (b & mask16) == val16."""
    m = _L0_ALL
    for i in range(16):
        if mask16 >> i & 1:
            m &= _L0_BIT[i] if val16 >> i & 1 else ~_L0_BIT[i] & _L0_ALL
    return m


def _l0_equal_nibbles(n, tail):
    """Map of the 16-bit values whose first (or, for tail, last) min(n, 4) hex digits are equal."""
    n = min(n, 4)
    if n < 2:
        return _L0_ALL
    m = 0
    for c in range(16):
        if tail:
            mask, val = (1 << 4 * n) - 1, int(f"{c:x}" * n, 16)
        else:
            mask, val = ((1 << 4 * n) - 1) << (16 - 4 * n), int(f"{c:x}" * n, 16) << (16 - 4 * n)
        m |= _l0_mask(mask, val)
    return m


def _l0_nibble_set(n, allowed, tail):
    """Map of the 16-bit values whose first (tail: last) min(n, 4) hex digits are all in `allowed`."""
    m = _L0_ALL
    for p in range(min(n, 4)):
        sh = 4 * p if tail else 12 - 4 * p
        here = 0
        for d in range(16):
            if allowed >> d & 1:
                here |= _l0_mask(0xF << sh, d << sh)
        m &= here
    return m


def level0(prefilters):
    """(head map, tail map) as ints for a list of prefilter() results."""
    head = tail = 0
    for t, n, mask, val, ranges in prefilters:
        if t in (PF_NEVER, PF_TMOD):    # PF_TMOD: the modular test stands in for the maps (pack_filters)
            continue
        if t == PF_MASK:
            mh, ml = mask >> 144, mask & 0xFFFF
            if mh and bin(mh).count("1") >= bin(ml).count("1"):
                head |= _l0_mask(mh, val >> 144)
            elif ml:
                tail |= _l0_mask(ml, val & 0xFFFF)
            else:
                head = _L0_ALL
        elif t == PF_RANGES:
            for lo, hi in ranges:
                a, b = lo >> 144, hi >> 144
                head |= ((1 << (b - a + 1)) - 1) << a
        elif t == PF_EQ_HEAD:
            head |= _l0_equal_nibbles(n, False)
        elif t == PF_EQ_TAIL:
            tail |= _l0_equal_nibbles(n, True)
        elif t == PF_HEX_BOTH:
            # A sum >= threshold requires at least ceil(threshold / 2) on one side.
            head |= _l0_equal_nibbles(n, False)
            tail |= _l0_equal_nibbles(n, True)
        elif t == PF_SET_HEAD:
            head |= _l0_nibble_set(n, val, False)
        elif t == PF_SET_TAIL:
            tail |= _l0_nibble_set(n, val, True)
        else:
            head = _L0_ALL
    return head, tail


def pack_level0(prefilters):
    head, tail = level0(prefilters)
    return head.to_bytes(L0_BITS // 8, "little") + tail.to_bytes(L0_BITS // 8, "little")


def level0_pass(maps, addr20: bytes):
    """CPU mirror of the GPU's level-0 test (for tests)."""
    head, tail = maps
    return bool((head >> int.from_bytes(addr20[:2], "big") | tail >> int.from_bytes(addr20[18:], "big")) & 1)


# ------------------------------------------------------------------ everything the GPU filters need
def _b58_value(s):
    v = 0
    for ch in s:
        v = v * 58 + B58.index(ch)
    return v


def tron_mod(prefilters):
    """The modular test shared by the PF_TMOD rules of a rule set, or None when it cannot help (no such
    rule, a rule that lets every address through anyway, or too many endings).

    All rules are tested modulo M = 58^k with the shortest ending length k. With
        s = ((A * 2^32) mod M  summed from a table per address byte)  mod M
    the ending T can still fit iff (s + K) mod M < 2^32, K = (0x41 * 2^192 + 2^32 - 1 - T) mod M.
    Returns {"M": M, "targets": [the K values of every prefilter ([] for the other types)]}."""
    tm = [p for p in prefilters if p[0] == PF_TMOD]
    if not tm or any(p[0] == PF_NONE for p in prefilters):
        return None
    k = min(p[1] for p in tm)
    M = 58 ** k
    c41 = (0x41 << 192) % M
    targets = [sorted({(c41 + (1 << 32) - 1 - _b58_value(t[-k:])) % M for t in p[4]}) if p[0] == PF_TMOD else []
               for p in prefilters]
    if sum(map(len, targets)) > TMOD_MAXT:
        return None
    return {"M": M, "targets": targets}


def _tmod_byte(M, j, v):
    """(v * 256^(19 - j) * 2^32) mod M: what address byte j with value v adds to N."""
    return (v << (8 * (19 - j) + 32)) % M


def tmod_pass(tm, addr20: bytes, rule=None):
    """CPU mirror of the GPU's modular test, for the whole rule set or for one rule (for tests)."""
    M = tm["M"]
    s = sum(_tmod_byte(M, j, addr20[j]) for j in range(20)) % M
    ks = tm["targets"][rule] if rule is not None else [K for ks in tm["targets"] for K in ks]
    return any((s + K) % M < (1 << 32) for K in ks)


def pack_filters(prefilters):
    """What the GPU needs to filter for a rule set, from the prefilter() of every rule:
    {"prefilters": packed Prefilter structs, "level0": maps of the private-key kernel,
     "tmod": (constants, byte table) of the TRON ending test or None,
     "tron_mod": tron_mod() or None, "maps": level0() of the rules as packed (the last two for tests)}."""
    tm = tron_mod(prefilters)
    if tm is None:      # no modular test: rules with endings cannot be narrowed down at all
        prefilters = [(PF_NONE, 0, 0, 0, []) if p[0] == PF_TMOD else p for p in prefilters]
        return {"prefilters": [pack_prefilter(p) for p in prefilters], "level0": pack_level0(prefilters),
                "tmod": None, "tron_mod": None, "maps": level0(prefilters)}
    M = tm["M"]
    packed = []
    for p, ks in zip(prefilters, tm["targets"]):
        if p[0] == PF_TMOD:     # the rule's own K values (64-bit each) fill the lo/hi area of the struct
            packed.append((struct.pack("<4I", PF_TMOD, len(ks), 0, 0) + bytes(40)
                           + struct.pack(f"<{len(ks)}Q", *ks)).ljust(56 + 40 * PF_MAXIV, b"\x00"))
        else:
            packed.append(pack_prefilter(p))
    allk = [K for ks in tm["targets"] for K in ks]
    const = (struct.pack("<5Q2I", 16 * M, 8 * M, 4 * M, 2 * M, M, len(allk), 0)
             + struct.pack(f"<{TMOD_MAXT}Q", *(allk + [0] * (TMOD_MAXT - len(allk)))))
    table = struct.pack("<5120Q", *[_tmod_byte(M, j, v) for j in range(20) for v in range(256)])
    return {"prefilters": packed, "level0": pack_level0(prefilters), "tmod": (const, table), "tron_mod": tm,
            "maps": level0(prefilters)}


def filters_pass(flt, addr20: bytes):
    """CPU mirror of everything the private-key kernel checks before it looks at an address closely."""
    return level0_pass(flt["maps"], addr20) or bool(flt["tron_mod"] and tmod_pass(flt["tron_mod"], addr20))


def threshold(rule, best):
    """GPU report threshold for a rule given the best score found so far."""
    if rule["mode"] == "improve":
        return max(rule["min"], best + 1)
    return rule["min"]
