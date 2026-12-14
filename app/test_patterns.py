"""Rules without a GPU: parsing, the texts in both languages, and a few scores and odds.

    python test_patterns.py
"""
import sys

import patterns as p

OK = True


def check(what, got, want):
    global OK
    if got != want:
        OK = False
        print(f"WRONG {what}:\n   got  {got!r}\n   want {want!r}")


def error(spec, network, lang):
    try:
        p.parse_rule(spec, network, lang)
    except p.RuleError as e:
        return str(e)
    return None


def main():
    # descriptions: (network, rule, Russian, English)
    for net, spec, ru, en in [
        ("eth", {"type": "pattern", "value": "0xDEAD", "position": "start"}, "паттерн «dead» в начале", "pattern “dead” at the start"),
        ("eth", {"type": "pattern", "value": "BeEf", "position": "any", "case_sensitive": True},
         "паттерн «BeEf» где угодно, с учётом регистра", "pattern “BeEf” anywhere, case-sensitive"),
        ("tron", {"type": "pattern", "value": "TRX", "position": "start"},
         "паттерн «TRX» в начале, с учётом регистра", "pattern “TRX” at the start, case-sensitive"),
        ("eth", {"type": "run", "position": "both"}, "повтор любого символа в начале + в конце", "run of any character at the start + end"),
        ("eth", {"type": "run", "value": "8", "position": "end"}, "повтор «8» в конце", "run of “8” at the end"),
        ("eth", {"type": "run", "value": "8, b", "position": "any"},
         "повтор символов «8b» в любом порядке где угодно", "run of characters “8b” in any order anywhere"),
        ("eth", {"type": "count", "class": "digits"}, "количество цифр", "number of digits"),
        ("tron", {"type": "count", "value": "XY"}, "количество символов «XY», с учётом регистра", "number of characters “XY”, case-sensitive"),
    ]:
        rule = p.parse_rule(spec, net)
        check(f"description of {spec}", (p.describe(rule, net), p.describe(rule, net, "ru"), p.describe(rule, net, "en")), (ru, ru, en))
        # a saved wallet names its rule in the language it is asked in, whatever language it was saved in
        rec = {"network": net, "rule": p.describe(rule, net, "en"), "rule_def": p.rule_def(rule), "score": 1}
        check(f"record of {spec}", (p.record_for(rec, "ru"), p.record_for(rec, "en")),
              ({"network": net, "rule": ru, "score": 1}, {"network": net, "rule": en, "score": 1}))
    old = {"network": "eth", "rule": "паттерн «dead» в начале", "score": 4}     # saved before rule_def existed
    check("record without rule_def", p.record_for(old, "en"), old)

    # errors: every refusal has a text in both languages, and they differ
    for net, spec in [
        ("eth", {"type": "pattern", "value": "xyz"}), ("tron", {"type": "pattern", "value": "T0"}), ("eth", {"type": "pattern", "value": ""}),
        ("eth", {"type": "pattern", "value": "a" * 41}), ("eth", {"type": "pattern", "value": "??"}),
        ("eth", {"type": "pattern", "value": "ab", "position": "both"}), ("eth", {"type": "count"}),
        ("eth", {"type": "run", "value": "0123456789abcdef"}), ("eth", {"type": "run", "min": "x"}),
        ("eth", {"type": "zzz"}), ("eth", {"type": "run", "position": "zzz"}), ("eth", {"type": "run", "mode": "zzz"}),
    ]:
        ru, en = error(spec, net, "ru"), error(spec, net, "en")
        check(f"refusal of {spec}", (bool(ru), bool(en), ru != en, error(spec, net, "de") == ru), (True, True, True, True))
    check("an English error", error({"type": "pattern", "value": "xyz"}, "eth", "en"),
          "character 'x' cannot occur in an ETH address (only 0-9, a-f)")
    check("languages", [p.lang_of(x) for x in ("ru", "en", None, "de")], ["ru", "en", "ru", "ru"])

    # a pattern has no modes; "anywhere" needs the whole pattern
    r = p.parse_rule({"type": "pattern", "value": "dead", "position": "start", "mode": "improve", "min": 9}, "eth")
    check("pattern mode / min", (r["mode"], r["min"], p.threshold(r, 4)), ("collect", 4, 4))
    r = p.parse_rule({"type": "pattern", "value": "beef", "position": "any", "min": 2}, "eth")
    check("pattern anywhere", (r["min"], r["len"]), (4, 4))
    r = p.parse_rule({"value": "a" * 14, "position": "any"}, "eth")
    check("rare pattern anywhere", 0 < p.probability(r, "eth") <= 27 / 16**14, True)
    r = p.parse_rule({"type": "run", "value": "A", "case_sensitive": False, "min": 13}, "tron")
    check("many TRON case variants", 0 < p.probability(r, "tron") < 1, True)

    # scores and odds
    addr = "0x" + "888bb88bbbb" + "0" * 27 + "ab"
    r = p.parse_rule({"type": "run", "value": "8b", "position": "start"}, "eth")
    check("run of a set", p.score(r, addr, "eth"), (11, [(2, 13)]))      # spans count from the "0x"
    r = p.parse_rule({"type": "pattern", "value": "ab", "position": "end"}, "eth")
    check("pattern at the end", (p.score(r, addr, "eth")[0], p.probability(r, "eth")), (2, 1 / 256))
    r = p.parse_rule({"type": "count", "class": "digits", "min": 40}, "eth")
    check("digits", (p.score(r, addr, "eth")[0], round(p.probability(r, "eth") / (10 / 16) ** 40, 9)), (32, 1.0))

    print("ALL OK" if OK else "FAILED")
    return OK


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
