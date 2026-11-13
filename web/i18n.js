"use strict";
// Texts of the interface in Russian and English. A value is a string, a list of strings or a function of
// the numbers and names it mentions. The texts that come from the server - rule descriptions and error
// messages - are asked for in the same language: every API call carries `lang` (see api() in app.js).
const ruPlural = (n, one, few, many) =>
  (n % 10 === 1 && n % 100 !== 11) ? one : (n % 10 >= 2 && n % 10 <= 4 && (n % 100 < 12 || n % 100 > 14)) ? few : many;
const enPlural = (n, one, many) => (n === 1 ? one : many);

const I18N = {
  ru: {
    "gpu.loading": "GPU: загрузка…",
    "lang.title": "Язык интерфейса",
    "setup.title": "Что ищем",
    "setup.locked": "Идёт поиск — настройки заблокированы. Остановите поиск, чтобы изменить их.",
    "mode.label": "Что перебираем",
    "mode.seed": "Сид-фразы",
    "mode.key": "Приватные ключи",
    "mode.hint.seed": "Случайная фраза из 24 слов (BIP39), импортируется в любой кошелёк как фраза восстановления. " +
                      "~880 тыс. фраз/с: стандарт требует 2048 раундов PBKDF2 на фразу.",
    "mode.hint.key": "Голый приватный ключ (64 hex-символа), импортируется в MetaMask / TronLink как «приватный ключ». " +
                     "В ~2800 раз быстрее (~2,5 млрд/с), но сид-фразы у такого кошелька нет.",
    "addr.label": "Адресов на фразу",
    "addr.hint.one": "Адрес — первый счёт фразы, виден сразу после импорта в любой кошелёк. " +
                     "Больше адресов на фразу — во столько же раз быстрее поиск, но адрес окажется не первым счётом.",
    "addr.hint.many": (n, rate, times, wallet) =>
      `Проверяются первые ${n} счетов каждой фразы — около ${rate} адресов/с (×${times} к одному адресу). ` +
      `Найденный адрес будет счётом №1–${n}: в ${wallet} после импорта фразы добавляйте счета, пока он не появится ` +
      `(номер показан у находки). Кошельки с одним адресом на фразу (Trust Wallet) покажут только счёт №1.`,
    "net.label": "Сеть",
    "net.hint.eth": "Адрес 0x + 40 hex-символов (0-9, a-f). Регистр (EIP-55) по умолчанию не учитывается.",
    "net.hint.tron": "Адрес T + 33 символа base58 (без 0, O, I, l), регистр важен. Второй символ — только 9, A–H, J–N, P–Z.",
    "net.path.one": (path, wallet) => ` Путь фразы ${path}0 — ${wallet}, Trust Wallet.`,
    "net.path.many": (path, n, wallet) => ` Пути фразы ${path}0 … ${path}${n - 1} (счета №1–${n} в ${wallet}).`,

    "rule.add": "+ Добавить правило",
    "rule.remove": "Удалить правило",
    "rule.type.pattern": "Паттерн",
    "rule.type.run": "Повтор символов",
    "rule.type.count": "Количество символов",
    "rule.class.char": "символы",
    "rule.class.digits": "цифры",
    "rule.class.letters": "буквы",
    "rule.mode.collect": "сохранять все, где ≥",
    "rule.mode.improve": "только улучшения, от",
    "rule.case": "регистр",
    "rule.pos.start": "в начале",
    "rule.pos.end": "в конце",
    "rule.pos.any": "где угодно",
    "rule.pos.both": "в начале + в конце",
    "rule.pos.any.run": "где угодно (самый длинный)",
    "rule.pos.any.count": "во всём адресе",
    "rule.ph.pattern": "напр. dead или dead????beef ('?' — любой)",
    "rule.ph.run": "символы, напр. 8 или 8B (пусто = любой один)",
    "rule.ph.count": "символы, напр. 8 или 8B",
    "rule.min.all": "сохраняются все совпадения",
    "rule.min.label": "совпало символов ≥",
    "rule.min.title": "Сколько символов паттерна должно совпасть, чтобы адрес сохранился. Пусто — паттерн целиком.",
    "est.need": (min, len) => `, совпало ≥ ${min} из ${len}`,
    "est.line": (desc, odds, wait) => `${desc}: шанс ${odds} · ожидание ≈ ${wait}`,
    "est.at": (rate) => ` (при ~${rate}/с)`,
    "est.flood": (n, whole) => ` · ⚠ ~${n} находок/с — ${whole ? "удлините паттерн" : "поднимите порог"}`,

    "load.label": "Нагрузка на GPU",
    "load.low": "Мягко",
    "load.normal": "Обычно",
    "load.high": "Максимум",
    "load.hint": "«Мягко» — короткие пачки, рабочий стол не подтормаживает. «Максимум» — +1–2% скорости.",
    "stop.title": "Автостоп: поиск сам остановится, когда найдёт и сохранит столько кошельков. Без галочки — ищет, пока не остановите.",
    "stop.label": "остановить поиск после",
    "stop.unit": (n) => ruPlural(n, "находки", "находок", "находок"),
    "btn.start": "Начать поиск",
    "btn.stop": "Остановить",

    "stat.rate": "Скорость",
    "stat.checked": "Проверено",
    "stat.time": "Время",
    "stat.time.unit": "поиска",
    "stat.found": "Найдено",
    "stat.found.unit": "в этой сессии",
    "unit.key": ["ключей / с", "ключей"],           // [speed, counter]
    "unit.addr": ["адресов / с", "адресов"],
    "unit.seed": ["фраз / с", "сид-фраз"],

    "progress.title": "Прогресс",
    "progress.idle": "Поиск не запущен. Здесь появится прогресс по каждому правилу.",
    "progress.head": ["Правило", "Сохранено", "Лучшее", "Цель", "Шанс", "Ожидание"],
    "progress.key": ["сохранено", "лучшее", "цель", "шанс", "ожидание"],
    "progress.max": "<b>максимум достигнут</b> — лучше уже не бывает, правило больше не сработает",
    "goal.improve": (n) => `улучшения, от ${n}`,
    "goal.pattern.all": "все совпадения",
    "goal.pattern.part": (n, len) => `все, где совпало ≥ ${n} из ${len}`,
    "goal.collect": (n) => `все, где ≥ ${n}`,
    "state.init": "запуск…",
    "state.compiling": "компиляция ядра…",
    "state.idle": "готов",
    "state.running": "идёт поиск",
    "state.error": "ошибка",
    "notice.stop": (n, dur, running) =>
      `Автостоп: ${n} ${ruPlural(n, "находка сохранена", "находки сохранены", "находок сохранено")} за ${dur}` +
      (running ? " — поиск останавливается…" : " — поиск остановлен."),
    "extra.mode.key": "приватные ключи",
    "extra.mode.seed": "сид-фразы",
    "extra.net": (net) => `сеть: ${net}`,
    "extra.batch": (n) => `пачка: ${n}`,
    "extra.addr": (n, rate) => `адресов на фразу: ${n} (${rate} фраз/с)`,
    "extra.stop": (n) => `автостоп после ${n} ${ruPlural(n, "находки", "находок", "находок")}`,
    "extra.afterStop": (n) => `не сохранено после автостопа: ${n}`,
    "extra.related": (n) => `пропущено связанных ключей: ${n}`,
    "extra.dropped": (n) => `пропущено (слишком много находок): ${n}`,
    "extra.mismatch": (n) => `⚠ расхождений GPU/CPU: ${n}`,
    "extra.queue": (n) => `в очереди проверки: ${n}`,

    "results.title": "Найденные кошельки",
    "results.showAll": "показать все сид-фразы",
    "results.file": (path) => `Файл: ${path}`,
    "results.more": (shown, n) => ` · показаны последние ${shown} из ${n}`,
    "results.empty.title": "Пока ничего не найдено",
    "results.empty.text": "Задайте правила и нажмите «Начать поиск» — подходящие кошельки появятся здесь и сохранятся в файл.",
    "res.kind.key": "приватный ключ",
    "res.kind.seed": "сид-фраза",
    "res.acct": (i) => `<b>счёт №${i + 1}</b> фразы — добавьте в кошельке ещё ${i} ${ruPlural(i, "счёт", "счёта", "счетов")}`,
    "res.show.key": "Показать ключ",
    "res.show.seed": "Показать фразу",
    "res.hide.key": "Скрыть ключ",
    "res.hide.seed": "Скрыть фразу",
    "res.copy.key": "Копировать ключ",
    "res.copy.seed": "Копировать фразу",
    "res.copy.addr": "Копировать адрес",
    "res.privkey": "Приватный ключ",
    "res.hidden": "скрыт",
    "res.copied": "Скопировано",
    "res.copyFailed": "Не удалось",

    "num.units": [" трлн", " млрд", " млн", " тыс"],
    "dur": { lt1: "< 1 с", s: " с", min: " мин", h: " ч", d: " дн", y: " лет" },
    "odds": (n) => `1 к ${n}`,
    "odds.none": "невозможно",
  },

  en: {
    "gpu.loading": "GPU: loading…",
    "lang.title": "Interface language",
    "setup.title": "What to search for",
    "setup.locked": "A search is running — the settings are locked. Stop the search to change them.",
    "mode.label": "Generate",
    "mode.seed": "Seed phrases",
    "mode.key": "Private keys",
    "mode.hint.seed": "A random 24-word phrase (BIP39) that any wallet imports as a recovery phrase. " +
                      "~880 K phrases/s: the standard demands 2048 rounds of PBKDF2 per phrase.",
    "mode.hint.key": "A bare private key (64 hex characters), imported into MetaMask / TronLink as a “private key”. " +
                     "About 2800 times faster (~2.5 B/s), but such a wallet has no seed phrase.",
    "addr.label": "Addresses per phrase",
    "addr.hint.one": "The address is the first account of the phrase: it shows up right after the phrase is imported into any wallet. " +
                     "More addresses per phrase make the search that many times faster, but the address will not be the first account.",
    "addr.hint.many": (n, rate, times, wallet) =>
      `The first ${n} accounts of every phrase are checked — about ${rate} addresses/s (×${times} compared with one address). ` +
      `A found address will be account #1–${n}: in ${wallet}, after importing the phrase, keep adding accounts until it shows up ` +
      `(the number is shown with the find). Wallets with one address per phrase (Trust Wallet) will only show account #1.`,
    "net.label": "Network",
    "net.hint.eth": "An address is 0x + 40 hex characters (0-9, a-f). Case (EIP-55) is ignored by default.",
    "net.hint.tron": "An address is T + 33 base58 characters (no 0, O, I, l), and case matters. The second character can only be 9, A–H, J–N or P–Z.",
    "net.path.one": (path, wallet) => ` Phrase path ${path}0 — ${wallet}, Trust Wallet.`,
    "net.path.many": (path, n, wallet) => ` Phrase paths ${path}0 … ${path}${n - 1} (accounts #1–${n} in ${wallet}).`,

    "rule.add": "+ Add a rule",
    "rule.remove": "Remove the rule",
    "rule.type.pattern": "Pattern",
    "rule.type.run": "Run of characters",
    "rule.type.count": "Number of characters",
    "rule.class.char": "characters",
    "rule.class.digits": "digits",
    "rule.class.letters": "letters",
    "rule.mode.collect": "save all with ≥",
    "rule.mode.improve": "improvements only, from",
    "rule.case": "match case",
    "rule.pos.start": "at the start",
    "rule.pos.end": "at the end",
    "rule.pos.any": "anywhere",
    "rule.pos.both": "at the start + end",
    "rule.pos.any.run": "anywhere (the longest)",
    "rule.pos.any.count": "in the whole address",
    "rule.ph.pattern": "e.g. dead or dead????beef ('?' = any)",
    "rule.ph.run": "characters, e.g. 8 or 8B (empty = any single one)",
    "rule.ph.count": "characters, e.g. 8 or 8B",
    "rule.min.all": "every match is saved",
    "rule.min.label": "characters matched ≥",
    "rule.min.title": "How many characters of the pattern must match for an address to be saved. Empty means the whole pattern.",
    "est.need": (min, len) => `, ≥ ${min} of ${len} matched`,
    "est.line": (desc, odds, wait) => `${desc}: odds ${odds} · expected wait ≈ ${wait}`,
    "est.at": (rate) => ` (at ~${rate}/s)`,
    "est.flood": (n, whole) => ` · ⚠ ~${n} finds/s — ${whole ? "make the pattern longer" : "raise the threshold"}`,

    "load.label": "GPU load",
    "load.low": "Gentle",
    "load.normal": "Normal",
    "load.high": "Maximum",
    "load.hint": "“Gentle” — short batches, the desktop stays smooth. “Maximum” — 1–2% more speed.",
    "stop.title": "Auto-stop: the search ends by itself once it has found and saved this many wallets. Unticked, it runs until you stop it.",
    "stop.label": "stop the search after",
    "stop.unit": (n) => enPlural(n, "find", "finds"),
    "btn.start": "Start search",
    "btn.stop": "Stop",

    "stat.rate": "Speed",
    "stat.checked": "Checked",
    "stat.time": "Time",
    "stat.time.unit": "elapsed",
    "stat.found": "Found",
    "stat.found.unit": "this session",
    "unit.key": ["keys / s", "keys"],
    "unit.addr": ["addresses / s", "addresses"],
    "unit.seed": ["phrases / s", "seed phrases"],

    "progress.title": "Progress",
    "progress.idle": "No search is running. The progress of every rule will appear here.",
    "progress.head": ["Rule", "Saved", "Best", "Goal", "Odds", "Expected wait"],
    "progress.key": ["saved", "best", "goal", "odds", "expected wait"],
    "progress.max": "<b>maximum reached</b> — nothing can be better, the rule will not fire again",
    "goal.improve": (n) => `improvements, from ${n}`,
    "goal.pattern.all": "every match",
    "goal.pattern.part": (n, len) => `all with ≥ ${n} of ${len} matched`,
    "goal.collect": (n) => `all with ≥ ${n}`,
    "state.init": "starting…",
    "state.compiling": "compiling the kernels…",
    "state.idle": "ready",
    "state.running": "searching",
    "state.error": "error",
    "notice.stop": (n, dur, running) =>
      `Auto-stop: ${n} ${enPlural(n, "find", "finds")} saved in ${dur}` +
      (running ? " — stopping the search…" : " — the search has stopped."),
    "extra.mode.key": "private keys",
    "extra.mode.seed": "seed phrases",
    "extra.net": (net) => `network: ${net}`,
    "extra.batch": (n) => `batch: ${n}`,
    "extra.addr": (n, rate) => `addresses per phrase: ${n} (${rate} phrases/s)`,
    "extra.stop": (n) => `auto-stop after ${n} ${enPlural(n, "find", "finds")}`,
    "extra.afterStop": (n) => `not saved after the auto-stop: ${n}`,
    "extra.related": (n) => `related keys skipped: ${n}`,
    "extra.dropped": (n) => `skipped (too many finds): ${n}`,
    "extra.mismatch": (n) => `⚠ GPU/CPU mismatches: ${n}`,
    "extra.queue": (n) => `waiting for verification: ${n}`,

    "results.title": "Wallets found",
    "results.showAll": "show all seed phrases",
    "results.file": (path) => `File: ${path}`,
    "results.more": (shown, n) => ` · showing the latest ${shown} of ${n}`,
    "results.empty.title": "Nothing found yet",
    "results.empty.text": "Set the rules and press “Start search” — matching wallets will appear here and be saved to the file.",
    "res.kind.key": "private key",
    "res.kind.seed": "seed phrase",
    "res.acct": (i) => `<b>account #${i + 1}</b> of the phrase — add ${i} more ${enPlural(i, "account", "accounts")} in the wallet`,
    "res.show.key": "Show key",
    "res.show.seed": "Show phrase",
    "res.hide.key": "Hide key",
    "res.hide.seed": "Hide phrase",
    "res.copy.key": "Copy key",
    "res.copy.seed": "Copy phrase",
    "res.copy.addr": "Copy address",
    "res.privkey": "Private key",
    "res.hidden": "hidden",
    "res.copied": "Copied",
    "res.copyFailed": "Failed",

    "num.units": [" T", " B", " M", " K"],
    "dur": { lt1: "< 1 s", s: " s", min: " min", h: " h", d: " d", y: " yr" },
    "odds": (n) => `1 in ${n}`,
    "odds.none": "impossible",
  },
};

// The language: the one chosen with the switch earlier, else Russian for a Russian browser and English for the rest.
const LANGS = Object.keys(I18N);
const LANG_KEY = "vanity-address.lang";
let lang = (() => {
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (LANGS.includes(saved)) return saved;
  } catch (e) { /* storage is off: fall through */ }
  return /^ru\b/i.test(navigator.language || "") ? "ru" : "en";
})();

// t("key") or t("key", ...arguments of its function); a key missing in a language falls back to Russian
function t(key, ...args) {
  const v = key in I18N[lang] ? I18N[lang][key] : I18N.ru[key];
  return typeof v === "function" ? v(...args) : v === undefined ? key : v;
}
const numLocale = () => (lang === "ru" ? "ru" : "en-US");

// Fills the static texts of the page (and of a rule cloned from the template): data-i18n names the text of
// an element, data-i18n-title its tooltip.
function applyI18n(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  root.querySelectorAll("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); });
}
