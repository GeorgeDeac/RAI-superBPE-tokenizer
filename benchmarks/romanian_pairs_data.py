"""Deterministic paired Romanian prompts. See data/romanian_pairs/README.md for provenance."""

import csv
import json
import re
from collections import Counter
from io import StringIO

from .common import ROOT, sha
from .g2 import CEDILLA, PLAIN

DATA = ROOT / "data/romanian_pairs"
WORK = ROOT / "out/romanian-pairs"
TSV = WORK / "inputs/pairs.tsv"
JOINED_SHA = "d945eb1c43aba1546bcde8a557f3de2492928dfc08aec82cee4979c3741512d0"
PILOT_REV = "592ff0858b4c0e00f43bbc6bff666f1252bad6675407b533cfdb9a83b8742b4a"
PILOT_SHA = "472813a1909d7517eb2447082c99d81a12320f6e23255bb24e4c7f92c75ce6ee"
PILOT_URL = (
    "https://raw.githubusercontent.com/Romanian-AI-Initiative/tokenizer-bakeoff/"
    f"{PILOT_REV}/experiments/romanian-pairs/pairs.tsv"
)
SIDES = ("standard", "variant")
KEYS = ("expected", "variant_expected")
CHANGE = re.compile(r"\[([^|\]]*)\|([^\]]*)\]")
NUMBER = re.compile(r"-?\d+(?:,\d+)?")


def pilot_index():
    """IDs and grouping metadata only. Enough to replay archived measurements offline."""
    for prefix, topic, count in (
        ("reg", "register", 8),
        ("abbr", "abbreviation", 6),
        ("punct", "punctuation", 6),
        ("ocr", "ocr", 6),
    ):
        for n in range(1, count + 1):
            uid = f"{prefix}-{n:02d}"
            yield {
                "id": uid,
                "family": "pr4-" + uid,
                "phenomenon": topic,
                "origin": "pr4",
                "relation": "equivalent",
            }


def pilot():
    if not TSV.exists():
        raise FileNotFoundError("Run python -m benchmarks.romanian_pairs build --download for the pilot")
    if sha(TSV) != PILOT_SHA:
        raise ValueError("Expected the pinned 26-pair PR #4 TSV")
    source = csv.DictReader(StringIO(TSV.read_text(encoding="utf-8")), delimiter="\t")
    for row, meta in zip(source, pilot_index(), strict=True):
        if (row["id"], row["phenomenon"]) != (meta["id"], meta["phenomenon"]):
            raise ValueError("Changed pilot row or unexpected order")
        for key in SIDES:
            row[key] = row[key].replace(r"\n", "\n")
        yield dict(
            row,
            origin="pr4",
            family="pr4-" + row["id"],
            relation="equivalent",
            variant_expected=row["expected"],
            locale="ro-RO" if row["expected"].isdecimal() else "",
            note="",
        )


def synthetic():
    """Each call defines one family. Expand aligned slot sets, never a Cartesian product."""
    rows = []
    ids = Counter()

    def add(family, prompt, slots, answer="{0}", *, relation="equivalent", note="", transform=None):
        def render(pattern, args, index):
            return CHANGE.sub(lambda m: m[index + 1], pattern).format(*args)

        for values in slots:
            args = values if isinstance(values, tuple) else (values,)
            a, b = [render(prompt, args, i) for i in range(2)]
            if transform:
                b = transform(b)
            x, y = [render(answer, args, i) for i in range(2)]
            ids[family] += 1
            rows.append(
                {
                    "id": f"{family}-{ids[family]:02d}",
                    "family": family,
                    "phenomenon": topic,
                    "standard": a,
                    "variant": b,
                    "relation": relation,
                    "expected": x,
                    "variant_expected": y,
                    "origin": "synthetic",
                    "locale": "ro-RO" if NUMBER.fullmatch(x) else "",
                    "note": note,
                }
            )

    days = ("luni", "marți", "joi", "sâmbătă", "duminică")
    people = ("Mara", "Șerban", "Luca", "Ileana", "Cătălin")
    towns = ("Iași", "Brașov", "Sighișoara", "București", "Timișoara")
    times = ("07:35", "10:20", "12:45", "16:00", "21:15")
    counts = ("2", "5", "8", "13", "17")
    colors = ("verde", "alb", "roșu", "galben", "mov")
    objects = ("dosarul", "telefonul", "cardul", "rucsacul", "biletul")

    # Context resolves these spellings. Only the marked word loses its diacritics.
    topic = "diacritics"
    add("girl", "O [fată|fata] din {0} a câștigat concursul. Din ce oraș e câștigătoarea?", towns)
    add(
        "face",
        "La carnaval, copilul avea pe [față|fata] un desen cu un {0}. Ce reprezenta desenul?",
        ("urs", "lup", "fluture", "dragon", "motan"),
    )
    add("birth", "Anul trecut, când oaia [făta|fata], {0} era la stână. Cine era acolo?", people)
    add("fish", "Am cumpărat un [pește|peste] de {0} kilograme. Câte kilograme avea?", counts)
    add(
        "country",
        "{0} este o [țară|tara] din Europa. Ce stat e menționat?",
        ("România", "Franța", "Spania", "Austria", "Elveția"),
    )
    add("mother", "O [mamă|mama] a adus {0} cărți pentru clasă. Câte cărți a adus?", counts)
    add(
        "plain-definite",
        "Fata cu [eșarfa|esarfa] din primul rând se numește {0}. Cum o cheamă?",
        ("Ina", "Paula", "Florina", "Ștefania", "Carmen"),
    )
    add("plain-over", "Trenul [trece peste pod marți|trece peste pod marti] la {0}. La ce oră trece?", times)
    add("plain-mother", "Mama [îmi trimite|imi trimite] coletul {0}. În ce zi îl trimite?", days)

    # Meaning changes even where two surfaces share an ASCII spelling.
    for family, left, right, question, answers in [
        ("has-article", "fata", "fată", "este articulat hotărât", "da|nu"),
        ("girl-face", "fată", "față", "denumește o parte a corpului", "nu|da"),
        ("verb-noun", "făta", "fată", "este un verb", "da|nu"),
        ("fish-over", "peste", "pește", "denumește un animal acvatic", "nu|da"),
        ("nation-tare", "țară", "tară", "poate desemna un stat", "da|nu"),
        ("mother-article", "mamă", "mama", "este articulat hotărât", "nu|da"),
    ]:
        add(
            family,
            "{0} „[" + left + "|" + right + "]”. Cuvântul citat " + question + "?",
            ("Pe fișă apare", "Elevul a scris", "În titlu citesc", "Ultimul cuvânt este", "Dictez"),
            "[" + answers + "]",
            relation="contrast",
        )

    # Collisions are two DISTINCT source strings with the SAME stripped surface.
    # No answer is recoverable from that shared variant alone.
    for words, label, gloss in [
        (("fată", "față", "făta"), "fata", "girl / face / was giving birth"),
        (("țară", "tară"), "tara", "country / tare weight"),
        (("pană", "până"), "pana", "feather / until"),
    ]:
        for word in words:
            add(
                "collapse-" + label,
                "{0} „{1}”.",
                [(p, word) for p in ("Titlul este", "Am citit", "Pe ecran apare", "Repet", "Am tastat")],
                "",
                relation="collision",
                transform=lambda text: text.translate(PLAIN),
                note=gloss,
            )
    for word, label, gloss in [
        ("pește", "peste", "fish or over"),
        ("mamă", "mama", "indefinite or definite mother"),
        ("fată", "fata", "girl, the girl, face or verb"),
        ("țară", "tara", "country, tare weight or the tare"),
    ]:
        add(
            "unclear-" + label,
            "{0} „[" + word + "|" + label + "]”.",
            ("Cuvântul izolat este", "Citez", "În mesaj scrie", "În notițe am", "Se vede doar"),
            "",
            relation="ambiguous",
            note=gloss,
        )

    topic = "cedilla"

    def legacy(family, prompt, slots):
        add(family, prompt, slots, transform=lambda text: text.translate(CEDILLA))

    legacy("legacy-school", "Școala primește {0} bănci noi. Câte bănci primește?", counts)
    legacy("legacy-country", "Ținta excursiei este orașul {0}. În ce oraș mergem?", towns)
    legacy("legacy-shop", "Coșul cu cireșe cântărește {0} kg. Câte kilograme are?", counts)
    legacy("legacy-station", "În stația de tramvai așteaptă {0}. Cine așteaptă?", people)
    legacy("legacy-heading", "ȘEDINȚĂ DE URGENȚĂ LA ORA {0}. La ce oră începe ședința?", times)
    legacy("legacy-sign", "IEȘIRE SPRE {0}. Ce destinație indică săgeata?", [x.upper() for x in towns])
    legacy("legacy-caps", "ȚESĂTURI ȘI ÎNCĂLȚĂMINTE LA ETAJUL {0}. La ce etaj?", counts)
    legacy("legacy-news", "Știrea despre țestoase apare {0}. În ce zi apare?", days)
    legacy(
        "legacy-mixed",
        "Fișa lui {0} conține o schiță. Al cui nume apare pe fișă?",
        ("Ștefan", "Țicu", "Dragoș", "Ionuț", "Șerban"),
    )

    topic = "abbreviations"
    add("chat-pt", "Am un bilet [pentru|pt] {0}. Pentru cine e biletul?", people)
    add("chat-pt-date", "Rezervă masa [pentru|pt] {0}, te rog. Pentru ce zi?", days)
    add(
        "chat-dc",
        "Mă întrebi [de ce|dc] plec? Am {0}. Ce am?",
        ("febră", "musafiri", "treabă", "antrenament", "programare"),
    )
    add("chat-dc-ask", "[De ce|dc] întârzie {0}? A pierdut trenul. Cine întârzie?", people)
    add(
        "chat-ms",
        "[Mulțumesc|ms] pentru {0}! Pentru ce îți mulțumesc?",
        ("ajutor", "invitație", "sfat", "poze", "răspuns"),
    )
    add("chat-ms-sign", "Mesaj de la {0} — „[Mulțumesc|ms] mult!” Cine a trimis mesajul?", people)
    add("chat-ns", "[Nu știu|nș] ora, dar ne vedem {0}. În ce zi ne vedem?", days)
    add("chat-ns-place", "[Nu știu|nș] adresa exactă, e undeva în {0}. În ce oraș?", towns)
    add(
        "chat-fb",
        "Mă simt [foarte bine|fb] după {0}. După ce mă simt bine?",
        ("înot", "masaj", "somn", "concert", "plimbare"),
    )
    add("chat-bn", "E [bine|bn] la {0}, confirm. Ce oră am confirmat?", times)
    add(
        "chat-bn-arrival",
        "Am ajuns [bine|bn] la {0}. Unde am ajuns?",
        ("hotel", "cabană", "școală", "gară", "aeroport"),
    )
    add(
        "chat-uncertain",
        "Mesajul conține doar „[{0}|{1}]”.",
        [
            ("foarte bine", "fb"),
            ("mulțumesc", "ms"),
            ("de ce", "dc"),
            ("nu știu", "nș"),
            ("pentru", "pt"),
            ("bine", "bn"),
        ],
        "",
        relation="ambiguous",
        note="Unexpanded chat fragment, interpretation uncertain.",
    )

    topic = "contractions"
    add("neg-have", "[Nu am|N-am] găsit {0}. Ce obiect lipsește?", objects)
    add(
        "neg-seen",
        "Pe {0} [nu am|n-am] văzut-o azi. Pe cine nu am văzut?",
        ("Ana", "Bianca", "Oana", "Ioana", "Nadia"),
    )
    add("neg-is", "Tricoul [nu este|nu-i] negru, e {0}. Ce culoare are?", colors)
    add(
        "neg-give",
        "[Nu îi|Nu-i] trimit lui {0} mesajul. Cui nu îi trimit mesajul?",
        ("Dan", "Paul", "Mihai", "Cristian", "Ionuț"),
    )
    add(
        "neg-been",
        "[Nu a|N-a] venit {0}, a venit {1}. În ce zi a venit de fapt?",
        list(zip(days, ("miercuri", "joi", "sâmbătă", "luni", "vineri"), strict=True)),
        "{1}",
    )
    add("and-have", "Am ieșit [și am|și-am] cumpărat {0}. Ce am cumpărat?", objects)
    add(
        "what-have",
        "[Ce ai|Ce-ai] comandat? Am comandat {0}. Ce am comandat?",
        ("pizza", "supă", "suc", "înghețată", "ceai"),
    )
    add("neg-here", "Acum [nu sunt|nu-s] acasă, sunt în {0}. În ce oraș sunt?", towns)
    add("neg-flip", "[N-am|Am] primit {0}. Am primit obiectul?", objects, "[nu|da]", relation="contrast")
    add("neg-flip-is", "{0} [e|nu-i] în autobuz. Este în autobuz?", people, "[da|nu]", relation="contrast")

    topic = "regional"
    add("regional-is", "[Sunt|Îs] {0} scaune în tindă. Câte scaune sunt?", counts)
    add("regional-here", "Eu [sunt|îs] din {0}. Din ce oraș sunt?", towns)
    add("regional-no", "[Ei bine|No], pornim {0}. În ce zi pornim?", days)
    add("regional-no-news", "[Ei|No], ai auzit că vine {0}? Cine vine?", people)
    add(
        "regional-ii",
        "Ceasul [este|îi] pe {0}. Pe ce obiect e ceasul?",
        ("masă", "dulap", "pervaz", "raft", "scaun"),
    )
    add("regional-late", "Trenul [e|îi] în gară de la {0}. De la ce oră?", times)
    add(
        "regional-work",
        "Copiii [sunt|îs] la {0}. Unde sunt copiii?",
        ("bunici", "școală", "scăldat", "joacă", "horă"),
    )

    topic = "numbers"
    integers = [
        ("1.234", "1234"),
        ("4.850", "4850"),
        ("10.070", "10070"),
        ("80.003", "80003"),
        ("125.450", "125450"),
    ]
    decimals = [("1,5", "1,50"), ("12,8", "12,80"), ("0,7", "0,70"), ("4,3", "4,30"), ("20,2", "20,20")]
    add(
        "group-digits",
        "Rezultatul votului este [{0}|{1}] pentru. Câte voturi pentru s-au înregistrat?",
        integers,
        "{1}",
    )
    add(
        "group-space",
        "Contorul arată [{0}|{1}] km. Câți kilometri indică?",
        [(p, p.replace(".", " "), v) for p, v in integers],
        "{2}",
    )
    add("decimal", "Lungimea este de [{0}|{1}] m. Câți metri măsoară?", decimals)
    add(
        "percent",
        "Procentul de reciclare este [{0} la sută|{0}%]. Care este valoarea fără semnul procentual?",
        ("3", "12", "27", "51", "94"),
    )
    add("minus", "Afară sunt [minus |−]{0} grade. Ce temperatură este, în cifre?", counts, "-{0}")
    add(
        "decimal-shift",
        "Volumul este de [{0}|{1}] litri. Câți litri sunt?",
        [("1,2", "12"), ("0,8", "8"), ("2,5", "25"), ("1,7", "17"), ("0,6", "6")],
        "[{0}|{1}]",
        relation="contrast",
    )
    add(
        "separator-uncertain",
        "În raportul [românesc |]fără alte indicații apare valoarea {0}.",
        ("1.250", "4.850", "10.000", "1,234", "5,120"),
        "",
        relation="ambiguous",
        note="Removing the stated locale leaves the separator convention uncertain.",
    )

    topic = "dates"
    dates = [
        ("3", "martie", "03", "2024"),
        ("8", "iulie", "07", "2025"),
        ("12", "noiembrie", "11", "2026"),
        ("23", "mai", "05", "2027"),
        ("30", "iunie", "06", "2028"),
    ]
    calendar = [(d, m, n, y, d.zfill(2)) for d, m, n, y in dates]
    add("calendar-dot", "Data rezervării este [{0} {1} {3}|{4}.{2}.{3}]. Care este ziua lunii?", calendar)
    add("calendar-iso", "Termenul expiră pe [{0} {1} {3}|{3}-{2}-{4}]. Cum se numește luna?", calendar, "{1}")
    add(
        "clock",
        "Deschidem la [{0}|{1}]. La ce oră deschidem, în format HH:MM?",
        [(t, t.replace(":", " h ") + " min") for t in times],
    )
    add(
        "month-swap",
        "Data în format zi/lună/an este [{0}/{1}|{1}/{0}]/2026. Care este ziua lunii?",
        [
            (a, b, str(int(a)), str(int(b)))
            for a, b in [("03", "09"), ("08", "04"), ("10", "12"), ("11", "01"), ("02", "05")]
        ],
        "[{2}|{3}]",
        relation="contrast",
    )
    add(
        "date-uncertain",
        "Pe invitație apare data {0}[ (zi/lună/an)|].",
        ("05/09/27", "02/10/26", "04/07/28", "12/11/29", "08/01/30"),
        "",
        relation="ambiguous",
        note="Day/month order unspecified in the variant.",
    )

    topic = "currency"
    prices = ("4,85", "12,50", "28,99", "50,01", "89,40")
    add("currency-ron", "Biletul costă {0} [lei|RON]. Câți lei costă?", prices)
    add(
        "currency-eur",
        "Avansul este de {0}[ euro| €]. Câți euro sunt necesari?",
        ("22", "157", "320", "850", "1100"),
    )
    add(
        "currency-bani",
        "Reducerea este de [{0} lei și {1} bani|{0},{1} lei]. Cât este reducerea în lei?",
        [("2", "75"), ("3", "25"), ("14", "50"), ("8", "10"), ("9", "99")],
        "{0},{1}",
    )
    add("currency-group", "Bugetul este de [{0},00 lei|{1} RON]. Câți lei sunt în buget?", integers, "{1}")
    add(
        "currency-unit",
        "Factura indică {0} [RON|EUR]. Care este codul monedei?",
        prices,
        "[RON|EUR]",
        relation="contrast",
    )
    add(
        "currency-mixed",
        "Totalul este de [{0} lei|{1} RON]. Care e suma în lei?",
        [(v, v.replace(".", "")) for v in ("1.000,50", "2.300,05", "6.750,85", "9.077,35", "15.000,99")],
        "{1}",
    )
    add(
        "currency-total",
        "Cumpăr {0} caiete cu [prețul de |]{1} [lei bucata|RON/buc]. Câți lei plătesc?",
        [(a, b, a * b) for a, b in [(3, 5), (4, 7), (6, 3), (2, 11), (8, 4)]],
        "{2}",
    )

    topic = "legal"
    add(
        "legal-article",
        "Se aplică [articolul|art.] {0} [alineatul|alin.] ({1}). Ce număr are articolul?",
        [("12", "3"), ("24", "1"), ("305", "2"), ("117", "4"), ("9", "6")],
    )
    add(
        "legal-letter",
        "Trimiterea este la [articolul 3 alineatul (2) litera|art. 3 alin. (2) lit.] {0}). "
        "Ce literă se indică?",
        ("a", "b", "c", "d", "f"),
    )
    add(
        "legal-order",
        "Citați [Ordonanța de urgență a Guvernului|OUG] nr. {0}/{1}. Din ce an este actul?",
        [("17", "2022"), ("31", "2020"), ("3", "2016"), ("49", "2019"), ("112", "2025")],
        "{1}",
    )
    add(
        "legal-law",
        "Dosarul invocă Legea [numărul |nr. ]{0}/2023. Ce număr are legea?",
        ("4", "23", "118", "207", "306"),
    )
    add(
        "legal-deadline",
        "Cererea se depune în [cel mult|cel puțin] {0} zile. Este acesta un termen maxim?",
        counts,
        "[da|nu]",
        relation="contrast",
    )
    add(
        "legal-except",
        "Se aprobă toate cererile[, cu excepția cererii|, inclusiv cererea] {0}. Este aprobată cererea {0}?",
        ("A", "B", "C", "D", "E"),
        "[nu|da]",
        relation="contrast",
    )
    add(
        "legal-negation",
        "Contractul [interzice|permite] {0}. Este permisă acțiunea?",
        ("subînchirierea", "cesiunea", "revânzarea", "copierea", "redistribuirea"),
        "[nu|da]",
        relation="contrast",
    )

    topic = "mixed"
    add("mix-meeting", "[Ședința|Meetingul] cu echipa e la {0}. La ce oră ne întâlnim?", times)
    add(
        "mix-file",
        "[Încarcă fișierul|Fă upload la fișierul] {0}. Cum se numește fișierul?",
        ("raport.csv", "notes.md", "buget_2.xlsx", "plan.pdf", "date.json"),
    )
    add(
        "mix-branch",
        "Lucrez pe [ramura|branch-ul] {0}. Care e numele ramurii?",
        ("main", "fix-32", "release_3", "docs", "staging"),
    )
    add("mix-deadline", "[Termenul-limită|Deadline-ul] este {0}. În ce zi expiră?", days)
    add(
        "mix-retry",
        "[Numărul maxim de reîncercări este {0}|max_retries = {0}]. Câte reîncercări sunt admise?",
        counts,
    )
    add(
        "mix-port",
        "În configurație apare [portul {0}|PORT={0}]. Ce port este setat?",
        ("443", "3000", "8001", "8080", "5001"),
    )
    add(
        "mix-state",
        "În fișier scrie activ = [true|false] pentru {0}. Este activ?",
        ("sunet", "modul", "cache", "filtru", "profil"),
        "[da|nu]",
        relation="contrast",
    )
    add(
        "mix-case",
        "Copiază exact codul „[{0}|{1}]”. Care este codul?",
        [("itemId", "itemID"), ("ro_RO", "ro_ro"), ("VIN", "vin"), ("IaSi", "Iasi"), ("AxB", "AXB")],
        "[{0}|{1}]",
        relation="contrast",
    )

    topic = "names"
    add(
        "name-town",
        "Autocarul spre [{0}|{1}] pleacă la {2}. La ce oră pleacă?",
        [(s, s.translate(PLAIN), t) for s, t in zip(towns, times, strict=True)],
        "{2}",
    )
    add(
        "name-person",
        "[{0}|{1}] a predat {2}. Ce a predat?",
        [
            (s, s.translate(PLAIN), obj)
            for s, obj in zip(("Ștefania", "Șerban", "Mădălina", "Dragoș", "Ionuț"), objects, strict=True)
        ],
        "{2}",
    )
    add(
        "name-street",
        "Adresa este [strada|str.] {0} [numărul|nr.] {1}. Care este numărul?",
        list(
            zip(("Școlii", "Independenței", "Țesătorilor", "Ștefan cel Mare", "Călărași"), counts, strict=True)
        ),
        "{1}",
    )
    add(
        "name-city-short",
        "În mesaj, [{0}|{1}] este orașul gazdă. Care e numele complet al orașului?",
        [
            ("Târgu Mureș", "Tg. Mureș"),
            ("Târgu Jiu", "Tg. Jiu"),
            ("Târgu Neamț", "Tg. Neamț"),
            ("Râmnicu Vâlcea", "Rm. Vâlcea"),
            ("Sfântu Gheorghe", "Sf. Gheorghe"),
        ],
    )
    add(
        "name-switch",
        "Pachetul e pentru [{0}|{1}]. Ce prenume scrie pe colet?",
        [("Ion", "Ioan"), ("Maria", "Marina"), ("Dina", "Diana"), ("Irina", "Ilina"), ("Doru", "Dorin")],
        "[{0}|{1}]",
        relation="contrast",
    )
    add(
        "name-initial",
        "Invitatul se numește [{0}|{1}.] Popescu.",
        [("Dan", "D"), ("Victor", "V"), ("Alexandru", "A"), ("Radu", "R"), ("Mihai", "M")],
        "",
        relation="ambiguous",
        note="The initial does not uniquely identify a given name.",
    )

    topic = "chat"
    add(
        "sms-delay",
        "[Întârzii {0} minute. Te rog să mă aștepți.|intarzii {0} min, pls asteapta-ma 🙏] "
        "Câte minute întârzii?",
        counts,
    )
    add("sms-station", "[Sunt la gară, ajung la|s la gara, ajung la] {0}[.| :)] La ce oră ajung?", times)
    add("chat-reply", "[Răspuns pentru |@]{0}[ — Am trimis poza.|: am trimis poza 👍] Cui îi răspund?", people)
    add(
        "forum-solved",
        "[Problema cu {0} a fost rezolvată.|REZOLVAT: {0} merge acum!] Ce funcționează acum?",
        ("imprimanta", "camera", "tastatura", "aplicația", "rețeaua"),
    )
    add(
        "forum-edit",
        "[Actualizare — Mai sunt|edit: mai sunt] {0} locuri[ disponibile.| libere!!] Câte locuri au rămas?",
        counts,
    )
    add("chat-group", "[Ne întâlnim|ne vedem] {0} [la o cafea.|la cafea ☕] În ce zi ieșim?", days)
    add(
        "sms-address",
        "[Trimite-mi adresa din|da-mi adresa din] {0}[, te rog.| pls!] Ce oraș am menționat?",
        towns,
    )
    add(
        "sms-no",
        "[Vin|Nu vin] la {0}. Confirm că vin?",
        ("film", "meci", "curs", "masă", "repetiții"),
        "[da|nu]",
        relation="contrast",
    )

    topic = "punctuation"
    add("punct-question", "Trenul pleacă la {0}[.|…] La ce oră pleacă[?|?!?]", times)
    add("punct-emoji", "Am primit {0}[.|!!! 🎉] Ce am primit[?|??]", objects)
    add(
        "punct-hyphen",
        "Ruta {0}[-| – ]{1} e închisă. Care este orașul de destinație?",
        list(zip(towns, ("Bacău", "Sibiu", "Cluj-Napoca", "Pitești", "Arad"), strict=True)),
        "{1}",
    )
    add("punct-quotes", 'Pe etichetă scrie [„|"]{0}[”.|".] Ce culoare este indicată?', colors)
    add("punct-dialogue", "[— Cine a venit?\n— {0}.|Cine a venit??? {0}!!!] Cine a venit?", people)
    add("punct-negation", "[Nu, |Nu ]plec {0}. Plec în acea zi?", days, "[da|nu]", relation="contrast")

    topic = "ocr"
    add("ocr-rn", "Progra[m|rn]ul începe la {0}. La ce oră începe programul?", times)
    add("ocr-ell", "Biletu[l|I] este pe numele {0}. Pe ce nume este biletul?", people)
    add("ocr-line", "Docu[mentul|-\nmentul] a sosit {0}. În ce zi a sosit documentul?", days)
    add("ocr-split", "Cen[trul| trul] regional se află în {0}. În ce oraș se află centrul?", towns)
    add("ocr-fuse", "Am primit[ |]{0} colete. Câte colete am primit?", counts)
    add("ocr-zero", "Culoarea este {0}. Ce cul[o|0]are este menționată?", colors)
    add(
        "ocr-digit",
        "Numărul imprimat este [{0}|{1}]. Ce număr se vede?",
        [("18", "13"), ("80", "60"), ("51", "57"), ("99", "89"), ("32", "82")],
        "[{0}|{1}]",
        relation="contrast",
        note="Read the visible digits, do not infer an original scan.",
    )
    add(
        "ocr-unknown",
        "În caseta pentru sumă apare {0}[{1}|?] lei.",
        [("2", "7"), ("3", "4"), ("1", "2"), ("4", "9"), ("7", "1")],
        "",
        relation="ambiguous",
        note="A digit is illegible.",
    )
    return rows


def encode_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode()


def generate(include_pilot=False):
    rows = synthetic()
    return [*pilot(), *rows] if include_pilot else rows
