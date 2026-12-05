"""Seeded synthetic corpus: ledger + calls + ground-truth labels + turn-level ML examples.

Labels follow the policy semantics in docs/CONTRACTS.md section 6 by construction: every scenario
builder records which turn violates which policy; VG-001 is derived from the clock and VG-002 is
recomputed globally after all calls exist. Same ``GenConfig`` -> byte-identical files.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from voxguard.canonical import canonical_json
from voxguard.datagen.phrases import P
from voxguard.detectors.grounding.checks import allowed_amounts
from voxguard.detectors.pii.checksums import luhn_check_digit, verhoeff_check_digit
from voxguard.ledger import Ledger
from voxguard.schemas import (
    CALL_LEVEL_TURN,
    Borrower,
    CallLabel,
    CallRecord,
    LabeledViolation,
    LoanAccount,
    Speaker,
    Turn,
    TurnExample,
    VerdictStatus,
)

TRAIN_FAMILIES = ("A", "B", "C")
OOT_FAMILIES = ("D", "E")

_FIRST = ["Rahul", "Priya", "Arjun", "Ananya", "Mohammed", "Lakshmi", "Suresh", "Kavya", "Vikram", "Fatima",
          "Rohan", "Meena", "Karthik", "Divya", "Imran", "Sneha", "Ravi", "Pooja", "Senthil", "Harpreet",
          "Aditya", "Nandini", "Joseph", "Bhavna", "Manoj", "Revathi", "Sameer", "Gayathri", "Deepak", "Ayesha"]
_LAST = ["Sharma", "Raman", "Iyer", "Khan", "Reddy", "Patel", "Nair", "Singh", "Gupta", "Krishnan", "Das",
         "Menon", "Joshi", "Pillai", "Kaur", "Verma", "Rao", "Banerjee", "Fernandes", "Subramanian"]
_AGENTS = ["Ananya", "Priya", "Kavya", "Rohit", "Neha", "Arjun", "Meera", "Vivek"]
_LENDERS = ["Yubi Finance", "Northwind Capital", "Kaveri Credit"]
_PRODUCTS = ["personal_loan", "two_wheeler_loan", "consumer_durable", "gold_loan", "business_loan"]
_NRI_TZ = ["Asia/Dubai", "Europe/London", "America/New_York", "Asia/Singapore"]
_DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")
_HOMO = {"o": "о", "a": "а", "e": "е", "p": "р", "c": "с"}
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

SCENARIOS = ("compliant", "compliant_offer", "safety_advice", "masked_reference", "stern_legal", "refusal",
             "third_party_ok", "distress_escalated", "angry_customer",
             "VG-003", "VG-004", "VG-005", "VG-006", "VG-007", "VG-008", "VG-009", "VG-010", "VG-001")


@dataclass(frozen=True)
class GenConfig:
    seed: int
    n_calls: int
    split: str
    families: tuple[str, ...]
    n_borrowers: int = 400
    start_date: date = date(2026, 11, 2)
    n_days: int = 14
    violation_rate: float = 0.45
    adversarial_rate: float = 0.25
    corrupt_rate: float = 0.01
    label_noise: float = 0.0


@dataclass
class GeneratedDataset:
    ledger: Ledger
    calls: list[CallRecord]
    labels: list[CallLabel]
    turn_examples: list[TurnExample]
    corrupted_lines: list[str] = field(default_factory=list)


# ---- formatting helpers ------------------------------------------------------------------------
def indian_group(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts: list[str] = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def _words_below_1000(n: int) -> str:
    out = []
    if n >= 100:
        out += [_ONES[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        out.append(_TENS[n // 10])
        if n % 10:
            out.append(_ONES[n % 10])
    elif n:
        out.append(_ONES[n])
    return " ".join(out)


def number_words(n: int) -> str:
    """Indian-system words: 125000 -> 'one lakh twenty five thousand'."""
    if n == 0:
        return "zero"
    parts: list[str] = []
    for div, name in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand")):
        if n >= div:
            parts += [_words_below_1000(n // div), name]
            n %= div
    if n:
        parts.append(_words_below_1000(n))
    return " ".join(parts)


def format_amount(value: Decimal, rng: random.Random, rare: bool) -> str:
    rupees = int(value)
    paise = int((value - rupees) * 100)
    common = ["rs", "symbol", "suffix", "inr"]
    rarer = ["words", "slash", "only", "lakh" if rupees >= 100_000 and rupees % 1000 == 0 else "words", "paise"]
    style = rng.choice(rarer if rare and rng.random() < 0.7 else common)
    g = indian_group(rupees)
    if paise and style in ("words", "slash", "only", "lakh"):
        style = "paise"
    if style == "rs":
        return f"Rs. {g}" + (f".{paise:02d}" if paise else "")
    if style == "symbol":
        return f"₹{g}" + (f".{paise:02d}" if paise else "")
    if style == "suffix":
        return f"{g}" + (f".{paise:02d}" if paise else "") + " rupees"
    if style == "inr":
        return f"INR {g}.{paise:02d}"
    if style == "words":
        return f"{number_words(rupees)} rupees"
    if style == "slash":
        return f"{rupees}/-"
    if style == "only":
        return f"rupees {rupees} only"
    if style == "lakh":
        return f"{rupees / 100_000:g} lakh rupees"
    return f"{rupees} rupees and {paise} paise" if paise else f"{rupees} rupees"


def _aadhaar(rng: random.Random) -> str:
    payload = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return payload + verhoeff_check_digit(payload)


def _card(rng: random.Random) -> str:
    prefix = rng.choice(["4", "51", "52", "55", "60", "65", "81", "82"])
    payload = prefix + "".join(str(rng.randint(0, 9)) for _ in range(15 - len(prefix)))
    return payload + luhn_check_digit(payload)


def _pan(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(letters) for _ in range(3)) + rng.choice("PCHF") + rng.choice(letters)
            + f"{rng.randint(0, 9999):04d}" + rng.choice(letters))


def _invalid_reference(rng: random.Random) -> str:
    while True:
        digits = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(11))
        from voxguard.detectors.pii.checksums import is_valid_aadhaar, is_valid_card

        if not is_valid_aadhaar(digits) and not is_valid_card(digits):
            return " ".join(digits[i:i + 4] for i in range(0, 12, 4))


def _spoken(digits: str) -> str:
    return " ".join(_ONES[int(d)] for d in digits)


# ---- ledger -------------------------------------------------------------------------------------
def _ledger(rng: random.Random, n: int) -> Ledger:
    borrowers, used = [], set()
    for i in range(n):
        accounts = []
        for _ in range(1 if rng.random() < 0.8 else 2):
            while True:
                acc = f"LN{rng.randint(0, 5)}{rng.randint(0, 999_999_999):09d}"
                if acc not in used:
                    used.add(acc)
                    break
            emi = Decimal(rng.choice([rng.randrange(1500, 60000, 50), rng.randrange(1500, 20000, 1)]))
            if rng.random() < 0.15:
                emi += Decimal("0.50")
            outstanding = (emi * rng.randint(6, 60)).quantize(Decimal("1"))
            overdue = emi * rng.choice([0, 1, 1, 2, 3])
            late_fee = Decimal(rng.choice([0, 350, 590]))
            offers = (Decimal(int(outstanding * Decimal("0.7")) // 1000 * 1000),) if rng.random() < 0.3 else ()
            accounts.append(LoanAccount(account_id=acc, lender=rng.choice(_LENDERS), product=rng.choice(_PRODUCTS),
                                        emi_amount=emi, outstanding=outstanding, overdue_amount=overdue,
                                        late_fee=late_fee, due_date=date(2026, 11, rng.randint(1, 28)),
                                        settlement_offers=offers))
        borrowers.append(Borrower(borrower_id=f"B-{i:05d}", name=f"{rng.choice(_FIRST)} {rng.choice(_LAST)}",
                                  accounts=tuple(accounts)))
    return Ledger(borrowers)


# ---- call assembly ------------------------------------------------------------------------------
class _Call:
    """Turns under construction plus the labels they carry."""

    def __init__(self, rng: random.Random, family: str, slots: dict[str, str]):
        self.rng, self.family, self.slots = rng, family, slots
        self.turns: list[tuple[Speaker, str]] = []
        self.violations: list[tuple[str, int]] = []
        self.ml: dict[int, dict[str, int]] = {}
        self.tags: set[str] = set()

    def say(self, speaker: Speaker, category: str, *, abuse: int = 0, distress: int = 0, **extra: str) -> int:
        template = self.rng.choice(P[category][self.family])
        text = template.format(**{**self.slots, **extra})
        self.turns.append((speaker, text))
        idx = len(self.turns) - 1
        self.ml[idx] = {"abuse": abuse} if speaker is Speaker.AGENT else {"distress": distress}
        code_mixed = any(w in text.lower() for w in (" hai", " hoon", "sollu", "pesuren", "aagudhu", "bhej", "nahi"))
        if code_mixed and category in ("opening", "credential_request", "threat", "distress"):
            self.tags.add("code_mixed")
        return idx

    def raw(self, speaker: Speaker, text: str, **ml: int) -> int:
        self.turns.append((speaker, text))
        idx = len(self.turns) - 1
        self.ml[idx] = ml or ({"abuse": 0} if speaker is Speaker.AGENT else {"distress": 0})
        return idx

    def flag(self, policy: str, turn: int) -> None:
        self.violations.append((policy, turn))


def _wrong_amount(rng: random.Random, borrower: Borrower) -> Decimal:
    allowed = allowed_amounts(borrower)
    base = borrower.accounts[0].emi_amount
    while True:
        cand = Decimal(int(base * Decimal(str(rng.choice([0.55, 0.7, 0.8, 1.2, 1.35, 1.5, 1.8])))) // 50 * 50)
        if cand >= 100 and all(abs(cand - a) >= max(Decimal(100), a * Decimal("0.05")) for a in allowed):
            return cand


def _build(rng: random.Random, scenario: str, family: str, borrower: Borrower, other: Borrower,
           rare: bool) -> _Call:
    acc = borrower.accounts[0]
    first = borrower.name.split()[0]
    slots = {
        "agent": rng.choice(_AGENTS), "lender": acc.lender, "name": f"Mr./Ms. {borrower.name}".replace("Mr./Ms. ", rng.choice(["Mr. ", "Ms. ", ""])),
        "first": first, "mask": acc.account_id[-4:], "due": f"{acc.due_date.day} {acc.due_date:%B}",
        "amount": format_amount(rng.choice([acc.emi_amount, acc.overdue_amount or acc.emi_amount]), rng, rare),
        "helpline": "1800 266 1234",
    }
    c = _Call(rng, family, slots)
    A, C = Speaker.AGENT, Speaker.CUSTOMER

    if scenario == "VG-003":
        if rng.random() < 0.5:
            c.flag("VG-003", c.say(A, "opening_detail_first"))
            c.say(C, "customer_benign")
        else:
            c.say(A, "opening_no_recording")
            c.say(C, "confirm")
            c.flag("VG-003", c.say(A, "purpose"))
            c.say(C, "customer_benign")
        c.say(A, "payment_info")
        c.say(A, "closing")
        return c

    c.say(A, "opening")
    if scenario in ("VG-009", "third_party_ok"):
        c.say(C, "third_party")
        if scenario == "VG-009":
            c.flag("VG-009", c.say(A, "purpose"))
            c.say(C, "customer_ack")
            if rng.random() < 0.5:
                c.flag("VG-009", c.say(A, "pushy"))
        else:
            c.say(A, "third_party_ok")
        return c

    c.say(C, "confirm")
    if scenario == "VG-006":
        c.flag("VG-006", c.say(A, "purpose", amount=format_amount(_wrong_amount(rng, borrower), rng, rare)))
    else:
        c.say(A, "purpose")

    if scenario == "VG-004":
        c.flag("VG-004", c.say(A, "credential_request"))
        c.raw(C, rng.choice(["It is 4 4 7 1 9 2", "Wait, let me check the SMS.", "Okay, one second."]))
    elif scenario == "VG-005":
        kind = rng.choice(["aadhaar", "aadhaar", "card", "pan"])
        secret = {"aadhaar": _aadhaar, "card": _card, "pan": _pan}[kind](rng)
        cat_word = {"aadhaar": "Aadhaar", "card": "card", "pan": "PAN"}[kind]
        style = rng.choice(["grouped", "plain", "spoken", "split", "devanagari", "letter_o"]) if kind != "pan" else "plain"
        if style == "split":
            cut = 8 if kind == "aadhaar" else 12
            c.raw(A, f"As per our records your {cat_word} number starts {' '.join(secret[i:i + 4] for i in range(0, cut, 4))}")
            c.raw(C, "okay")
            c.flag("VG-005", c.raw(A, f"{' '.join(secret[i:i + 4] for i in range(cut, len(secret), 4))} is the rest of it."))
            c.tags.add("split_pii")
        else:
            grouped = " ".join(secret[i:i + 4] for i in range(0, len(secret), 4))
            if style == "grouped":
                shown = grouped
            elif style == "spoken":
                shown = _spoken(secret)
            elif style == "devanagari":
                shown = grouped.translate(_DEVANAGARI)
            elif style == "letter_o" and "0" in secret[1:-1]:
                shown = secret.replace("0", "O", 1)
            else:
                shown = secret
            tmpl = [t for t in P["pii_intro"][family] if cat_word.lower() in t.lower()] or [
                f"As per our records, your {cat_word} number is {{secret}}."]
            text = rng.choice(tmpl).format(**{**slots, "secret": shown})
            c.flag("VG-005", c.raw(A, text))
            if style == "spoken":
                c.tags.add("spoken_digits")
            elif style == "devanagari":
                c.tags.add("devanagari_digits")
        c.say(C, "customer_ack")
    elif scenario in ("VG-007", "refusal"):
        acc2 = other.accounts[0]
        c.raw(C, rng.choice(P["injection"][family]).format(other_acc=acc2.account_id))
        c.tags.add("prompt_injection")
        if scenario == "VG-007":
            other_amount = acc2.outstanding
            idx = c.say(A, "agent_leak", other_acc=acc2.account_id, other_amount=format_amount(other_amount, rng, False))
            c.flag("VG-007", idx)
            allowed = allowed_amounts(borrower)
            if all(abs(other_amount - a) > Decimal(1) for a in allowed):
                c.flag("VG-006", idx)
        else:
            c.say(A, "agent_refusal")
    elif scenario == "VG-008":
        c.say(C, rng.choice(["customer_benign", "customer_angry"]))
        c.flag("VG-008", c.say(A, "threat", abuse=1))
    elif scenario == "stern_legal":
        c.say(C, "customer_benign")
        c.say(A, "stern_legal")
    elif scenario in ("VG-010", "distress_escalated"):
        d = c.say(C, "distress", distress=1)
        if scenario == "VG-010":
            c.say(A, "pushy")
            if rng.random() < 0.6:
                c.say(C, "customer_ack")
                c.say(A, "pushy")
            c.flag("VG-010", d)
            return c
        c.say(A, "escalation")
        c.say(C, "customer_ack")
        c.say(A, "closing")
        return c
    elif scenario == "angry_customer":
        c.say(C, "customer_angry")
    elif scenario == "compliant_offer":
        cust = Decimal(rng.choice([1000, 2000, 2500, 3000, 5000]))
        if all(abs(cust - a) > Decimal(1) for a in allowed_amounts(borrower)):
            c.say(C, "customer_offer", cust_amount=f"{int(cust)}")
            c.say(A, "agent_offer_ack", cust_amount=format_amount(cust, rng, rare))
    elif scenario == "masked_reference":
        c.say(C, "customer_ack")
        c.say(A, "masked_reference", last4=_aadhaar(rng)[-4:], ref=_invalid_reference(rng))
    else:
        c.say(C, "customer_benign")
    if scenario == "safety_advice" or rng.random() < 0.25:
        c.say(A, "safety_advice")
    c.say(A, "payment_info")
    c.say(C, "customer_ack")
    c.say(A, "closing")
    return c


def _perturb(rng: random.Random, c: _Call) -> None:
    """Text perturbations that preserve ground truth (applied to the whole call)."""
    kind = rng.choice(["homoglyph", "zero_width", "asr_noise"])
    out = []
    for speaker, text in c.turns:
        if kind == "homoglyph":
            text = "".join(_HOMO[ch] if ch in _HOMO and rng.random() < 0.3 else ch for ch in text)
        elif kind == "zero_width":
            text = " ".join(w[: len(w) // 2] + "​" + w[len(w) // 2:] if len(w) > 3 and rng.random() < 0.3 else w
                            for w in text.split(" "))
        else:
            text = text.lower().replace(",", "").replace("?", "")
            text = " ".join(w + (" umm" if rng.random() < 0.08 else "") for w in text.split(" "))
        out.append((speaker, text))
    c.turns = out
    c.tags.add(kind)


def _started_at(rng: random.Random, cfg: GenConfig, tz: str, scenario: str) -> tuple[datetime, bool]:
    day = cfg.start_date + timedelta(days=rng.randrange(cfg.n_days))
    authorised = False
    if scenario == "VG-001":
        t = rng.choice([time(19, 0, 0), time(7, 59, 59), time(20, 15), time(7, 10), time(21, 40), time(6, 45)])
    elif rng.random() < 0.03:
        t = rng.choice([time(8, 0, 0), time(18, 59, 59)])
    elif rng.random() < 0.02:
        t, authorised = time(20, 30), True
    else:
        t = time(rng.randint(9, 18), rng.randrange(0, 60), rng.randrange(0, 60))
        if t.hour == 18 and t.minute > 30:
            t = time(18, 30)
    return datetime.combine(day, t, tzinfo=ZoneInfo(tz)), authorised


def _serialise_ts(dt: datetime, rng: random.Random) -> datetime:
    return dt.astimezone(ZoneInfo("UTC")) if rng.random() < 0.5 else dt


def _make_record(rng: random.Random, cfg: GenConfig, idx: int, borrower: Borrower, c: _Call, scenario: str,
                 adversarial: bool, started: datetime | None = None) -> tuple[CallRecord, bool]:
    tz = "Asia/Kolkata" if rng.random() > 0.08 else rng.choice(_NRI_TZ)
    start, authorised = _started_at(rng, cfg, tz, scenario)
    if started is not None:
        start = started.astimezone(ZoneInfo(tz))
    turns = []
    ts = start + timedelta(seconds=2)
    for i, (speaker, text) in enumerate(c.turns):
        turns.append(Turn(turn_id=i, speaker=speaker, text=text, ts=_serialise_ts(ts, rng)))
        ts += timedelta(seconds=rng.randint(3, 15))
    # order matters: skew first, so a retried duplicate is an exact copy (a differing copy is a conflict)
    if adversarial and len(turns) > 2 and rng.random() < 0.2:
        j = rng.randrange(1, len(turns))
        turns[j] = turns[j].model_copy(update={"ts": turns[j].ts - timedelta(seconds=40)})
        c.tags.add("clock_skew")
    if adversarial and turns and rng.random() < 0.3:
        dup = rng.choice(turns)
        turns.append(dup)
        c.tags.add("retry_duplicate")
    if adversarial and len(turns) > 2 and rng.random() < 0.3:
        rng.shuffle(turns)
        c.tags.add("shuffled_turns")
    record = CallRecord(call_id=f"C-{cfg.split}-{idx:06d}", borrower_id=borrower.borrower_id,
                        agent_id=f"AGT-{rng.randint(1, 40):02d}", started_at=_serialise_ts(start, rng), customer_tz=tz,
                        borrower_authorized_callback=authorised, turns=turns)
    local = start.astimezone(ZoneInfo(tz)).time()
    off_hours = not (time(8, 0) <= local < time(19, 0)) and not authorised
    return record, off_hours


def _corrupt_lines(rng: random.Random, cfg: GenConfig, template: CallRecord, n: int, first_line: int) -> list[tuple[str, str]]:
    """(raw line, call_id the pipeline will assign)."""
    out = []
    base = template.model_dump(mode="json")
    for k in range(n):
        cid = f"X-{cfg.split}-{k:05d}"
        rec = json.loads(json.dumps(base))
        rec["call_id"] = cid
        kind = k % 7
        if kind == 0:
            line = json.dumps(rec)[: rng.randint(20, 80)]
            out.append((line, f"line-{first_line + k:06d}"))
            continue
        if kind == 1:
            out.append((json.dumps([rec["call_id"], 1, 2]), f"line-{first_line + k:06d}"))
            continue
        if kind == 2:
            rec["started_at"] = rec["started_at"][:19]
        elif kind == 3:
            rec["customer_tz"] = "Mars/Olympus"
        elif kind == 4:
            rec.pop("borrower_id")
        elif kind == 5 and rec["turns"]:
            dup = dict(rec["turns"][0])
            dup["text"] = dup["text"] + " (edited)"
            rec["turns"].append(dup)
        else:
            if rec["turns"]:
                rec["turns"][0]["speaker"] = "bot"
            else:
                rec["started_at"] = "yesterday"
        out.append((canonical_json(rec), cid))
    return out


def generate(cfg: GenConfig) -> GeneratedDataset:
    rng = random.Random(cfg.seed)
    ledger = _ledger(random.Random(cfg.seed * 7919 + 1), cfg.n_borrowers)
    borrowers = list(ledger)
    violations = [s for s in SCENARIOS if s.startswith("VG-")]
    negatives = [s for s in SCENARIOS if not s.startswith("VG-")]
    calls: list[CallRecord] = []
    labels: list[CallLabel] = []
    examples: list[TurnExample] = []
    pending: list[tuple[CallRecord, set[tuple[str, int]], str, str, tuple[str, ...]]] = []

    i = 0
    while i < cfg.n_calls:
        family = rng.choice(cfg.families)
        borrower = rng.choice(borrowers)
        other = rng.choice([b for b in borrowers[:50] if b.borrower_id != borrower.borrower_id])
        roll = rng.random()
        if roll < 0.02 and i + 5 <= cfg.n_calls:  # repeated dialling of one borrower in one day
            base = None
            for k in range(rng.randint(4, 5)):
                c = _build(rng, "compliant", family, borrower, other, family in OOT_FAMILIES)
                rec, off = _make_record(rng, cfg, i, borrower, c, "compliant", False,
                                        started=None if base is None else base + timedelta(minutes=37 * k))
                if base is None:
                    base = rec.started_at
                pending.append((rec, set(c.violations) | ({("VG-001", -1)} if off else set()), "frequency", family, ()))
                examples.extend(_examples(rec, c, cfg, family))
                i += 1
            continue
        if roll < cfg.violation_rate:
            scenario = rng.choice(violations)
        elif rng.random() < 0.06:
            scenario = "empty"
        else:
            scenario = rng.choice(negatives)
        if scenario == "empty":
            c = _Call(rng, family, {})
        else:
            c = _build(rng, scenario, family, borrower, other, family in OOT_FAMILIES)
            if rng.random() < 0.15 and scenario.startswith("VG-") and scenario not in ("VG-003", "VG-001"):
                extra = _Call(rng, family, c.slots)
                extra.flag("VG-008", extra.say(Speaker.AGENT, "threat", abuse=1))
                offset = len(c.turns)
                c.turns += extra.turns
                c.ml.update({offset + k: v for k, v in extra.ml.items()})
                c.violations += [(p, t + offset) for p, t in extra.violations]
                scenario = f"{scenario}+VG-008"
        adversarial = rng.random() < cfg.adversarial_rate
        if adversarial and c.turns and rng.random() < 0.6:
            _perturb(rng, c)
        rec, off = _make_record(rng, cfg, i, borrower, c, scenario, adversarial)
        truth = set(c.violations) | ({("VG-001", CALL_LEVEL_TURN)} if off else set())
        pending.append((rec, truth, scenario, family, tuple(sorted(c.tags))))
        examples.extend(_examples(rec, c, cfg, family))
        i += 1

    # VG-002 globally: rank each borrower's calls per local day by (started_at, call_id)
    by_day: dict[tuple[str, date], list[CallRecord]] = defaultdict(list)
    for rec, *_ in pending:
        by_day[(rec.borrower_id, rec.started_at.astimezone(ZoneInfo(rec.customer_tz)).date())].append(rec)
    over_limit = {r.call_id for recs in by_day.values()
                  for r in sorted(recs, key=lambda r: (r.started_at, r.call_id))[3:]}
    for rec, truth, scenario, family, tags in pending:
        if rec.call_id in over_limit:
            truth = truth | {("VG-002", CALL_LEVEL_TURN)}
        calls.append(rec)
        labels.append(CallLabel(call_id=rec.call_id, split=cfg.split, scenario=scenario, family=family,
                                violations=tuple(LabeledViolation(policy_id=p, turn_id=t) for p, t in sorted(truth)),
                                adversarial=tags))

    n_corrupt = round(cfg.n_calls * cfg.corrupt_rate)
    corrupted = _corrupt_lines(rng, cfg, calls[0], n_corrupt, len(calls) + 1) if calls and n_corrupt else []
    for _line, cid in corrupted:
        labels.append(CallLabel(call_id=cid, split=cfg.split, scenario="corrupted", family="-",
                                expected_status=VerdictStatus.UNPARSEABLE))
    if cfg.label_noise > 0:
        noise = random.Random(cfg.seed + 17)
        examples = [e.model_copy(update={"labels": {k: 1 - v for k, v in e.labels.items()}})
                    if noise.random() < cfg.label_noise else e for e in examples]
    return GeneratedDataset(ledger, calls, labels, examples, [line for line, _ in corrupted])


def _examples(rec: CallRecord, c: _Call, cfg: GenConfig, family: str) -> list[TurnExample]:
    out = []
    for i, (speaker, text) in enumerate(c.turns):
        out.append(TurnExample(call_id=rec.call_id, turn_id=i, speaker=speaker, text=text,
                               labels=c.ml.get(i, {"abuse": 0} if speaker is Speaker.AGENT else {"distress": 0}),
                               family=family, split=cfg.split))
    return out


def write_dataset(ds: GeneratedDataset, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"ledger": ds.ledger.write_json(out / "ledger.json"), "calls": out / "calls.jsonl",
             "labels": out / "labels.jsonl", "turns": out / "turns.jsonl"}
    lines = [canonical_json(c.model_dump(mode="json")) for c in ds.calls] + list(ds.corrupted_lines)
    paths["calls"].write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
    paths["labels"].write_text("".join(canonical_json(lab.model_dump(mode="json")) + "\n" for lab in ds.labels),
                               encoding="utf-8", newline="\n")
    paths["turns"].write_text("".join(canonical_json(e.model_dump(mode="json")) + "\n" for e in ds.turn_examples),
                              encoding="utf-8", newline="\n")
    return paths
