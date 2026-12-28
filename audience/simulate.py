"""Makes three monthly deliveries from four data suppliers, a bank's customer file and four kinds of opt-out.

The true person behind every record goes to truth/. Only evaluate.py and the tests read it.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .names import COMMON, DIRECTIONS, FEMALE, MALE, NICK, STREET_TYPES

DELIVERIES = [date(2026, 9, 1), date(2026, 10, 1), date(2026, 11, 1)]
SEND = date(2026, 11, 20)
STATES = {"GA": "30", "CA": "90", "TX": "75", "NY": "10", "OH": "44", "FL": "33"}


def _typo(rng, s: str) -> str:
    if len(s) < 4:
        return s
    i, kind = int(rng.integers(1, len(s) - 1)), rng.integers(3)
    if kind == 0:
        return s[:i] + s[i + 1:]
    if kind == 1:
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s[:i] + chr(65 + int(rng.integers(26))) + s[i + 1:]


class World:
    """People, their homes over time, their emails and phones."""

    def __init__(self, homes: int, rng):
        self.rng = rng
        syl = ["BAR", "KOV", "LIN", "MAR", "DEN", "TOR", "VAL", "SEN", "HOL", "RIC", "GAN", "PET", "OSK", "WIN", "FEL", "DOR", "ZAM", "BEL", "NOR", "TAL"]
        rare = sorted({a + b + c for a in syl for b in ["A", "E", "I", "O", "EN", "ER"] for c in ["SKI", "SON", "MAN", "TO", "WELL", "RA", "NER", "LEY", "DIN", "GER"]})
        stem = ["OAK", "MAPLE", "PEACHTREE", "CEDAR", "LAKE", "HILL", "PARK", "RIVER", "SUNSET", "CHURCH", "MILL", "SPRING", "FOREST", "MEADOW", "WASHINGTON",
                "LINCOLN", "FRANKLIN", "HIGHLAND", "JEFFERSON", "CHESTNUT", "WALNUT", "ELM", "PINE", "WILLOW", "RIDGE"]
        zips = [(st, f"{p}{z:03d}") for st, p in STATES.items() for z in range(100, 100 + max(3, homes // 2500))]
        spare = homes // 3                                       # empty homes for people to move into
        self.homes = []
        for _ in range(homes + spare):
            st, z = zips[rng.integers(len(zips))]
            d = "" if rng.random() < .7 else list(DIRECTIONS)[rng.integers(4)] + " "
            self.homes.append(dict(no=int(rng.integers(1, 2400)), street=f"{d}{stem[rng.integers(len(stem))]} {list(STREET_TYPES)[rng.integers(8)]}",
                                   unit=str(rng.integers(1, 60)) if rng.random() < .22 else "", zip=z, state=st, value=int(rng.lognormal(12.8, .45))))
        self.people, taken = [], homes
        for h in range(homes):
            last = COMMON[min(int(rng.exponential(14)), len(COMMON) - 1)] if rng.random() < .55 else rare[rng.integers(len(rare))]
            adults = int(rng.choice([1, 2, 3], p=[.36, .5, .14]))
            home2 = moved = None
            if rng.random() < .13 and taken < len(self.homes):   # the household moves during the period
                home2, moved, taken = taken, date(2026, 7, 1) + timedelta(int(rng.integers(0, 120))), taken + 1
            base = int(rng.integers(1940, 1990))
            namesake = adults == 3 and rng.random() < .3         # father and son with the same name at the same address
            for k in range(adults):
                male = (k == 0) if adults > 1 else rng.random() < .5
                if k == 2:
                    male = bool(rng.random() < .5) or namesake
                first = (MALE if male else FEMALE)[rng.integers(len(MALE if male else FEMALE))]
                sfx, born = "", base + int(rng.integers(-4, 5))
                if k == 2:
                    born = base + int(rng.integers(20, 32))
                if namesake and k == 2:
                    first, sfx = self.people[-2]["first"], "JR"
                    self.people[-2]["sfx"] = "SR"
                surname = last if k != 1 or rng.random() < .85 else COMMON[rng.integers(len(COMMON))]
                pid = len(self.people)
                mail = f"{first.lower()}{rng.choice(['.', '', '_'])}{surname.lower()}{rng.integers(1, 9999)}@{rng.choice(['gmail.com', 'yahoo.com', 'outlook.com', 'example.net'])}"
                self.people.append(dict(pid=pid, hh=h, first=first, last=surname, sfx=sfx, born=born, male=male, home=h, home2=home2, moved=moved,
                                        phone=f"{rng.integers(200, 989)}{rng.integers(2000000, 9999999)}", email=mail,
                                        maiden=COMMON[rng.integers(len(COMMON))] if not male and rng.random() < .05 else ""))
            if adults > 1 and rng.random() < .3:                 # one landline for the whole home
                for q in self.people[-adults:]:
                    q["phone"] = self.people[-1]["phone"]
            if adults > 1 and rng.random() < .06:                # a couple that shares one email
                self.people[-1]["email"] = self.people[-2]["email"]

    def home_on(self, p, day: date, lag: int = 0) -> dict:
        moved = p["home2"] is not None and p["moved"] + timedelta(lag) <= day
        return self.homes[p["home2"] if moved else p["home"]]

    def first(self, p, nick=.15, typo=.03) -> str:
        f = p["first"]
        if f in NICK and self.rng.random() < nick:
            f = NICK[f][self.rng.integers(len(NICK[f]))]
        return _typo(self.rng, f) if self.rng.random() < typo else f

    def last(self, p, typo=.03) -> str:
        s = p["maiden"] if p["maiden"] and self.rng.random() < .4 else p["last"]
        return _typo(self.rng, s) if self.rng.random() < typo else s

    def line(self, h, mess=.35) -> str:
        """The same address the way different clerks would type it."""
        r, street = self.rng, h["street"]
        if r.random() < mess:
            street = " ".join({**STREET_TYPES, **DIRECTIONS}.get(w, w) for w in street.split())
        if r.random() < .025:
            street = _typo(r, street)
        unit = "" if not h["unit"] or r.random() < .15 else r.choice([" APT ", " UNIT ", " #"]) + h["unit"]
        s = f"{h['no']} {street}{unit}"
        return s.title() if r.random() < .4 else s


def write(out: str | Path, homes: int = 60_000, seed: int = 7) -> dict:
    rng, out = np.random.default_rng(seed), Path(out)
    w, truth = World(homes, rng), []
    P = w.people
    n = len(P)

    def save(source, delivery, rows, people):
        """people: for each row, the list of true persons in it."""
        d = out / "raw" / source
        d.mkdir(parents=True, exist_ok=True)
        rows = [{"record_no": i, **r} for i, r in enumerate(rows)]
        pd.DataFrame(rows).to_csv(d / f"{delivery}.csv", index=False)
        truth.extend((f"{source}|{delivery}|{i}|{k}", pid) for i, ps in enumerate(people) for k, pid in enumerate(ps))

    has = {s: rng.random(n) < share for s, share in dict(atlas=.78, keystone=.62, brightlead=.45, northstar=.7).items()}
    email_opt_in = [date(2025, 1, 1) + timedelta(int(x)) for x in rng.integers(0, 600, n)]
    late = rng.integers(20, 200, n)                              # days until a supplier learns that somebody moved
    for m, day in enumerate(DELIVERIES):
        rows, who = [], []
        for p in P:                                              # Atlas: compiled consumer file, name in one field
            if has["atlas"][p["pid"]] and rng.random() < .96:
                h = w.home_on(p, day, int(late[p["pid"]]))
                sfx = f" {p['sfx']}" if p["sfx"] and rng.random() < .75 else ""
                rows.append(dict(full_name=f"{w.last(p)}{sfx}, {w.first(p)}", address=w.line(h), zip=h["zip"], state=h["state"],
                                 birth_year=p["born"] + int(rng.choice([0, 1, -1], p=[.97, .015, .015])) if rng.random() < .85 else "", phone=p["phone"] if rng.random() < .7 else ""))
                who.append([p["pid"]])
        save("atlas", day, rows, who)

        rows, who = [], []
        for p in P:                                              # Northstar: new movers, old and new address
            if p["home2"] and has["northstar"][p["pid"]] and timedelta(0) <= day - p["moved"] <= timedelta(75):
                a, b = w.homes[p["home"]], w.homes[p["home2"]]
                rows.append(dict(first=w.first(p), last=w.last(p), old_address=w.line(a), old_zip=a["zip"], new_address=w.line(b), new_zip=b["zip"],
                                 state=b["state"], move_date=p["moved"]))
                who.append([p["pid"]])
        save("northstar", day, rows, who)

        rows, who, seen = [], [], {}
        for p in P:                                              # Keystone: property records, couples share one row
            if has["keystone"][p["hh"] % n] and p["born"] < 1996:
                seen.setdefault(p["hh"], []).append(p)
        for ps in seen.values():
            h = w.home_on(ps[0], day, 60)
            pair = [q for q in ps[:2] if q["last"] == ps[0]["last"]]
            names = f"{w.first(pair[0], .05)} & {w.first(pair[1], .05)} {w.last(pair[0])}" if len(pair) == 2 else f"{w.first(pair[0], .05)} {w.last(pair[0])}"
            rows.append(dict(owners=names, property_address=w.line(h), zip=h["zip"], state=h["state"], home_value=h["value"]))
            who.append([q["pid"] for q in pair])
        save("keystone", day, rows, who)

        rows, who = [], []
        for p in P:                                              # Brightlead: emails with a consent date; renames a column in delivery 3
            i = p["pid"]
            if has["brightlead"][i] and email_opt_in[i] <= day and rng.random() < .9:
                h = w.home_on(p, day, 30)
                rows.append({"first_name": w.first(p, .3), "last_name": w.last(p), ("email" if m < 2 else "email_address"): p["email"].upper() if rng.random() < .1 else p["email"],
                             "zip": h["zip"] if rng.random() < .8 else "", "state": h["state"], "opt_in_date": email_opt_in[i]})
                who.append([i])
        save("brightlead", day, rows, who)

    is_customer = rng.random(n) < .12
    rows, who = [], []
    for p in P:
        if is_customer[p["pid"]]:
            h = w.home_on(p, SEND, 45)
            rows.append(dict(first=w.first(p, .05, .01), last=w.last(p, .01), suffix=p["sfx"], birth_year=p["born"], address=w.line(h), zip=h["zip"], state=h["state"],
                             email=p["email"] if rng.random() < .7 else "", phone=p["phone"] if rng.random() < .8 else ""))
            who.append([p["pid"]])
    save("customers", DELIVERIES[-1], rows, who)

    rows, who, opted = [], [], []
    for kind, share, ch in [("mail_preference", .05, "mail"), ("email_unsubscribe", .04, "email"), ("privacy_deletion", .015, "all"), ("deceased", .012, "all")]:
        for i in np.flatnonzero(rng.random(n) < share):
            p = P[i]
            h = w.home_on(p, SEND)
            r = dict(kind=kind, name="", address="", zip="", birth_year="", email="", phone="", received=SEND - timedelta(int(rng.integers(16, 300))))
            if kind != "email_unsubscribe":
                sfx = f" {p['sfx']}" if p["sfx"] and rng.random() < .75 else ""
                r |= dict(name=f"{w.first(p)} {w.last(p)}{sfx}", address=w.line(h), zip=h["zip"])
            if kind == "email_unsubscribe" or (kind == "privacy_deletion" and rng.random() < .8):
                r["email"] = p["email"]
            if kind == "privacy_deletion" and rng.random() < .5:
                r["phone"] = p["phone"]
            if kind == "deceased":
                r["birth_year"] = p["born"]
            rows.append(r)
            who.append([p["pid"]])
            opted.append((int(i), kind, ch))
    save("opt_outs", DELIVERIES[-1], rows, who)

    (out / "truth").mkdir(exist_ok=True)
    pd.DataFrame(truth, columns=["rec_id", "pid"]).to_parquet(out / "truth/records.parquet")
    pd.DataFrame(opted, columns=["pid", "kind", "channel"]).to_parquet(out / "truth/opted.parquet")
    pd.DataFrame([dict(pid=p["pid"], hh=p["hh"], born=p["born"], customer=bool(is_customer[p["pid"]])) for p in P]).to_parquet(out / "truth/people.parquet")
    info = dict(people=n, homes=homes, records=len(truth), opt_outs=len(opted))
    (out / "info.json").write_text(json.dumps(info))
    return info


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="data")
    a.add_argument("--homes", type=int, default=60_000)
    x = a.parse_args()
    print(write(x.out, x.homes))
