"""Map dataset team-ids to UEFA 5-year club coefficients.

For each dataset-season pair we look up each team in the corresponding
kassiesa.net club ranking. Teams that are absent from the top of the
ranking (small clubs with little or no European history) fall back to
the country floor (20% of the country's 5-year total), which is exactly
what UEFA uses for seeding.

Input:  data/coefficients/coeff{2024,2025,2026}.json
Output: data/coefficients/dataset_coefs.json  (dataset_slug -> team_id -> {club, coef})
"""
from __future__ import annotations
import json, re, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "vis" / "datasets"
COEF_DIR = Path(__file__).resolve().parent / "data" / "coefficients"

DATASETS = {
    "ucl-24-25":  "coeff2024.json",
    "uel-24-25":  "coeff2024.json",
    "ucl-25-26":  "coeff2025.json",
    "uel-25-26":  "coeff2025.json",
    "uecl-25-26": "coeff2025.json",
    "ucl-26-27":  "coeff2026.json",
    "uel-26-27":  "coeff2026.json",
    "uecl-26-27": "coeff2026.json",
}

OVERRIDES = {
    "bayern-munich": "Bayern München", "borussia-dortmund": "Dortmund",
    "manchester-city": "Manchester City", "manchester-united": "Manchester United",
    "paris-saint-germain": "Paris Saint-Germain", "psv": "PSV Eindhoven",
    "bod-glimt": "Bodø/Glimt", "bodo-glimt": "Bodø/Glimt",
    "qarabag": "Qarabağ", "athletic-club": "Athletic Bilbao", "athletic-bilbao": "Athletic Bilbao",
    "kairat-almaty": "Kairat Almaty", "kairat": "Kairat Almaty",
    "pafos": "Pafos FC", "eintracht-frankfurt": "Eintracht Frankfurt",
    "olympiacos": "Olympiakos Piraeus", "olympiakos": "Olympiakos Piraeus",
    "union-sg": "Union Saint-Gilloise", "union-saint-gilloise": "Union Saint-Gilloise",
    "sporting-cp": "Sporting Portugal", "sporting-lisbon": "Sporting Portugal",
    "leverkusen": "Bayer Leverkusen", "bayer-leverkusen": "Bayer Leverkusen",
    "internazionale": "Internazionale", "inter": "Internazionale", "inter-milan": "Internazionale",
    "tottenham": "Tottenham Hotspur", "tottenham-hotspur": "Tottenham Hotspur",
    "atletico-madrid": "Atlético Madrid", "atletico-de-madrid": "Atlético Madrid",
    "real-madrid": "Real Madrid", "real-betis": "Real Betis",
    "shakhtar-donetsk": "Shakhtar Donetsk", "shakhtar": "Shakhtar Donetsk",
    "dynamo-kyiv": "Dynamo Kyiv", "slovan-bratislava": "Slovan Bratislava",
    "slavia-praha": "Slavia Praha", "slavia-prague": "Slavia Praha",
    "sparta-prague": "Sparta Praha", "sparta-praha": "Sparta Praha",
    "sturm-graz": "SK Sturm Graz", "red-bull-salzburg": "FC Salzburg", "rb-salzburg": "FC Salzburg",
    "rb-leipzig": "RB Leipzig",
    "young-boys": "BSC Young Boys", "basel": "FC Basel",
    "malmo": "Malmö FF", "malmo-ff": "Malmö FF",
    "aek-athens": "AEK Athens", "aek-larnaca": "AEK Larnaca",
    "midtjylland": "FC Midtjylland", "nordsjaelland": "FC Nordsjælland",
    "copenhagen": "FC København",
    "red-star-belgrade": "Crvena Zvezda",
    "lask": "LASK Linz", "brann": "SK Brann",
    "brighton": "Brighton & Hove Albion", "brighton-hove-albion": "Brighton & Hove Albion",
    "besiktas": "Beşiktaş", "fenerbahce": "Fenerbahçe", "galatasaray": "Galatasaray",
    "trabzonspor": "Trabzonspor", "samsunspor": "Samsunspor",
    "borac-banja-luka": "Borac Banja Luka",
    "hjk": "HJK Helsinki", "hjk-helsinki": "HJK Helsinki", "kups": "KuPS Kuopio",
    "jagiellonia": "Jagiellonia Bialystok", "jagiellonia-biaystok": "Jagiellonia Bialystok",
    "rakow": "Raków Częstochowa", "rakow-czestochowa": "Raków Częstochowa",
    "lech-poznan": "Lech Poznań", "legia-warsaw": "Legia Warszawa",
    "shkendija": "KF Shkëndija", "shelbourne": "Shelbourne",
    "shamrock-rovers": "Shamrock Rovers", "st-patricks": "St. Patrick's Athletic",
    "panathinaikos": "Panathinaikos",
    "if-elfsborg": "IF Elfsborg", "elfsborg": "IF Elfsborg",
    "bk-hacken": "BK Häcken", "hacken": "BK Häcken",
    "mjallby": "Mjällby AIF",
    "hajduk-split": "HNK Hajduk Split", "rijeka": "Rijeka",
    "dinamo-zagreb": "Dinamo Zagreb",
    "sc-freiburg": "SC Freiburg", "freiburg": "SC Freiburg",
    "hoffenheim": "1899 Hoffenheim", "tsg-hoffenheim": "1899 Hoffenheim",
    "stuttgart": "VfB Stuttgart", "vfb-stuttgart": "VfB Stuttgart",
    "mainz": "FSV Mainz 05", "mainz-05": "FSV Mainz 05",
    "sint-truiden": "STVV", "gent": "AA Gent", "anderlecht": "Anderlecht",
    "club-brugge": "Club Brugge",
    "lugano": "Lugano", "thun": "FC Thun",
    "hearts": "Hearts FC", "hearts-of-midlothian": "Hearts FC",
    "aberdeen": "Aberdeen", "rangers": "Rangers",
    "celtic": "Celtic",
    "hapoel-beer-sheva": "Hapoel Be'er Sheva", "maccabi-tel-aviv": "Maccabi Tel Aviv",
    "maccabi-haifa": "Maccabi Haifa",
    "hamrun-spartans": "Ħamrun Spartans",
    "sigma-olomouc": "Sigma Olomouc", "viktoria-plzen": "Viktoria Plzeň", "jablonec": "Jablonec",
    "lincoln-red-imps": "Lincoln Red Imps", "apoel": "APOEL",
    "omonia": "Omonia Nicosia", "omonia-nicosia": "Omonia Nicosia",
    "arsenal": "Arsenal", "chelsea": "Chelsea", "liverpool": "Liverpool",
    "aston-villa": "Aston Villa", "newcastle": "Newcastle United",
    "nottingham-forest": "Nottingham Forest", "crystal-palace": "Crystal Palace",
    "sunderland": "Sunderland", "bournemouth": "AFC Bournemouth",
    "ajax": "Ajax", "feyenoord": "Feyenoord", "az": "AZ Alkmaar",
    "twente": "Twente", "utrecht": "FC Utrecht", "nec": "NEC Nijmegen",
    "atalanta": "Atalanta BC", "napoli": "SSC Napoli", "juventus": "Juventus FC",
    "roma": "AS Roma", "milan": "AC Milan", "bologna": "Bologna FC",
    "fiorentina": "Fiorentina", "lazio": "SS Lazio", "como": "Como",
    "monaco": "AS Monaco", "marseille": "Olympique Marseille",
    "lyon": "Olympique Lyon", "lens": "RC Lens", "lille": "Lille OSC",
    "rennes": "Stade Rennais", "brest": "Stade Brestois",
    "strasbourg": "RC Strasbourg", "porto": "FC Porto", "benfica": "Benfica",
    "braga": "Sporting Braga", "torreense": "SC Torreense",
    "ferencvaros": "Ferencváros", "celta-vigo": "Celta de Vigo",
    "villarreal": "Villarreal", "girona": "Girona FC",
    "real-sociedad": "Real Sociedad", "barcelona": "Barcelona",
    "getafe": "Getafe", "rayo-vallecano": "Rayo Vallecano",
    "ararat-armenia": "Ararat-Armenia", "levski-sofia": "Levski Sofia",
    "cska-sofia": "CSKA Sofia", "ludogorets": "Ludogorets Razgrad",
    "ludogorets-razgrad": "Ludogorets Razgrad",
    "ofi": "OFI Crete F.C.", "lillestrom": "Lillestrøm SK",
    "viking": "Viking FK",
    "kauno-zalgiris": "Kauno Zalgiris", "riga": "RFS Riga",
    "agf": "AGF Aarhus", "inter-club-escaldes": "Inter Club d'Escaldes",
    "egnatia": "Egnatia Rrogozhinë",
    "universitatea-craiova": "Universitatea Craiova",
    "sabah": "Sabah FK", "nice": "OGC Nice", "paok": "PAOK Thessaloniki",
    "lausanne-sport": "Lausanne Sports",
    "iberia-1999": "FC Iberia 1999", "drita": "FC Drita", "celje": "NK Celje",
    "rapid-wien": "SK Rapid Wien",
    "fcsb": "FCSB", "rfs": "RFS Riga",
    "zrinjski-mostar": "Zrinjski Mostar", "zrinjski": "Zrinjski Mostar",
    "vikingur-reykjavik": "Vikingur Reykjavik",
    "breidablik": "Breidablik", "breiablik": "Breidablik",
    "noah": "FC Noah",
    "go-ahead-eagles": "Go Ahead Eagles", "genk": "KRC Genk",
}

# Country floors from the kassiesa country_part column (= 20% of country sum)
# Covers all countries with teams absent from the top-170 list.
COUNTRY_FLOOR = {
    "coeff2024.json": {
        "Italy": 20.062, "England": 23.164, "Spain": 17.897, "Germany": 17.324,
        "France": 13.366, "Portugal": 15.583, "Netherlands": 11.616, "Belgium": 11.100,
        "Norway": 6.983, "Denmark": 6.400, "Turkey": 8.750, "Greece": 8.900,
        "Sweden": 4.750, "Poland": 5.933, "Bulgaria": 4.800,
        "Czechia": 7.21, "Switzerland": 6.595,
    },
    "coeff2025.json": {
        "Italy": 19.446, "England": 23.039, "Spain": 18.890, "Germany": 17.266,
        "France": 14.618, "Portugal": 14.033, "Netherlands": 12.360, "Belgium": 10.550,
        "Norway": 7.937, "Denmark": 6.600, "Turkey": 9.000, "Greece": 10.750,
        "Sweden": 4.400, "Poland": 6.616, "Bulgaria": 4.500,
        "Czechia": 8.82, "Switzerland": 6.725,
    },
    "coeff2026.json": {
        "Italy": 19.989, "England": 23.903, "Spain": 19.409, "Germany": 18.580,
        "France": 16.699, "Portugal": 14.658, "Netherlands": 13.585, "Belgium": 10.799,
        "Norway": 8.247, "Denmark": 6.512, "Turkey": 9.833, "Greece": 12.450,
        "Sweden": 5.200, "Poland": 6.500, "Bulgaria": 4.750,
        "Czechia": 9.705, "Switzerland": 6.94,
    },
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "", s)


def lookup(team_id: str, label: str, coeffs: list[dict]):
    override = OVERRIDES.get(team_id)
    if override:
        for e in coeffs:
            if e["club"] == override:
                return e
    for e in coeffs:
        if e["club"] == label:
            return e
    nl = norm(label)
    for e in coeffs:
        if norm(e["club"]) == nl:
            return e
    for e in coeffs:
        nc = norm(e["club"])
        if min(len(nl), len(nc)) < 6:
            continue
        if nl in nc or nc in nl:
            return e
    return None


def main() -> None:
    cache = {}
    results = {}
    all_missing = []
    for ds_name, coef_file in DATASETS.items():
        if coef_file not in cache:
            cache[coef_file] = json.loads((COEF_DIR / coef_file).read_text())
        coeffs = cache[coef_file]
        d = json.loads((DS_DIR / f"{ds_name}.json").read_text())
        per_team = {}
        for n in d["nodes"]:
            found = lookup(n["id"], n["label"], coeffs)
            if found:
                per_team[n["id"]] = {"club": found["club"], "coef": found["coef"]}
            else:
                floor = COUNTRY_FLOOR.get(coef_file, {}).get(n["country"])
                if floor is not None:
                    per_team[n["id"]] = {"club": f"{n['label']} (country floor)", "coef": floor}
                else:
                    per_team[n["id"]] = None
                    all_missing.append((ds_name, n["id"], n["label"], n["country"]))
        results[ds_name] = per_team
        n_miss = sum(1 for v in per_team.values() if v is None)
        print(f"{ds_name}: {len(per_team)} teams, {n_miss} missing")
    out = COEF_DIR / "dataset_coefs.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nwrote {out}")
    if all_missing:
        print("\nStill missing:")
        for row in all_missing: print("  ", row)


if __name__ == "__main__":
    main()
