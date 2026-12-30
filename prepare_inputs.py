import argparse
import csv
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


def compas(path):
    import pandas as pd
    df = pd.read_csv(path, usecols=['days_b_screening_arrest', 'is_recid', 'c_charge_degree',
                                    'score_text', 'two_year_recid', 'priors_count', 'age_cat', 'race', 'sex'])
    rows = df[df.days_b_screening_arrest.between(-30, 30) & (df.is_recid != -1)
              & (df.c_charge_degree != 'O') & df.score_text.notna() & (df.score_text != 'N/A')]
    frame = pd.DataFrame(dict(Two_yr_Recidivism=rows.two_year_recid,
                              Number_of_Priors=rows.priors_count, score_factor=rows.score_text != 'Low',
                              Age_Above_FourtyFive=rows.age_cat == 'Greater than 45',
                              Age_Below_TwentyFive=rows.age_cat == 'Less than 25',
                              African_American=rows.race == 'African-American', Asian=rows.race == 'Asian',
                              Hispanic=rows.race == 'Hispanic', Native_American=rows.race == 'Native American',
                              Other=rows.race == 'Other', Female=rows.sex == 'Female', Misdemeanor=rows.c_charge_degree == 'M'))
    return frame.astype(int).to_csv(index=False, lineterminator='\n').encode()


def meps(path):
    import pandas as pd
    import numpy as np
    fields = ('REGION AGE SEX RACE MARRY FTSTU ACTDTY HONRDC RTHLTH MNHLTH HIBPDX CHDDX '
              'ANGIDX MIDX OHRTDX STRKDX EMPHDX CHBRON CHOLDX CANCERDX DIABDX JTPAIN ARTHDX '
              'ARTHTYPE ASTHDX ADHDADDX PREGNT WLKLIM ACTLIM SOCLIM COGLIM DFHEAR42 DFSEE42 '
              'ADSMOK42 PCS42 MCS42 K6SUM42 PHQ242 EMPST POVCAT INSCOV UTILIZATION PERWT15F').split()
    names = dict(FTSTU53X='FTSTU', ACTDTY53='ACTDTY', HONRDC53='HONRDC', RTHLTH53='RTHLTH',
                 MNHLTH53='MNHLTH', CHBRON53='CHBRON', JTPAIN53='JTPAIN', PREGNT53='PREGNT',
                 WLKLIM53='WLKLIM', ACTLIM53='ACTLIM', SOCLIM53='SOCLIM', COGLIM53='COGLIM', EMPST53='EMPST',
                 REGION53='REGION', MARRY53X='MARRY', AGE53X='AGE', POVCAT15='POVCAT', INSCOV15='INSCOV')
    visits = 'OBTOTV15 OPTOTV15 ERTOT15 IPNGTD15 HHTOTD15'.split()
    columns = set(fields + visits + 'PANEL HISPANX RACEV2X EDUCYR HIDEG'.split())
    if path.suffix.lower() in ('.zip', '.ssp', '.xpt'):
        def read_transport(stream):
            frames = []
            with pd.read_sas(stream, format='xport', chunksize=1000) as chunks:
                for part in chunks:
                    frames.append(part[[c for c in part if names.get(c, c) in columns]].copy())
            return pd.concat(frames, ignore_index=True).rename(columns=names)

        if path.suffix.lower() == '.zip':
            with ZipFile(path) as archive:
                member = next((m for m in archive.namelist()
                               if Path(m).name.lower() == 'h181.ssp'), None)
                if member is None or archive.getinfo(member).file_size > 400_000_000:
                    raise ValueError("Expected the HC-181 SAS transport ZIP from AHRQ.")
                with archive.open(member) as source:
                    raw = read_transport(source)
        else:
            raw = read_transport(path)
        raw = raw.round({'PCS42': 2, 'MCS42': 2, 'PERWT15F': 6})
    else:
        raw = pd.read_csv(path, usecols=lambda c: names.get(c, c) in columns).rename(columns=names)
    x = raw[(raw.PANEL == 19) & (raw[['REGION', 'AGE', 'MARRY', 'ASTHDX']] >= 0).all(axis=1)].copy()
    cols = ('FTSTU ACTDTY HONRDC RTHLTH MNHLTH HIBPDX CHDDX ANGIDX EDUCYR HIDEG MIDX OHRTDX '
            'STRKDX EMPHDX CHBRON CHOLDX CANCERDX DIABDX JTPAIN ARTHDX ARTHTYPE ASTHDX ADHDADDX '
            'PREGNT WLKLIM ACTLIM SOCLIM COGLIM DFHEAR42 DFSEE42 ADSMOK42 PHQ242 EMPST POVCAT INSCOV').split()
    x = x[(x[cols] >= -1).all(axis=1)].copy()
    x['UTILIZATION'] = (x[visits].sum(axis=1) >= 10).astype(int)
    x['RACE'] = np.where((x.HISPANX == 2) & (x.RACEV2X == 1), 'White', 'Non-White')
    for col in fields:
        if col not in ('RACE', 'PCS42', 'MCS42', 'PERWT15F'):
            x[col] = x[col].astype(int)
    return x[fields].to_csv(index=False, lineterminator='\n').encode()


def credit(path):
    import xlrd
    sheet = xlrd.open_workbook(str(path)).sheet_by_index(0)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    for i in range(sheet.nrows):
        row = sheet.row_values(i)
        writer.writerow(row if i < 2 else [int(a) for a in row])
    return stream.getvalue().encode()


HASHES = {
    'MEPS19.csv': '2c48c1e8fbe7ee0dc4d05e28cc4cd3c3b6bc3d90183cfbbcefc7871c9ff25c98',
    'adult.data': '5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d',
    'adult.test': 'a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05',
    'communities.data': '09e0b5c07eae24c1efab19b2edee05e160e7f5743b6f31e31eec3d73624da2ea',
    'communities.names': '80914f24ab37261fb0fbda7e417cad8001335dadda4a8d702c265601ef8434fc',
    'default_credit_card_clients.csv': 'bf15b02eb5a2c34f01f6d071083ecb7b8f4e803a4280a7ef497903d84c791c48',
    'law_school_clean.csv': '23c1b173f3480beb7afc4957b107a9917dfc4a8dc9d87ea6034ec35222152452',
    'propublica.csv': 'efc28b32b72462af9a07236bfe04b2a9ac07971fad35f87704b2b92bbfe6cf06',
}
DATA = ROOT / "data"
TARGET = {"compas": "propublica.csv", "law": "law_school_clean.csv",
          "meps": "MEPS19.csv", "credit": "default_credit_card_clients.csv"}
SOURCES = {
    "compas": [
        ("https://raw.githubusercontent.com/hanzhaoml/ICLR2020-CFair/master/data/propublica.csv", None),
        ("https://api.github.com/repos/hanzhaoml/ICLR2020-CFair/contents/data/propublica.csv", None),
        ("https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv", compas),
    ],
    "law": [
        ("https://api.github.com/repos/tailequy/fairness_dataset/contents/experiments/data/law_school_clean.csv", None),
        ("https://raw.githubusercontent.com/tailequy/fairness_dataset/main/experiments/data/law_school_clean.csv", None),
    ],
    "meps": [
        ("https://meps.ahrq.gov/mepsweb/data_files/pufs/h181ssp.zip", meps),
        ("https://meps.ahrq.gov/data_files/pufs/h181ssp.zip", meps),
    ],
}


def verify(name, content):
    digest = hashlib.sha256(content).hexdigest()
    if digest != HASHES[name]:
        raise ValueError(f"Unexpected {name} SHA-256 {digest}. Check the source and row order.")


def install(dataset, path, convert):
    name = TARGET[dataset]
    content = convert(path) if convert else path.read_bytes()
    verify(name, content)
    DATA.mkdir(exist_ok=True)
    output = DATA / name
    if output.exists():
        verify(name, output.read_bytes())
    else:
        with output.open("xb") as stream:
            stream.write(content)
    print(name, "OK")


def fetch(dataset):
    name = TARGET[dataset]
    if (DATA / name).exists():
        verify(name, (DATA / name).read_bytes())
        print(name, "already verified")
        return
    errors = []
    with TemporaryDirectory() as tmp:
        for url, convert in SOURCES[dataset]:
            print("Fetching", url, flush=True)
            path = Path(tmp) / url.split("/")[-1]
            try:
                headers = {"User-Agent": "COP-BC dataset preparation"}
                if url.startswith("https://api.github.com/"):
                    headers["Accept"] = "application/vnd.github.raw+json"
                req = Request(url, headers=headers)
                with urlopen(req, timeout=90) as response, path.open("wb") as out:
                    while True:
                        block = response.read(256 * 1024)
                        if not block:
                            break
                        if out.tell() + len(block) > 32_000_000:
                            raise ValueError("Unexpected download size")
                        out.write(block)
                install(dataset, path, convert)
                return
            except Exception as error:
                errors.append(f"{url} ({error})")
    raise RuntimeError("Could not prepare " + name + ". See README.md for local inputs.\n"
                       + "\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", choices=list(SOURCES), nargs="+",
                        help="Fetch selected inputs. Review the AHRQ agreement before using MEPS.")
    parser.add_argument("--compas", type=Path, help="ProPublica compas-scores-two-years.csv")
    parser.add_argument("--law", type=Path, help="Prepared law_school_clean.csv")
    parser.add_argument("--meps", type=Path, help="HC-181 SAS transport ZIP, SSP or exported CSV")
    parser.add_argument("--credit", type=Path, help="Original UCI spreadsheet")
    parser.add_argument("--check", action="store_true", help="Verify all eight files in data/")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.print_help()
        return
    try:
        for key, converter in [("compas", compas), ("law", None), ("meps", meps), ("credit", credit)]:
            path = getattr(args, key)
            if path is not None:
                install(key, path, converter)
        for key in args.fetch or []:
            fetch(key)
        if args.check:
            missing = []
            for name in HASHES:
                if not (DATA / name).is_file():
                    missing.append(name)
                    continue
                verify(name, (DATA / name).read_bytes())
                print(name, "OK")
            if missing:
                parser.error("Missing files: " + ", ".join(missing) + ". See Inputs in README.md.")
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
