"""Section 3.1 and Appendix A: the time stamps stored inside eval_data.zip.

Each member of the archive carries a local time (the DOS field) and a universal time (extra field 0x5455). Their
difference is the UTC offset of the machine that built the archive. The script prints both for every member.

    DATA_DIR=data python -I analysis/archive_timestamps.py > outputs/tables/archive_timestamps.txt

The commit time printed at the end is typed in from the history of the official repository (commit 1e50917, the
first whose README contains the link to the archive); the script does not read that repository.
"""
import datetime, os, struct, sys, zipfile

DATA_DIR = os.environ.get("DATA_DIR", "data")
COMMIT_UTC = datetime.datetime(2023, 10, 18, 23, 50, 9)   # 2023-10-18 16:50:09 -0700


def main():
    for z in (os.path.join(DATA_DIR, "selfrag_eval_mirror", "eval_data.zip"), os.path.join(DATA_DIR, "eval_data.zip")):
        if os.path.exists(z):
            break
    else:
        sys.exit("eval_data.zip not found under DATA_DIR (see docs/reproducing.md, 'Data')")
    print("member | local time stored | universal time stored | implied UTC offset (hours) | system that wrote the entry (3 = Unix)")
    latest = None
    for i in zipfile.ZipFile(z).infolist():
        ex, p, ut = i.extra, 0, None
        while p + 4 <= len(ex):
            hid, sz = struct.unpack("<HH", ex[p:p + 4])
            if hid == 0x5455 and sz >= 5:
                ut = struct.unpack("<I", ex[p + 5:p + 9])[0]
            p += 4 + sz
        local = datetime.datetime(*i.date_time)
        utc = datetime.datetime.fromtimestamp(ut, datetime.timezone.utc).replace(tzinfo=None) if ut else None
        off = round((local - utc).total_seconds() / 3600, 2) if utc else None
        print(f"{i.filename} | {local} | {utc} | {off} | {i.create_system}")
        if utc and not i.filename.endswith("/"):
            latest = utc if latest is None or utc > latest else latest
    print(f"latest data file: {latest} UT; commit that added the link to the README: {COMMIT_UTC} UT (typed in); "
          f"difference {COMMIT_UTC - latest}")


if __name__ == "__main__":
    main()
