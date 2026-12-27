"""Condense the console logs of the run scripts for release: drop progress bars, replace the working folder.

A raw console log is almost entirely tqdm progress output (one line per generation call). This script keeps every
other line (library warnings, engine configuration, the running accuracy printed every ten questions, the final
result) and replaces the absolute path of the working folder by $WORK and of the home folder by $HOME. The logs
contain no prompt or passage text.

Usage (from the repository root):  python -I analysis/condense_logs.py
Environment: RAW_OUTPUTS (default raw_outputs). Reads
    $RAW_OUTPUTS/pod_run/out/*.log                  short-form runs on the rented GPUs   -> outputs/logs/
    $RAW_OUTPUTS/pod_run/longform/out/*.log         long-form (ASQA) runs                -> outputs/logs/longform_*
    $RAW_OUTPUTS/pod_run/longform/out/status.txt    start, end, memory fraction and cache blocks of each of them
    $RAW_OUTPUTS/pod_run/pod1_records/{setup.log,status.txt,status_history.txt}          -> outputs/logs/rented_gpu_*
    $RAW_OUTPUTS/pod_run/longform13b/out/*.log, status_pod*.txt   13B ASQA runs          -> outputs/logs/longform13b_*
    $RAW_OUTPUTS/pod_run/pod13b_records/setup_pod0.log            their setup            -> outputs/logs/rented_gpu_13b_setup.log
    $RAW_OUTPUTS/pod_run/replication13b/<arm>/out/pubhealth_13b_*.log, status.txt        -> outputs/logs/replication13b_<arm>_*
    $RAW_OUTPUTS/pod_run/extra_controls/run*/*.log  the extra controls                   -> outputs/logs/extra_controls_*
ONLY=<regular expression> condenses only the logs whose output name matches.
The working folder is recognised by its name, selfrag-repro, whatever its parent folder was.
"""
import glob, os, re

RAW = os.environ.get("RAW_OUTPUTS", "raw_outputs")
WORK = re.compile(r"/[^\s:'\"=]*?/selfrag-repro")  # absolute path of the working folder on the run machine
HOME = re.compile(r"/(?:root|home/[^/\s]+)(?=/)")  # home folder of the run machine's account
DST = os.path.join("outputs", "logs")


def condense(f, dst):
    lines = re.split(r"[\r\n]+", open(f, errors="replace").read())
    keep = [HOME.sub("$HOME", WORK.sub("$WORK", l.rstrip())) for l in lines
            if l.strip() and not l.startswith("Processed prompts") and not re.fullmatch(r"\d+it \[[^\]]*\]", l.strip())
            and not l.startswith("Fetching ")]
    text = "\n".join(keep) + "\n"
    assert not re.search(r"/(?:root|home|Users|mnt)/", text), f"absolute path left in {f}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w").write(text)
    print(f"{os.path.relpath(dst, DST)}: {len(lines)} lines -> {len(keep)}")


ONLY = re.compile(os.environ.get("ONLY", ""))   # optional: condense only the logs whose name matches


def run(f, dst):
    if os.path.exists(f) and ONLY.search(os.path.basename(dst)):
        condense(f, dst)


for f in sorted(glob.glob(os.path.join(RAW, "pod_run", "out", "*.log"))):
    run(f, os.path.join(DST, os.path.basename(f)))
for f in sorted(glob.glob(os.path.join(RAW, "pod_run", "longform", "out", "*.log"))) + [os.path.join(RAW, "pod_run", "longform", "out", "status.txt")]:
    run(f, os.path.join(DST, "longform_" + os.path.basename(f)))
for name in ("setup.log", "status.txt", "status_history.txt"):
    run(os.path.join(RAW, "pod_run", "pod1_records", name), os.path.join(DST, "rented_gpu_" + name))
# the 13B runs of 2026-12-25: ASQA logs and status lines, and the setup log of the first of the five machines
for f in sorted(glob.glob(os.path.join(RAW, "pod_run", "longform13b", "out", "*.log")) + glob.glob(os.path.join(RAW, "pod_run", "longform13b", "out", "status_pod*.txt"))):
    run(f, os.path.join(DST, "longform13b_" + os.path.basename(f)))
run(os.path.join(RAW, "pod_run", "pod13b_records", "setup_pod0.log"), os.path.join(DST, "rented_gpu_13b_setup.log"))
# 13B on PubHealth, controls of 2026-12-25: the full runs' logs and each machine's status lines
for arm in ("control_pinned_h100", "control_pinned_a100", "control_pinned_l40s", "arm2", "noret"):
    d = os.path.join(RAW, "pod_run", "replication13b", arm, "out")
    for f in sorted(glob.glob(os.path.join(d, "pubhealth_13b_*.log"))) + [os.path.join(d, "status.txt")]:
        if "first40" not in f:
            run(f, os.path.join(DST, "replication13b_%s_%s" % (arm, os.path.basename(f))))
# extra controls: four no-retrieval runs, the two-GPU attempt, the run at another cache size, the unmodified long-form script
for f in sorted(glob.glob(os.path.join(RAW, "pod_run", "extra_controls", "run*", "*.log"))):
    run(f, os.path.join(DST, "extra_controls_" + os.path.basename(f)))


# the 178 baseline runs: one file with the condensed console log of every run, and the setup log of their machine
def condense_baselines(dst):
    """Console logs of the baseline runs (RAW/baselines/runs/<run>/run.log), one section per run in the order of the
    run names. Dropped: progress bars. Rewritten: the rented machine's folders (as $BL, $TOOLS and $HOME) and the
    serial identifiers of its GPUs."""
    runs = os.path.join(RAW, "baselines", "runs")
    out = []
    for run in sorted(os.listdir(runs)):
        p = os.path.join(runs, run, "run.log")
        if not os.path.exists(p):
            continue
        lines = re.split(r"[\r\n]+", open(p, errors="replace").read())
        keep = [l.rstrip() for l in lines if l.strip() and not l.startswith("Processed prompts") and not re.match(r"\s*\d+%\|", l)
                and not re.fullmatch(r"\d+it \[[^\]]*\]", l.strip()) and not l.startswith("Fetching ")]
        out.append("===== %s (%d lines of %d kept)\n%s" % (run, len(keep), len(lines), "\n".join(scrub_machine(l) for l in keep)))
    text = "\n\n".join(out) + "\n"
    assert not re.search(r"/(?:root|home|Users|mnt)/", text) and not re.search(r"GPU-[0-9a-f]{8}-", text)
    open(dst, "w").write(text)
    print("%s: %d runs" % (os.path.relpath(dst, DST), len(out)))


def scrub_machine(l):
    l = l.replace("/root/bl", "$BL").replace("/root/x", "$TOOLS")
    l = re.sub(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "GPU-(serial identifier removed)", l)
    return HOME.sub("$HOME", l)


if os.path.isdir(os.path.join(RAW, "baselines", "runs")) and ONLY.search("baseline_console_logs.txt"):
    condense_baselines(os.path.join(DST, "baseline_console_logs.txt"))
setup = os.path.join(RAW, "baselines", "records", "pod_a", "setup.log")
if os.path.exists(setup) and ONLY.search("baseline_machine_setup.log"):
    text = "\n".join(scrub_machine(l.rstrip()) for l in open(setup, errors="replace").read().split("\n"))
    assert not re.search(r"/(?:root|home|Users|mnt)/", text) and not re.search(r"GPU-[0-9a-f]{8}-", text)
    open(os.path.join(DST, "baseline_machine_setup.log"), "w").write(text)
    print("baseline_machine_setup.log")
