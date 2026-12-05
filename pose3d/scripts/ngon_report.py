"""Tables from the NGON lines (engine/ngon_eval.py) of n-gon kernel logs.

usage: python scripts/ngon_report.py LOG [LOG ...]          (a log may hold several runs: '==== RUN <name>' headers)

Prints one Markdown table per metric: rows = runs, columns = test shapes, plus the NGON_TEMPERATURE summary
(median and max inverse temperature over heads, per block) and the class-wise medoid error of the final evaluation.
"""
import re
import sys
from collections import OrderedDict, defaultdict

KEYS = ("medoid", "ne_med", "axis_med", "R_n", "peak_k", "coverage", "eff_modes", "ring_peak_k", "ring_flatness")


def parse(paths):
    runs = OrderedDict()
    temps = defaultdict(list)
    for path in paths:
        current = path
        for line in open(path, errors="replace"):
            m = re.search(r"==== RUN (\S+)", line)
            if m:
                current = m.group(1)
                continue
            m = re.match(r"^(?:(\S+) )?NGON shape=(\S+) n=(\d+) split=(\S+)(.*)$", line.strip())
            if m:
                name = m.group(1) if m.group(1) and m.group(1) != "NGON" else current
                rec = dict(n=int(m.group(3)), split=m.group(4))
                for k, v in re.findall(r"(\w+)=([-\d.na]+)(?=\s|$)", m.group(5)):
                    try:
                        rec[k] = float(v)
                    except ValueError:
                        pass
                spec = re.search(r"R_1\.\.\d+=\[([^\]]*)\]", m.group(5))
                rec["spectrum"] = [float(x) for x in spec.group(1).split()] if spec else []
                runs.setdefault(name, OrderedDict())[m.group(2)] = rec
                continue
            m = re.match(r"^\s+(pyr\d+|prism\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
            if m and current in runs and m.group(1) in runs[current]:
                runs[current][m.group(1)]["medoid"] = float(m.group(2))     # final evaluation: medoid median error
                continue
            m = re.search(r"NGON_TEMPERATURE (\S+) (.*)$", line)
            if m:
                temps[current].append((m.group(1), [float(x) for x in m.group(2).split()]))
    return runs, temps


def table(runs, key):
    shapes = []
    for r in runs.values():
        shapes += [s for s in r if s not in shapes]
    shapes.sort(key=lambda s: int(re.sub(r"\D", "", s)))
    head = "| run | " + " | ".join(f"{s} ({next(r[s]['split'] for r in runs.values() if s in r)})" for s in shapes) + " |"
    out = [f"**{key}**", "", head, "|---" * (len(shapes) + 1) + "|"]
    for name, r in runs.items():
        cells = []
        for s in shapes:
            v = r.get(s, {}).get(key)
            cells.append("—" if v is None else (f"{int(v)}" if key.endswith("peak_k") else f"{v:.2f}"))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    runs, temps = parse(sys.argv[1:])
    for key in KEYS:
        print(table(runs, key), end="\n\n")
    for name, rows in temps.items():
        import statistics
        print(f"temperatures {name}: " + "; ".join(f"{b.split('.')[-2] if '.' in b else b}: med {statistics.median(s):.0f} max {max(s):.0f}"
                                                  for b, s in rows))


if __name__ == "__main__":
    main()
