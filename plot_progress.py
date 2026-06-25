import re
import matplotlib.pyplot as plt
import os

log_path = os.path.join(os.path.dirname(__file__), 'log.md')
lines = []
with open(log_path, 'r') as f:
    lines = f.readlines()

# Pattern for data rows: | datetime | hypothesis | val_err | kept? | note |
pattern = re.compile(r"\|\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*([0-9.]+)\s*\|\s*([✅❌-])\s*\|\s*([^|]*)\|")

iterations = []
val_errs = []
kept_flags = []
for i, line in enumerate(lines):
    m = pattern.search(line)
    if m:
        dt, hypo, err, kept, note = m.groups()
        iterations.append(i)  # simple index order
        val_errs.append(float(err))
        kept_flags.append(kept.strip())

plt.figure(figsize=(8,4))
for i, (x, y, k) in enumerate(zip(iterations, val_errs, kept_flags)):
    if k == '✅':
        plt.plot(i, y, 'go')
    elif k == '❌':
        plt.plot(i, y, 'rx')
    else:
        plt.plot(i, y, 'ko')

plt.plot(val_errs, 'b-', label='val_err')
plt.xlabel('Experiment (chronological order)')
plt.ylabel('Validation error')
plt.title('Validation error over experiments')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
output_path = os.path.join(os.path.dirname(__file__), 'val_err_progress.png')
plt.savefig(output_path, dpi=150)
print('Saved plot to', output_path)
