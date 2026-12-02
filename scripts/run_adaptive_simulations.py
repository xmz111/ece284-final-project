"""Compare full-8, clipped delta and exact adaptive policies on the same core."""
import json
import re
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
build = root / 'build'
build.mkdir(exist_ok=True)
iv = shutil.which('iverilog')
if iv:
    compiler = [iv]
    vvp = shutil.which('vvp')
else:
    tool = build / 'iverilog/usr'
    compiler = [str(tool / 'bin/iverilog'), '-B', str(tool / 'lib/x86_64-linux-gnu/ivl')]
    vvp = str(tool / 'bin/vvp')

sources = [str(p) for p in sorted((root / 'rtl').glob('*.v'))]
results = []
cases = json.loads((root / 'results/adaptive_policy.json').read_text())
for top in ['video_tb', 'adaptive_video_tb']:
    exe = build / top
    command = compiler + ['-g2012', '-Wall', '-I', str(root / 'tb'), '-s', top, '-o', str(exe)]
    command += sources + [str(root / 'tb' / (top + '.v'))]
    subprocess.run(command, check=True, cwd=root)
    for case in cases:
        command = [vvp, str(exe), '+CASE=' + str(root / 'vectors' / case['name'])]
        run = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (root / 'results' / f"sim_{case['name']}_{top}.log").write_text(run.stdout)
        print(case['name'], run.stdout.strip(), flush=True)
        run.check_returncode()
        rows = []
        for line in run.stdout.splitlines():
            if not line.startswith(('VIDEO ', 'ADAPTIVE ')):
                continue
            row = {'case': case['name'], 'method': 'adaptive' if top == 'adaptive_video_tb' else 'conventional'}
            for key, value in re.findall(r'(\w+)=(\d+)', line):
                row[key] = int(value)
            if row.get('mode') == 1:
                row['method'] = 'clipped_delta'
            assert row['errors'] == 0 and row['weight_loads'] == 9 and row['output_values'] == 8192
            if row['method'] == 'adaptive':
                assert row['passes_per_kernel'] == case['passes_per_kernel']
                assert row['fallback_frames'] == case['fallback_frames']
            rows.append(row)
        assert len(rows) == (1 if top == 'adaptive_video_tb' else 2)
        results.extend(rows)
for case in cases:
    rows = {r['method']: r for r in results if r['case'] == case['name']}
    assert rows['adaptive']['cycles'] <= rows['conventional']['cycles']
    if case['fallback_frames'] == 0:
        assert rows['adaptive']['cycles'] == rows['clipped_delta']['cycles']
    if case['fallback_frames'] == 3:
        assert rows['adaptive']['cycles'] == rows['conventional']['cycles']
(root / 'results/adaptive_simulation.json').write_text(json.dumps(results, indent=2) + '\n')
