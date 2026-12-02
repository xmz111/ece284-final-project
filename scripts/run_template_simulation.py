"""Run the completed course-template entry against trained-layer vectors."""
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

exe = build / 'core_template_tb'
sources = sorted((root / 'rtl').glob('*.v')) + [root / 'tb/core_template_adapter.v', root / 'tb/core_template_tb.v']
command = compiler + ['-g2012', '-Wall', '-s', 'core_template_tb', '-o', str(exe)]
command += [str(p) for p in sources]
subprocess.run(command, check=True, cwd=root)
results = []
cases = json.loads((root / 'vectors/cases.json').read_text())
for case in cases:
    if case['name'] != 'vgg_layer27' and not case['name'].startswith('vgg27_image'):
        continue
    command = [vvp, str(exe), '+CASE=' + str(root / 'vectors' / case['name'])]
    for key, value in case.items():
        if key in ['N', 'K', 'RELU']:
            command.append(f'+{key}={value}')
    if case['name'] == 'vgg_layer27':
        command.append('+TRACE')
    process = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (root / 'results' / ('sim_template_' + case['name'] + '.log')).write_text(process.stdout)
    print(case['name'], process.stdout.strip(), flush=True)
    if process.returncode:
        raise SystemExit(process.returncode)
    lines = [line for line in process.stdout.splitlines() if line.startswith('TEMPLATE_RESULT ')]
    assert len(lines) == 1, process.stdout
    row = {'case': case['name']}
    for key, value in re.findall(r'(\w+)=(\d+)', lines[0]):
        row[key] = int(value)
    assert row['errors'] == 0 and row['comparisons'] == case['N']*8, row
    results.append(row)
assert len(results) == 9
(root / 'results/template_simulation.json').write_text(json.dumps(results, indent=2) + '\n')
