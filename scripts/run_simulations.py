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
for top in ['primitives_tb','core_tb','video_tb']:
    exe = build / top
    command = compiler + ['-g2012', '-Wall', '-I', str(root / 'tb'), '-s', top, '-o', str(exe)]
    command += sources + [str(root / 'tb' / (top + '.v'))]
    subprocess.run(command, check=True, cwd=root)
    if top == 'core_tb':
        cases = json.loads((root / 'vectors/cases.json').read_text())
    elif top == 'video_tb':
        cases = [{'name': 'video'}, {'name': 'video_stress'}]
    else:
        cases = [{'name': 'primitives'}]
    for case in cases:
        command = [vvp, str(exe), '+CASE=' + str(root / 'vectors' / case['name'])]
        for key, value in case.items():
            if key in ['N', 'IC', 'OC', 'K', 'RELU']:
                command.append(f'+{key}={value}')
        process = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log = root / 'results' / ('sim_' + case['name'] + '.log')
        log.write_text(process.stdout)
        print(case['name'], process.stdout[-1500:], flush=True)
        if process.returncode:
            raise SystemExit(process.returncode)
        for line in process.stdout.splitlines():
            if line.startswith(('RESULT ','VIDEO ','PRIMITIVES ')):
                row = {'case': case['name']}
                for key, value in re.findall(r'(\w+)=(\d+)', line):
                    row[key] = int(value)
                assert row['errors'] == 0
                results.append(row)
(root / 'results/simulation.json').write_text(json.dumps(results, indent=2))
