import json,re,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
build=root/'build';build.mkdir(exist_ok=True)
iv=shutil.which('iverilog')
if iv:compiler=[iv];vvp=shutil.which('vvp')
else:
    tool=build/'iverilog/usr'
    compiler=[str(tool/'bin/iverilog'),'-B',str(tool/'lib/x86_64-linux-gnu/ivl')]
    vvp=str(tool/'bin/vvp')
sources=[str(p) for p in sorted((root/'rtl').glob('*.v'))]
results=[]
for top in ['primitives_tb','core_tb','video_tb']:
    exe=build/top
    subprocess.run(compiler+['-g2012','-Wall','-I',str(root/'tb'),'-s',top,'-o',str(exe)]+sources+[str(root/'tb'/(top+'.v'))],check=True,cwd=root)
    if top=='core_tb':cases=json.loads((root/'vectors/cases.json').read_text())
    elif top=='video_tb':cases=[{'name':'video'},{'name':'video_stress'}]
    else:cases=[{'name':'primitives'}]
    for case in cases:
        command=[vvp,str(exe),'+CASE='+str(root/'vectors'/case['name'])]
        command+=['+%s=%s'%(k,v) for k,v in case.items() if k in ['N','IC','OC','K','RELU']]
        process=subprocess.run(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        log=root/'results'/('sim_'+case['name']+'.log');log.write_text(process.stdout)
        print(case['name'],process.stdout[-1500:],flush=True)
        if process.returncode:raise SystemExit(process.returncode)
        for line in process.stdout.splitlines():
            if line.startswith(('RESULT ','VIDEO ','PRIMITIVES ')):
                row={'case':case['name']};row.update({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)})
                assert row['errors']==0;results.append(row)
(root/'results/simulation.json').write_text(json.dumps(results,indent=2))
