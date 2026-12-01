"""Extract measurements from the archived Quartus reports, fail on bad timing."""
import json,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
reports=root/'results/fpga_reports'
def summary(name):
    result={}
    for line in (reports/name).read_text().splitlines():
        if ' : ' in line:
            key,value=line.split(' : ',1);result[key.strip()]=value.strip()
    return result
fit=summary('corelet.fit.summary');power=summary('corelet.pow.summary')
assert fit['Fitter Status'].startswith('Successful')
assert power['Power Analyzer Status'].startswith('Successful')
sta=(reports/'corelet.sta.rpt').read_text()
corners=[{'corner':corner.strip(),'fmax_mhz':float(f),'restricted_fmax_mhz':float(r)}
    for corner,f,r in re.findall(r';\s*(Slow [^;\n]+ Model) Fmax Summary\s*;[\s\S]*?;\s*([\d.]+) MHz\s*;\s*([\d.]+) MHz\s*;\s*clk',sta)]
assert len(corners)>=2,corners
slow=min(corners,key=lambda c:c['restricted_fmax_mhz'])
slacks=[{'type':t.strip(),'slack_ns':float(s),'tns_ns':float(n)} for t,s,n in re.findall(
    r'Type\s*:\s*([^\n]+)\nSlack\s*:\s*([-\d.]+)\nTNS\s*:\s*([-\d.]+)',(reports/'corelet.sta.summary').read_text())]
assert slacks and all(s['slack_ns']>=0 for s in slacks),slacks
def firstnum(value):return int(re.search(r'[\d,]+',value).group().replace(',',''))
def mw(key):return float(power[key].split()[0])
data={'device':fit['Device'],'tool':fit['Quartus Prime Version'],'top':'corelet',
    'slow_corner':slow['corner'],'slow_fmax_mhz':slow['restricted_fmax_mhz'],
    'corners':corners,'timing':slacks,'operating_clock_mhz':50,'input_activity_percent':20,
    'internal_default_activity_percent':20,'logic_elements':firstnum(fit['Total logic elements']),
    'registers':firstnum(fit['Total registers']),'memory_bits':firstnum(fit['Total memory bits']),
    'multipliers':firstnum(fit['Embedded Multiplier 9-bit elements']),
    'pins':firstnum(fit['Total pins']),'virtual_pins':firstnum(fit['Total virtual pins']),
    'total_thermal_power_mw':mw('Total Thermal Power Dissipation'),
    'core_dynamic_power_mw':mw('Core Dynamic Thermal Power Dissipation'),
    'core_static_power_mw':mw('Core Static Thermal Power Dissipation'),
    'io_power_mw':mw('I/O Thermal Power Dissipation'),
    'power_confidence':power['Power Estimation Confidence'],
    'scope':'Post-fit estimate; corelet only; automatic pin assignment; excludes L1 SRAM and host'}
(root/'results/fpga.json').write_text(json.dumps(data,indent=2));print(json.dumps(data,indent=2))
