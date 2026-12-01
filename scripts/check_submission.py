"""Check that the submitted measurements and artifacts form one consistent run."""
import hashlib,json
from pathlib import Path
import fitz

root=Path(__file__).resolve().parents[1]
def read(name):return json.loads((root/name).read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

model=read('results/model/metrics.json')
assert model['test_count']==10000 and model['test_accuracy']>90
assert model['in_channels']==model['out_channels']==8
assert model['activation_bits']==model['weight_bits']==4
assert model['recovery_max_abs_error']<1e-5
assert sha(root/'checkpoints/vgg16_8x8_4bit.pth')==model['checkpoint_sha256']
recheck=read('results/model_recheck.json')
for key in ['test_correct','test_count','test_accuracy','recovery_max_abs_error']:
    assert recheck[key]==model[key], f'Model recheck differs: {key}'
for name,digest in recheck['source_sha256'].items():
    assert sha(root/name)==digest, f'Model source changed since recheck: {name}'
for name,entry in read('results/input_manifest.json')['files'].items():
    assert sha(root/'data/video'/name)==entry['sha256'],name

sim=read('results/simulation.json')
assert len(sim)==20 and all(r['errors']==0 for r in sim)
assert sim==read('results/simulation_ucsd.json'), 'Local and UCSD regression differ'
template=read('results/template_simulation.json')
assert len(template)==9 and all(r['errors']==0 for r in template)
assert sum(r['comparisons'] for r in template)==1152
assert template==read('results/template_simulation_ucsd.json'), 'Template regression differs on UCSD'
adaptive=read('results/adaptive_simulation.json')
assert len(adaptive)==12 and all(r['errors']==0 for r in adaptive)
assert adaptive==read('results/adaptive_simulation_ucsd.json'), 'Adaptive regression differs on UCSD'
policy=read('results/adaptive_policy.json')
assert [p['fallback_frames'] for p in policy]==[0,1,2,3]
for case in policy:
    rows={r['method']:r for r in adaptive if r['case']==case['name']}
    assert rows['adaptive']['passes_per_kernel']==5+case['fallback_frames']
    assert rows['adaptive']['cycles']<=rows['conventional']['cycles']
    assert all(r['weight_loads']==9 and r['output_values']==8192 for r in rows.values())
    assert all(r['max_absolute_error']==0 and r['mse']==0 for r in case['accuracy_vs_full8'])
video=sorted((r for r in sim if r['case']=='video'),key=lambda r:r['mode'])
assert [r['passes_per_kernel'] for r in video]==[8,5]
assert [r['matrix_passes'] for r in video]==[72,45]
assert all(r['weight_loads']==9 and r['output_values']==8192 for r in video)
assert video[1]['cycles']<video[0]['cycles']
assert all(r['max_absolute_error']==0 and r['mse']==0 for r in read('vectors/video/accuracy.json'))
for case in read('vectors/cases.json'):
    for name in ['input.txt','weight.txt','psum.txt']:
        assert (root/'vectors'/case['name']/name).is_file()

fpga=read('results/fpga.json')
for name,entry in read('results/fpga_source_manifest.json').items():
    assert sha(root/name)==entry['sha256'], f'FPGA source changed: {name}'
assert fpga['device']=='EP4CGX150DF31I7AD' and fpga['top']=='corelet'
assert fpga['input_activity_percent']==20
assert all(r['slack_ns']>=0 for r in fpga['timing'])
for name,count in [('final_report.pdf',5),('poster.pdf',1)]:
    document=fitz.open(root/'docs'/name)
    assert len(document)==count,(name,len(document))
    text=''.join(page.get_text() for page in document)
    assert 'DRAFT' not in text
    assert f"{model['test_accuracy']:.2f}%" in text
    assert f"{fpga['slow_fmax_mhz']:.2f} MHz" in text
assert (root/'docs/progress_report.pdf').is_file()
assert (root/'docs/presentation_notes.txt').is_file()

github=read('results/github_submission.json')
pending=['Record and email the 3.5-minute video link and poster PDF by December 3, 12:20 PM (UCSD class time)','Canvas submission']
if github['private']:
    pending.insert(0,'Course staff must accept GitHub invitations')

summary={
    'test_accuracy':model['test_accuracy'],
    'recovery_max_absolute_error':model['recovery_max_abs_error'],
    'rtl_errors':0,
    'integer_output_comparisons':sum(r.get('comparisons',r.get('output_values',0)) for r in sim),
    'primitive_checks':next(r['checks'] for r in sim if r['case']=='primitives'),
    'template_output_comparisons':sum(r['comparisons'] for r in template),
    'template_errors':0,
    'adaptive_output_comparisons':sum(r['output_values'] for r in adaptive),
    'adaptive_errors':0,
    'slow_fmax_mhz':fpga['slow_fmax_mhz'],
    'estimated_total_power_mw':fpga['total_thermal_power_mw'],
    'video_cycle_reduction_percent':100*(1-video[1]['cycles']/video[0]['cycles']),
    'report_pages':5,
    'simulators':['Icarus Verilog 12.0 (local)','Icarus Verilog 10.2 (UCSD)'],
    'github':github,
    'external_pending':pending
}
(root/'results/submission_checks.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
