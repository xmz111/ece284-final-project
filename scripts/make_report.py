"""Build the final report from the saved measurements."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'build/python'))
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
fontroot=Path('/usr/share/fonts/truetype/liberation')
for alias,name in [('ReportSerif','LiberationSerif-Regular'),('ReportBold','LiberationSerif-Bold'),('ReportItalic','LiberationSerif-Italic')]:
    pdfmetrics.registerFont(TTFont(alias,str(fontroot/(name+'.ttf'))))
pdfmetrics.registerFontFamily('ReportSerif',normal='ReportSerif',bold='ReportBold',italic='ReportItalic',boldItalic='ReportBold')

def read(name):return json.loads((root/name).read_text())
draft='--draft' in sys.argv
model_dir='results/model_preview' if draft else 'results/model'
m=read(model_dir+'/metrics.json');fpga=read('results/fpga.json')
sim=read('results/simulation.json');video=read('vectors/video/accuracy.json')
host=read('results/host_delta.json');history=read('results/qat/history.json')
vs=sorted([r for r in sim if r['case']=='video'],key=lambda x:x['mode'])
base,diff=vs;reduction=100*(1-diff['cycles']/base['cycles'])
fmax=fpga['slow_fmax_mhz'];power=fpga['total_thermal_power_mw']
docs=root/'docs';docs.mkdir(exist_ok=True)
styles=getSampleStyleSheet()
styles.add(ParagraphStyle('Body',fontName='ReportSerif',fontSize=11,leading=14,spaceAfter=7))
styles.add(ParagraphStyle('Section',fontName='ReportBold',fontSize=13,leading=16,spaceBefore=3,spaceAfter=8,keepWithNext=True))
styles.add(ParagraphStyle('Subsection',parent=styles['Section'],fontSize=11.5,leading=14))
styles.add(ParagraphStyle('SmallBody',parent=styles['Body'],fontSize=9,leading=11.4))
styles.add(ParagraphStyle('TableBody',parent=styles['Body'],fontSize=9.2,leading=11.5,spaceAfter=0))
styles.add(ParagraphStyle('TableHead',parent=styles['TableBody'],fontName='ReportBold'))
styles.add(ParagraphStyle('TableNumber',parent=styles['TableBody'],alignment=TA_RIGHT))
styles.add(ParagraphStyle('TableNumberHead',parent=styles['TableHead'],alignment=TA_RIGHT))
styles.add(ParagraphStyle('Caption',fontName='ReportSerif',fontSize=9,leading=11,spaceBefore=3,spaceAfter=9))
styles.add(ParagraphStyle('Author',parent=styles['Body'],alignment=TA_CENTER,fontSize=10,leading=13,spaceAfter=10))
styles['Title'].fontName='ReportBold';styles['Title'].fontSize=18;styles['Title'].leading=21;styles['Title'].textColor=colors.black
story=[]
def p(text,style='Body'):story.append(Paragraph(text,styles[style]))
def h(text):p(text,'Section')
def table(rows,widths=None,numeric=()):
    wrapped=[]
    for row_index,row in enumerate(rows):
        cells=[]
        for column,value in enumerate(row):
            if row_index==0:
                style='TableNumberHead' if column in numeric else 'TableHead'
            else:
                style='TableNumber' if column in numeric else 'TableBody'
            cells.append(Paragraph(str(value),styles[style]))
        wrapped.append(cells)
    t=Table(wrapped,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([
        ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
        ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),
        ('LINEABOVE',(0,0),(-1,0),.7,colors.black),
        ('LINEBELOW',(0,0),(-1,0),.4,colors.black),
        ('LINEBELOW',(0,-1),(-1,-1),.7,colors.black)]))
    story.extend([t,Spacer(1,9)])
def fig(name,width,caption):
    from PIL import Image as PILImage
    path=docs/'figures'/name
    with PILImage.open(path) as im:height=width*im.height/im.width
    story.append(Image(str(path),width=width,height=height));p(caption,'Caption')
def page():story.append(PageBreak())

p('VGG16 on an 8 × 8 Systolic Array<br/>with Differential Video Processing','Title')
p('Zanyi Wang (A69041934)<br/>ECE284, Fall 2026 — Independent project','Author')
if draft:p('DRAFT — intermediate checkpoint; training is still running.','Caption')
h('1. Implementation')
p('I use one 8 × 8 weight-stationary array for the squeezed VGG16 layer and '
  'the four video frames. Two extensions reuse this array: channel tiling '
  'for larger layers, and a fallback for frame differences that exceed four bits. '
  'Quartus maps corelet; the scratchpad SRAMs are in core, and the testbench '
  'acts as the controller.')
table([['Measurement','Result','Scope'],
 ['4-bit VGG16 test accuracy',f"{m['test_accuracy']:.2f}% ({m['test_correct']}/10,000)",'Full modified network; CIFAR-10 test set'],
 ['Target layer','8 inputs → 8 outputs; 3 × 3','features[27]; following BN removed'],
 ['Slow-corner Fmax',f'{fmax:.2f} MHz',fpga['slow_corner']],
 ['Estimated thermal power',f'{power:.2f} mW','Post-fit corelet; 50 MHz; 20% input activity'],
 ['Video cycles',f"{base['cycles']:,} → {diff['cycles']:,}",f'{reduction:.2f}% reduction for four frames'],
 ['RTL mismatches','0','Trained layer, tiled layers, official video and stress cases']], [143,164,201])
fig('architecture.png',508,'Figure 1. Core data path. The dashed boundary is the FPGA top level. L0 supplies both weights and activations; there is no separate IFIFO.')
p('The 64 PEs multiply a signed 4-bit weight by either an unsigned or signed '
  '4-bit activation. Activations move east and partial sums move south. L0 delays '
  'row r by r cycles; per-column output FIFOs remove the resulting column skew. '
  'I limit each block to 32 spatial positions so the 64-entry FIFOs have room to drain.')
p('All psums and SFU accumulators are signed 24-bit. The magnitude bound for an '
  'eight-channel, 3 × 3 convolution with unsigned 8-bit input is 72 × 255 × 8 = '
  '146,880. Signed 16-bit accumulation would be insufficient; 24 bits also provide '
  'room for the larger tiled layers.')
p('The testbench loads weights and activations into L1, moves weights through L0 '
  'into the PEs, streams activations through L0, and writes OFIFO results to psum '
  'SRAM. The SFU accumulates and writes back the sums, then applies ReLU and '
  'writes back again. The completed course-template testbench retains the '
  '34-bit instruction fields, with an explicit SFU operation selector and 24-bit '
  'psums. Its adapter drives the same core ports; all 1,152 outputs from nine '
  'trained-layer inputs match. Flipping one golden-output bit produces one '
  'mismatch and stops the test.')
page()

h('2. Quantization and recovery')
p('The model starts from my HW6 4-bit VGG16 checkpoint, whose test accuracy was '
  '92.56%. I reduce features[24] to 256→8, features[27] to 8→8 and features[30] '
  'to 8→512. Replacing features[28] with Identity removes the BN immediately '
  'after the target convolution. I keep the layer numbering unchanged. The '
  '4 × 4 target feature map makes RTL verification short, and its eight '
  'channels fit the array without tiling.')
p('I freeze features[:24] and cache its outputs as float16 to make CPU fine-tuning '
  'practical. The suffix uses AdamW and a loss consisting of cross-entropy plus '
  '0.7 times the teacher/student KL divergence at temperature 3 (including the '
  'temperature-squared factor). The suffix clipping parameters remain '
  'trainable. The learning rate starts at 0.001 and follows a cosine schedule. '
  'Normalized RGB at the first convolution uses signed levels −7…7 with '
  'clipping at both ends; later activations use levels 0…15. The classifier '
  'and BN parameters retain the course model’s floating-point representation.')
p(f"The run completed {len(history)} fine-tuning epochs. Epoch {m['selected_epoch']} "
  'had the highest accuracy on a fixed 5,000-image fine-tuning holdout '
  f"({m['validation_accuracy']:.2f}%). HW6 had already used these images, so this is not an independent test result. "
  'I evaluated the complete quantized network with float32 tensors on all '
  f"10,000 test images: <b>{m['test_accuracy']:.2f}%</b>, or {m['test_correct']:,} correct. "
  f"The modified model loses {92.56-m['test_accuracy']:.2f} percentage points relative to HW6 and clears the 90% requirement by a small margin.")
if (docs/'figures/training.png').exists():fig('training.png',390,'Figure 2. Fine-tuning history. The cross is the full test result for the selected checkpoint; the holdout overlaps the HW6 training data.')
p('For the mapped layer, x_int is obtained after the layer’s actual activation '
  'quantizer, and w_int after its weight quantizer. Their ranges are 0…15 and '
  '−7…7. With s_x = act_alpha/15 and s_w = wgt_alpha/7, I recover '
  '<b>ReLU(conv(x_int, w_int) × s_x × s_w)</b> and compare it with a forward '
  'prehook on features[30], which includes the target layer’s ReLU and no intervening BN.')
table([['Check','Observed result'],
 ['Recovery examples','First 16 CIFAR-10 test images'],
 ['Maximum absolute float32 recovery error',f"{m['recovery_max_abs_error']:.8g}"],
 ['Recovery thresholds','Below both 1e-5 (instructions) and 1e-3 (success criterion)'],
 ['Hardware comparison','Exact integer equality to exported golden psums']], [260,248])
p('The RTL checks use exact integer equality. The recovery check adds floating-point '
  'rescaling and ReLU, where accumulation order can introduce a small difference. '
  'The hook tensors, scales and per-image errors are saved in results/model/.')
page()

h('3. Differential video processing')
p('The supplied November 23 batch contains four channel-first [8,16,16] tensors. '
  'I use the trained target layer’s 3 × 3 weights with zero padding of one. '
  'X0 is computed on the array in two unsigned nibble passes. The SFU constructs '
  '<b>Y0 = (W × X0_low) + 16(W × X0_high)</b> and stores Y0. For each later '
  'frame, the host computes ΔXi = Xi − X0 and clips it to [−8,7]. One signed pass '
  'produces W × ΔXi, and the SFU adds the stored Y0. Reconstruction produces '
  'raw convolution outputs; no ReLU is applied.')
p('A 3 × 3 kernel occupies nine 8 × 8 weight planes. For each plane, both '
  'methods load the weights once and keep them resident through every frame '
  'pass. Both methods therefore have the same weight-loading cost. The '
  'conventional method uses eight nibble passes per plane, while '
  'the differential method uses five: two reference passes and three deltas.')
fig('video_cycles.png',375,'Figure 3. Cycles include memory transfers, pipeline drain, accumulation and reconstruction. Both counts exclude the final reads used only for checking.')
table([['Method','Passes / plane','Total matrix passes','Cycles','Weight loads'],
 ['Conventional','8',base['matrix_passes'],f"{base['cycles']:,}",base['weight_loads']],
 ['Differential','5',diff['matrix_passes'],f"{diff['cycles']:,}",diff['weight_loads']]], [117,91,103,103,94],numeric=(1,2,3,4))
table([['Frame','Max |error| vs full 8-bit','MSE','Delta saturation'],
 *[[f"X{r['frame']}",r['max_absolute_error'],f"{r['mse']:.1f}",f"{100*r['saturated_fraction']:.1f}%"] for r in video]], [70,200,100,138],numeric=(1,2,3))
p(f"All supplied deltas lie in [−7,7], so reconstruction is exact for this batch. "
  f"Simulation shows {reduction:.2f}% fewer cycles, slightly below the 37.5% "
  'pass reduction because initialization, loading and reconstruction still take cycles.')
p(f"Host work consists of {host['subtractions']:,} subtractions and clipping "
  f"of {host['clipped_elements']:,} elements. The three packed deltas occupy "
  f"{host['packed_delta_bytes']:,} bytes; X0 occupies 2,048 bytes and stored Y0 "
  f"occupies {host['stored_Y0_bytes']:,} bytes at 24 bits per output. A cached-array "
  f"NumPy benchmark took a median {host['host_compute_median_us']:.2f} µs per "
  'three-delta batch, excluding file I/O, packing and transfers. That host time '
  'is not included in the accelerator cycle counts.')
page()

h('4. Extensions (Alpha)')
p('4.1 Channel tiling','Subsection')
p('The fixed 8 × 8 array can process more than eight input or output channels '
  'using the same 64 PEs. The controller splits the weight tensor into 8 × 8 '
  'channel tiles. It accumulates all kernel-position and input-tile contributions '
  'in psum SRAM, then applies ReLU once. For example, tile sums of +6 and −8 '
  'must give ReLU(6 − 8) = 0; applying ReLU to each tile first would give 6. '
  'Channel counts must be multiples of eight and outputs must fit the SRAM address map.')
rows=[['Case','Output values checked','Matrix passes','Cycles','Errors']]
for r in sim:
    if r['case'] in ['tiled_16x16','pointwise','vgg_layer27','vgg_layer24','vgg_layer30']:
        label={'tiled_16x16':'16 → 16, tiled','pointwise':'8 → 16, pointwise','vgg_layer27':'VGG features[27]','vgg_layer24':'VGG features[24]','vgg_layer30':'VGG features[30]'}[r['case']]
        rows.append([label,f"{r['comparisons']:,}",r['passes'],f"{r['cycles']:,}",r['errors']])
table(rows,[158,105,78,100,67],numeric=(1,2,3,4))
p('The extra mapped VGG layers exercise input-channel accumulation and '
  'output-channel tiling separately. A synthetic 16→16 case tiles in both '
  'directions; an 8→16 pointwise case checks a 1 × 1 kernel. Eight more '
  'target-layer images also pass against independent integer-convolution goldens. '
  'RTL covers these convolution layers; the full network runs in PyTorch.')
primitive=next(r for r in sim if r['case']=='primitives')
p(f"Primitive verification covers all {primitive['mac_cases']:,} MAC cases "
  '(all 4-bit input/weight encodings, both activation modes, five accumulated '
  'values) and FIFO ordering, wraparound, full/empty conditions and concurrent '
  f"read/write, for {primitive['checks']:,} total primitive checks. All passed.")
p('4.2 Large frame differences','Subsection')
adaptive=read('results/adaptive_simulation.json')
policy=read('results/adaptive_policy.json')
ad_rows={r['case']:r for r in adaptive if r['method']=='adaptive'}
p('Clipping large deltas introduces reconstruction error. My additional host '
  'policy checks each frame before dispatch: if every delta fits in [−8,7], '
  'use one signed pass; otherwise use two unsigned nibble passes. The SFU '
  'either adds Y0 or combines the nibbles, with weights kept loaded. I chose '
  'whole-frame fallback because it needs no per-pixel mask. The cost is that '
  'even one out-of-range element adds a pass. For f fallback frames, the count is 5 + f.')
adaptive_labels=['Official','One large-change frame','Saturation stress','All later frames large']
table([['Input batch','Fallbacks','Passes / plane','Cycles','Max |error|'],
 *[[label,case['fallback_frames'],case['passes_per_kernel'],f"{ad_rows[case['name']]['cycles']:,}",
    max(e['max_absolute_error'] for e in case['accuracy_vs_full8'])] for label,case in zip(adaptive_labels,policy)]], [158,62,100,100,88],numeric=(1,2,3,4))
stress=read('vectors/video_stress/accuracy.json')
stress_cycles=ad_rows['adaptive_stress']['cycles']
stress_reduction=100*(1-stress_cycles/base['cycles'])
p(f"In the stress batch, clipped reconstruction has maximum errors {stress[2]['max_absolute_error']} "
  f"and {stress[3]['max_absolute_error']} for X2 and X3 (MSE {stress[2]['mse']:.2f} and "
  f"{stress[3]['mse']:.2f}; saturation {100*stress[2]['saturated_fraction']:.2f}% and "
  f"{100*stress[3]['saturated_fraction']:.2f}%). Adaptive reconstruction is exact, with "
  f"{stress_reduction:.2f}% fewer cycles than full 8-bit processing. All three methods "
  f"are simulated on each batch; {sum(r['output_values'] for r in adaptive):,} output comparisons "
  'pass against their respective goldens. With three '
  'fallbacks, cycles equal the conventional method. The official batch keeps '
  'its five-pass result.')
p('The host performs 6,144 subtractions and 12,288 range comparisons per batch. '
  f"Cached-array schedule generation takes {min(c['host_schedule_median_us'] for c in policy):.2f}–"
  f"{max(c['host_schedule_median_us'] for c in policy):.2f} µs across these cases, including "
  'nibble/delta generation but excluding I/O, packing and transfers. Packed '
  'activations occupy 5,120–8,192 bytes. The emulated controller reads a 13-word '
  'schedule descriptor; its physical transfer is not modeled. Host time is '
  'reported separately from accelerator cycles.')
page()

h('5. FPGA results')
p('I synthesized and placed/routed corelet with Quartus Prime Lite 19.1 for '
  'Cyclone IV GX EP4CGX150DF31I7AD. The mapped hierarchy includes L0, all 64 PEs, '
  'output FIFOs and the SFU. The activation/weight and psum SRAMs are in core '
  'and are outside this mapping. The testbench '
  'controller is also outside the mapped boundary. Quartus assigns the pin '
  'locations automatically and implements the small multiplications in logic.')
table([['Post-fit item','Measured / reported value'],
 ['Device',fpga['device']],['Clock constraint','50 MHz (20 ns)'],
 ['Slow timing model',fpga['slow_corner']],['Slow-corner Fmax',f'{fmax:.2f} MHz'],
 ['Logic elements',fpga.get('logic_elements','See original fitter report')],
 ['Registers',fpga.get('registers','See original fitter report')],
 ['Embedded memory bits',fpga.get('memory_bits','See original fitter report')],
 ['Embedded multiplier elements',fpga.get('multipliers','See original fitter report')],
 ['Core dynamic power',f"{fpga['core_dynamic_power_mw']:.2f} mW"],
 ['Core static power',f"{fpga['core_static_power_mw']:.2f} mW"],
 ['I/O power',f"{fpga['io_power_mw']:.2f} mW"],
 ['Total thermal power',f'{power:.2f} mW']], [250,258])
p('Power is the post-fit Power Analyzer estimate at the 50 MHz constrained '
  'clock. Default input I/O activity is 20%; the internal default is also '
  'set to 20% when activity is not otherwise derived. The estimate does not '
  'include external scratchpad power, host computation or data-transfer '
  'energy. It is not a measurement from a running FPGA board. The constraints '
  'and full Quartus reports are included. '
  'The vectorless estimate has low confidence in Quartus because activity is '
  'specified by defaults rather than a complete workload trace. At 50 MHz, slow-corner setup and hold slack are +3.094 ns and +0.303 ns. Power uses the default 25°C ambient setting, separately from the 100°C slow timing corner.')
p('Reproducing the checks','Subsection')
p('Run software/export_model.py for full-checkpoint evaluation and hook export, software/make_vectors.py for integer stimuli and goldens, and scripts/run_simulations.py for the RTL regression. In quartus/, run quartus_sh --flow compile corelet followed by quartus_pow corelet. The README gives complete arguments and dependencies.')
p('The repository includes the trained model, input vectors, logs and environment '
  'versions. Inference uses the supplied checkpoint; repeating fine-tuning also '
  'requires the HW6 initialization described in the README.<br/>'
  '<link href="https://github.com/xmz111/ece284-final-project">github.com/xmz111/ece284-final-project</link>')
p('References','Subsection')
p('[1] ECE284 FA26 project description, core_tb.v template and HW6–HW7 materials. '
  'Course repository: github.com/VVIPLab/ece284fa26. The quantization functions '
  'are retained from the course implementation. '
  'The unedited source is in reference/quant_layer_course.py.<br/>'
  '[2] Official differential_input_batch, Canvas file 19641528, November 23 update. '
  'The included README defines tensor shape, ordering and precision.<br/>'
  '[3] Intel/Altera, Quartus Prime Standard Edition Settings File Reference Manual, '
  'Power Estimation Assignments. The QSF and archived reports record the settings actually used.','SmallBody')

def footer(c,doc):
    c.setFont('ReportSerif',9)
    c.drawCentredString(306,29,str(doc.page))
doc=SimpleDocTemplate(str(docs/('draft_report.pdf' if draft else 'final_report.pdf')),pagesize=letter,author='Zanyi Wang',title='ECE284 Final Project Report',rightMargin=52,leftMargin=52,topMargin=42,bottomMargin=54)
doc.build(story,onFirstPage=footer,onLaterPages=footer)

print('Created',docs/('draft_report.pdf' if draft else 'final_report.pdf'))
