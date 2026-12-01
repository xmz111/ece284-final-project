"""Build the report and poster from measured JSON results."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'build/python'))
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
fontroot=Path('/usr/share/fonts/truetype/liberation')
for alias,name in [('Times-Roman','LiberationSerif-Regular'),('Times-Bold','LiberationSerif-Bold'),('Helvetica','LiberationSans-Regular'),('Helvetica-Bold','LiberationSans-Bold')]:
    pdfmetrics.registerFont(TTFont(alias,str(fontroot/(name+'.ttf'))))
pdfmetrics.registerFontFamily('Times-Roman',normal='Times-Roman',bold='Times-Bold',italic='Times-Roman',boldItalic='Times-Bold')
pdfmetrics.registerFontFamily('Helvetica',normal='Helvetica',bold='Helvetica-Bold',italic='Helvetica',boldItalic='Helvetica-Bold')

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
navy=colors.HexColor('#16324f');teal=colors.HexColor('#087e8b')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle('Body',fontName='Times-Roman',fontSize=10.4,leading=13.8,spaceAfter=7))
styles.add(ParagraphStyle('Section',fontName='Helvetica-Bold',fontSize=13.5,leading=16,spaceAfter=9,textColor=navy))
styles.add(ParagraphStyle('SmallBody',parent=styles['Body'],fontSize=8.5,leading=11))
styles.add(ParagraphStyle('Caption',fontName='Helvetica',fontSize=8.3,leading=10.5,spaceAfter=8,textColor=colors.HexColor('#444444')))
styles['Title'].fontName='Helvetica-Bold';styles['Title'].fontSize=20;styles['Title'].leading=24;styles['Title'].textColor=navy
story=[]
def p(text,style='Body'):story.append(Paragraph(text,styles[style]))
def h(text):p(text,'Section')
def table(rows,widths=None):
    wrapped=[[Paragraph(str(v),styles['SmallBody']) for v in row] for row in rows]
    t=Table(wrapped,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eff4')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
        ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),
        ('LINEBELOW',(0,0),(-1,0),.7,navy),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#cccccc'))]))
    story.extend([t,Spacer(1,9)])
def fig(name,width,caption):
    from PIL import Image as PILImage
    path=docs/'figures'/name
    with PILImage.open(path) as im:height=width*im.height/im.width
    story.append(Image(str(path),width=width,height=height));p(caption,'Caption')
def page():story.append(PageBreak())

p('VGG16 on an 8 × 8 Systolic Array<br/>with Differential Video Processing','Title')
p('Zanyi Wang · A69041934 · ECE284 FA26 · Independent project','Caption')
if draft:p('DRAFT — intermediate checkpoint; training is still running.','Caption')
h('1. Design and measured results')
p('I implemented a weight-stationary core that runs the squeezed VGG16 layer, '
  'reuses its weights across video-frame passes, and handles larger channel counts '
  'through input/output tiling. The hardware boundary is corelet; core adds the '
  'behavioral scratchpad memories, and the testbench provides the controller.')
table([['Measurement','Result','Scope'],
 ['4-bit VGG16 test accuracy',f"{m['test_accuracy']:.2f}% ({m['test_correct']}/10,000)",'Full modified network; CIFAR-10 test set'],
 ['Target layer','8 inputs → 8 outputs; 3 × 3','features[27]; following BN removed'],
 ['Slow-corner Fmax',f'{fmax:.2f} MHz',fpga['slow_corner']],
 ['Estimated thermal power',f'{power:.2f} mW','Post-fit corelet; 50 MHz; 20% input activity'],
 ['Video cycles',f"{base['cycles']:,} → {diff['cycles']:,}",f'{reduction:.2f}% reduction for four frames'],
 ['RTL mismatches','0','Trained layer, tiled layers, official video and stress cases']], [143,164,201])
fig('architecture.png',508,'Figure 1. Data paths inside and outside the FPGA top level. L0 supplies both weights and activations; there is no separate IFIFO.')
p('The 64 PEs multiply a signed 4-bit weight by either an unsigned or signed '
  '4-bit activation. Activations move east and partial sums move south. L0 delays '
  'row r by r cycles; per-column output FIFOs remove the resulting column skew. '
  'The controller uses blocks of at most 32 positions, below the 64-entry FIFO capacity.')
p('All psums and SFU accumulators are signed 24-bit. The magnitude bound for an '
  'eight-channel, 3 × 3 convolution with unsigned 8-bit input is 72 × 255 × 8 = '
  '146,880. Signed 16-bit accumulation would be insufficient; 24 bits also provide '
  'headroom for the larger tiled layers.')
p('The testbench loads weights and activations into L1, moves weights through L0 '
  'into the PEs, streams activations through L0, and writes OFIFO results to psum '
  'SRAM. The SFU then accumulates and writes back the sums, followed by ReLU and '
  'another writeback. An additional completed course-template entry retains the '
  '34-bit instruction fields, with an explicit SFU operation selector and 24-bit '
  'psums. Its adapter drives the same core ports; all 1,152 outputs from nine '
  'trained-layer inputs match. The README maps each template stage to its implementation.')
page()

h('2. QAT and integer recovery')
p('The model starts from my HW6 4-bit VGG16 checkpoint, whose test accuracy was '
  '92.56%. I reduce features[24] to 256→8, features[27] to 8→8 and features[30] '
  'to 8→512. Replacing features[28] with Identity removes the BN immediately '
  'after the target convolution. Layer numbering is preserved. The target '
  'feature map is 4 × 4, so one input-channel tile and one output-channel tile suffice.')
p('I freeze features[:24] and cache its outputs as float16 to make CPU fine-tuning '
  'practical. The suffix uses AdamW and a loss consisting of cross-entropy plus '
  '0.7 times the teacher/student KL divergence at temperature 3 (including the '
  'temperature-squared factor). Weight and activation clipping parameters remain '
  'trainable. The first-epoch learning rate is 0.001 with a cosine schedule. '
  'Normalized RGB at the first convolution uses signed levels −7…7 with '
  'clipping at both ends; later activations use levels 0…15. The classifier '
  'and BN parameters retain the course model’s floating-point representation.')
p(f"The run completed {len(history)} fine-tuning epochs. Epoch {m['selected_epoch']} "
  'was selected by the highest accuracy on a fixed 5,000-image split withheld '
  'from these fine-tuning updates. The HW6 initialization had already seen the '
  'full training set, so this split is not unseen by the initialization. The '
  'reported test result comes from a separate full-network float32 pass over '
  f"all 10,000 test images: <b>{m['test_accuracy']:.2f}%</b>. The combined bottleneck and quantization changes reduce accuracy by {92.56-m['test_accuracy']:.2f} percentage points relative to HW6, while meeting the project threshold.")
if (docs/'figures/training.png').exists():fig('training.png',365,'Figure 2. Fine-tuning accuracy. The holdout is used for project checkpoint selection; its initialization overlap is described above.')
p('For the mapped layer, x_int is obtained after the layer’s actual activation '
  'quantizer, and w_int after its weight quantizer. Their ranges are 0…15 and '
  '−7…7. With s_x = act_alpha/15 and s_w = wgt_alpha/7, the recovered output is '
  '<b>ReLU(conv(x_int, w_int) × s_x × s_w)</b>. I compare it with a forward '
  'prehook on features[30], which includes the target layer’s ReLU and no intervening BN.')
table([['Check','Observed result'],
 ['Recovery examples','First 16 CIFAR-10 test images'],
 ['Maximum absolute float32 recovery error',f"{m['recovery_max_abs_error']:.8g}"],
 ['Published success criterion','Error < 0.001'],
 ['Hardware comparison','Exact integer equality to exported golden psums']], [260,248])
p('Integer equality and floating-point recovery are separate checks. The integer '
  'golden uses quantized input and weight operands, while small float32 differences '
  'can arise from convolution accumulation and rescaling order. The exported '
  'hook tensors, scales and per-image errors are retained in results/model/.')
page()

h('3. Differential processing of the official video batch')
p('The supplied November 23 batch contains four channel-first [8,16,16] tensors. '
  'I use the trained target layer’s 3 × 3 weights with zero padding of one. '
  'X0 is computed on the array in two unsigned nibble passes. The SFU constructs '
  '<b>Y0 = (W × X0_low) + 16(W × X0_high)</b> and stores Y0. For each later '
  'frame, the host forms and clips ΔXi = Xi − X0 to [−8,7]. One signed pass '
  'produces W × ΔXi, and the SFU adds the stored Y0. Reconstruction produces '
  'raw convolution outputs; no ReLU is applied.')
p('A 3 × 3 kernel occupies nine 8 × 8 weight planes. For each plane, both '
  'methods load the weights once and keep them resident through every frame '
  'pass. The conventional baseline therefore receives the same weight reuse '
  'as the differential method. It uses eight nibble passes per plane, while '
  'the differential method uses five: two reference passes and three deltas.')
fig('video_cycles.png',375,'Figure 3. Measured controller cycles. Counts include SRAM and FIFO traffic, drain cycles, accumulation and reconstruction; final answer-checking reads are excluded symmetrically.')
table([['Method','Passes / plane','Total matrix passes','Cycles','Weight loads'],
 ['Conventional','8',base['matrix_passes'],f"{base['cycles']:,}",base['weight_loads']],
 ['Differential','5',diff['matrix_passes'],f"{diff['cycles']:,}",diff['weight_loads']]], [117,91,103,103,94])
table([['Frame','Max |error| vs full 8-bit','MSE','Delta saturation'],
 *[[f"X{r['frame']}",r['max_absolute_error'],f"{r['mse']:.1f}",f"{100*r['saturated_fraction']:.1f}%"] for r in video]], [70,200,100,138])
p(f"All supplied deltas lie in [−7,7], so reconstruction is exact for this batch. "
  f"Simulation shows {reduction:.2f}% fewer cycles, slightly below the 37.5% "
  'pass reduction because initialization, loading and reconstruction remain. '
  'This is a controller-cycle comparison, not a measured board-level speedup.')
p(f"Host work consists of {host['subtractions']:,} subtractions and clipping "
  f"of {host['clipped_elements']:,} elements. The three packed deltas occupy "
  f"{host['packed_delta_bytes']:,} bytes; X0 occupies 2,048 bytes and stored Y0 "
  f"occupies {host['stored_Y0_bytes']:,} bytes at 24 bits per output. A cached-array "
  f"NumPy benchmark took a median {host['host_compute_median_us']:.2f} µs per "
  'three-delta batch, excluding file I/O, packing and transfers. That host time '
  'is not included in the accelerator cycle counts.')
page()

h('4. Alpha: channel tiling and exact fallback for large deltas')
p('The fixed 8 × 8 array can process more than eight input or output channels '
  'without adding PEs. The controller splits the weight tensor into 8 × 8 '
  'channel tiles. It accumulates all kernel-position and input-tile contributions '
  'in psum SRAM, then applies ReLU once. Applying ReLU before the last input '
  'tile would discard negative contributions and change the result. Channel counts must be multiples of eight and fit the SRAM address map.')
rows=[['Case','Output values checked','Matrix passes','Cycles','Errors']]
for r in sim:
    if r['case'] in ['tiled_16x16','pointwise','vgg_layer27','vgg_layer24','vgg_layer30']:
        rows.append([r['case'],f"{r['comparisons']:,}",r['passes'],f"{r['cycles']:,}",r['errors']])
table(rows,[158,105,78,100,67])
p('The extra mapped VGG layers exercise input-channel accumulation and '
  'output-channel tiling separately. Synthetic 16→16 and 1 × 1 cases exercise '
  'both directions and a different kernel shape. Eight additional target-layer '
  'images also pass. Goldens use independent integer convolution. These are '
  'convolution-layer checks; the complete VGG network runs in PyTorch.')
primitive=next(r for r in sim if r['case']=='primitives')
p(f"Primitive verification covers all {primitive['mac_cases']:,} MAC cases "
  '(all 4-bit input/weight encodings, both activation modes, five accumulated '
  'values) and FIFO ordering, wraparound, full/empty conditions and concurrent '
  f"read/write, for {primitive['checks']:,} total primitive checks. All passed.")
h('An exact fallback when a frame does not fit in four bits')
adaptive=read('results/adaptive_simulation.json')
policy=read('results/adaptive_policy.json')
ad_rows={r['case']:r for r in adaptive if r['method']=='adaptive'}
p('The required differential method clips large deltas. My additional host '
  'policy checks each frame before dispatch: if every delta fits in [−8,7], '
  'use one signed pass; otherwise process that frame with two unsigned nibble '
  'passes. The existing SFU either adds Y0 or combines the two nibbles. No PE '
  'or corelet change is needed, and each kernel weight plane remains loaded '
  'through all frame passes. For f fallback frames, the pass count is 5 + f.')
adaptive_labels=['Official','One large-change frame','Saturation stress','All later frames large']
table([['Input batch','Fallbacks','Passes / plane','Cycles','Max |error|'],
 *[[label,case['fallback_frames'],case['passes_per_kernel'],f"{ad_rows[case['name']]['cycles']:,}",
    max(e['max_absolute_error'] for e in case['accuracy_vs_full8'])] for label,case in zip(adaptive_labels,policy)]], [158,62,100,100,88])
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
  'fallbacks, cycles equal the conventional method. The official batch retains '
  'the five-pass result. This guarantees exact arithmetic for the tested inputs, '
  'with less speedup as more frames require fallback.')
p('The host performs 6,144 subtractions and 12,288 range comparisons per batch. '
  f"Cached-array schedule generation takes {min(c['host_schedule_median_us'] for c in policy):.2f}–"
  f"{max(c['host_schedule_median_us'] for c in policy):.2f} µs across these cases, including "
  'nibble/delta generation but excluding I/O, packing and transfers. Packed '
  'activations occupy 5,120–8,192 bytes. The emulated controller reads a 13-word '
  'schedule descriptor; its physical transfer is not modeled. Host time is '
  'reported separately from accelerator cycles.')
page()

h('5. FPGA mapping, limits and reproduction')
p('I synthesized and placed/routed corelet with Quartus Prime Lite 19.1 for '
  'Cyclone IV GX EP4CGX150DF31I7AD. The mapped hierarchy includes L0, all 64 PEs, '
  'output FIFOs and the SFU. The activation/weight and psum SRAMs are in core '
  'and are excluded, as required by the project hierarchy. The testbench '
  'controller is also outside the mapped boundary. Pin locations are assigned '
  'automatically; no board-specific pinout is claimed. Quartus implements the '
  'small multiplications in logic rather than embedded multiplier blocks.')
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
  'energy. It is not a measurement from a running FPGA board. Clock and '
  'I/O constraints, the complete reports and the extracted summary are included. '
  'The vectorless estimate has low confidence in Quartus because activity is '
  'specified by defaults rather than a complete workload trace. At 50 MHz, slow-corner setup and hold slack are +3.094 ns and +0.303 ns. Power uses the default 25°C ambient setting, separately from the 100°C slow timing corner.')
h('Reproducing the checks')
p('Run software/export_model.py for full-checkpoint evaluation and hook export, software/make_vectors.py for integer stimuli and goldens, and scripts/run_simulations.py for the RTL regression. In quartus/, run quartus_sh --flow compile corelet followed by quartus_pow corelet. The README gives complete arguments and dependencies.')
p('The repository records the input ZIP and checkpoint hashes, fixed random '
  'seeds and package versions. The actual trained model, vectors, poster and '
  'progress report accompany the implementation. The README documents the '
  'external HW6 initialization needed to repeat fine-tuning and the supplied '
  'final checkpoint needed for inference.')
h('References')
p('[1] ECE284 FA26 project description, core_tb.v template and HW6–HW7 materials. '
  'Course repository: github.com/VVIPLab/ece284fa26. The quantization functions '
  'are retained from the course implementation.<br/>'
  '[2] Official differential_input_batch, Canvas file 19641528, November 23 update. '
  'The included README defines tensor shape, ordering and precision.<br/>'
  '[3] Intel/Altera, Quartus Prime Standard Edition Settings File Reference Manual, '
  'Power Estimation Assignments. The QSF and archived reports record the settings actually used.','SmallBody')

def footer(c,doc):
    c.setStrokeColor(colors.HexColor('#cccccc'));c.line(52,42,560,42)
    c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#555555'))
    c.drawString(52,29,'ECE284 · Zanyi Wang');c.drawRightString(560,29,str(doc.page))
doc=SimpleDocTemplate(str(docs/('draft_report.pdf' if draft else 'final_report.pdf')),pagesize=letter,author='Zanyi Wang',title='ECE284 Final Project Report',rightMargin=52,leftMargin=52,topMargin=42,bottomMargin=54)
doc.build(story,onFirstPage=footer,onLaterPages=footer)

# A1 landscape poster. Content is deliberately brief enough for a 3.5-min talk.
W,H=2383.94,1683.78
c=canvas.Canvas(str(docs/('draft_poster.pdf' if draft else 'poster.pdf')),pagesize=(W,H))
c.setTitle('ECE284 — VGG16 and differential video on an 8x8 systolic core')
c.setAuthor('Zanyi Wang')
c.setFillColor(navy);c.rect(0,H-250,W,250,fill=1,stroke=0)
c.setFillColor(colors.white);c.setFont('Helvetica-Bold',59)
c.drawString(65,H-100,'One 8 × 8 Array: VGG16, Channel Tiling and Video Deltas')
c.setFont('Helvetica',27);c.drawString(68,H-160,'Zanyi Wang  |  ECE284 FA26  |  '+('DRAFT — training in progress' if draft else 'Independent project'))
c.setFont('Helvetica',25);c.drawString(68,H-211,'Exact integer verification · Fixed 64-PE core · Measured controller-cycle reduction')
colw=700;lefts=[65,840,1615];top=H-310
def poster_heading(text,x,y):
    c.setFillColor(teal);c.setFont('Helvetica-Bold',31);c.drawString(x,y,text);return y-30
def poster_text(text,x,y,width=colw,size=23):
    style=ParagraphStyle('poster',fontName='Helvetica',fontSize=size,leading=size*1.35,textColor=navy)
    q=Paragraph(text,style);_,height=q.wrap(width,1500);q.drawOn(c,x,y-height);return y-height-22
def poster_image(name,x,y,width):
    from PIL import Image as PILImage
    path=docs/'figures'/name
    with PILImage.open(path) as im:h=width*im.height/im.width
    c.drawImage(str(path),x,y-h,width=width,height=h,mask='auto');return y-h-22
def poster_table(rows,x,y):
    style=ParagraphStyle('poster_table',fontName='Helvetica',fontSize=22,leading=27,textColor=navy)
    grid=Table([[Paragraph(str(v),style) for v in row] for row in rows],colWidths=[130,170,150,250])
    grid.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eff4')),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),
        ('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8),
        ('LINEBELOW',(0,0),(-1,-1),.6,colors.HexColor('#cccccc'))]))
    _,height=grid.wrap(colw,1000);grid.drawOn(c,x,y-height);return y-height-22
y=poster_heading('Fixed hardware, larger layers',lefts[0],top)
y=poster_text('Input and output channels are split into groups of eight. Kernel and input-tile contributions accumulate in SRAM; ReLU runs once, after the final contribution.',lefts[0],y)
y=poster_image('tiling.png',lefts[0],y,colw)
layer_rows=[['Layer','Channels','Passes','Cycles']]
for index,channels in [(27,'8→8'),(24,'256→8'),(30,'8→512')]:
    result=next(r for r in sim if r['case']==f'vgg_layer{index}')
    layer_rows.append([f'VGG {index}',channels,result['passes'],f"{result['cycles']:,}"])
y=poster_table(layer_rows,lefts[0],y)
y=poster_text('<b>Zero integer errors on all three trained layers.</b> '
              'The same 64 PEs cover larger layers, at the cost of more passes and SRAM traffic.',lefts[0],y,size=22)
y=poster_heading('Architecture',lefts[0],y-12)
y=poster_image('architecture.png',lefts[0],y,colw)
y=poster_text('L0 skews rows. OFIFO aligns columns. The SFU accumulates, applies ReLU, combines nibbles and adds stored Y0. Signed 24-bit psums avoid 8-bit-input overflow.',lefts[0],y,size=22)
assert y>85, 'Poster left column overlaps the footer'
y=poster_heading('Four frames in fewer passes',lefts[1],top)
y=poster_text('X0 uses two unsigned nibble passes:<br/><b>Y0 = W·X0_low + 16(W·X0_high)</b><br/><br/>Each later frame uses one signed delta pass:<br/><b>Yi = Y0 + W·clip(Xi − X0, −8, 7)</b>',lefts[1],y)
y=poster_image('video_cycles.png',lefts[1],y,colw)
y=poster_text(f'<b>{reduction:.2f}% fewer simulated cycles</b><br/>8 → 5 passes per kernel plane; 72 → 45 for the complete 3×3 convolution. Both methods load each of the nine weight planes once.',lefts[1],y)
y=poster_text('Official batch: [8,16,16], unsigned 8-bit.<br/>All deltas are in [−7,7].<br/><b>Every frame: max error = 0, MSE = 0, saturation = 0%.</b>',lefts[1],y)
y=poster_text('Host subtraction and clipping are separate costs: 6,144 elements per four-frame batch. Saturating stress inputs remain RTL-correct but lose accuracy against full 8-bit convolution.',lefts[1],y,size=22)
y=poster_heading('Measured results',lefts[2],top)
for label,value in [('Full-network test accuracy',f"{m['test_accuracy']:.2f}%"),('Slow-corner Fmax',f'{fmax:.2f} MHz'),('Estimated total power',f'{power:.2f} mW')]:
    c.setFillColor(colors.HexColor('#edf4f5'));c.roundRect(lefts[2],y-138,colw,132,12,fill=1,stroke=0)
    c.setFillColor(navy);c.setFont('Helvetica',22);c.drawString(lefts[2]+23,y-40,label)
    c.setFont('Helvetica-Bold',43);c.drawString(lefts[2]+23,y-103,value);y-=161
y=poster_text('Quartus 19.1 · EP4CGX150DF31I7AD<br/>50 MHz operating constraint · 20% input activity<br/>Post-fit estimates for corelet; SRAM and host excluded.',lefts[2],y,size=21)
y=poster_heading('Verification',lefts[2],y-8)
y=poster_text(f'• Zero integer mismatches in trained-layer, tiled-layer and video tests.<br/>• {primitive["mac_cases"]:,} exhaustive MAC cases plus FIFO boundary tests.<br/>• Float32 recovery error: {m["recovery_max_abs_error"]:.3g} across 16 images.<br/>• Full 10,000-image CIFAR-10 test evaluation.',lefts[2],y,size=22)
y=poster_heading('Alpha: avoid delta clipping',lefts[2],y-8)
y=poster_text('The host checks each frame. If any delta exceeds [−8,7], that frame '
              'uses two unsigned nibble passes on the same core.',lefts[2],y,size=22)
adaptive_poster=[['Batch','Passes','Cycles','Max error']]
for name,label in [('adaptive_official','Official'),('adaptive_stress','Stress')]:
    r=ad_rows[name]
    adaptive_poster.append([label,r['passes_per_kernel'],f"{r['cycles']:,}",0])
y=poster_table(adaptive_poster,lefts[2],y)
y=poster_text(f'Stress batch: clipping gives max errors 291 and 1014; fallback '
              f'restores exact outputs with <b>{stress_reduction:.2f}% fewer cycles</b> '
              'than conventional processing. If all three frames fall back, the '
              'cycle count equals conventional processing. Host checks cost extra time.',lefts[2],y,size=21)
assert y>85, 'Poster right column overlaps the footer'
c.setFillColor(navy);c.rect(0,0,W,65,fill=1,stroke=0);c.setFillColor(colors.white);c.setFont('Helvetica',20)
c.drawString(65,24,'Code, vectors, training logs and Quartus reports accompany the submission.');c.save()
print('Created',docs/('draft_report.pdf' if draft else 'final_report.pdf'),docs/('draft_poster.pdf' if draft else 'poster.pdf'))
