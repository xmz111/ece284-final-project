# ECE284 final project — Zanyi Wang

VGG16 on an 8 × 8 weight-stationary systolic array, with differential video
processing and input/output channel tiling. This is an independent project.

## Submission files

Submission repository: https://github.com/xmz111/ece284-final-project

The final report, poster, progress report and presentation notes are in `docs/`.
JSON results and the original run logs are in `results/`. The official
four video inputs are in `data/video/`; `results/input_manifest.json` records their
hashes, shapes and ranges. The report and poster read their measurements from
these result files.

## Results by project requirement

| Requirement | Weight | Result and evidence |
|---|---:|---|
| Part 1, QAT | 10% | 90.03% on all 10,000 test images; 8→8 target convolution; maximum recovered-output error 4.77e-7. [Model evaluation](results/model/metrics.json), [training log](results/training.log). |
| Part 1, RTL core | 5% | Connected array, L0, OFIFO, SFU and SRAMs. [Core](rtl/core.v), [corelet](rtl/corelet.v), [compilation and regression log](results/validation_local.log). |
| Part 1, testbench | 10% | All seven stages, including separate accumulation and ReLU writeback. [Completed course template](tb/core_template_tb.v), [instruction trace](results/template_controller_trace.csv). |
| Part 1, verification | 10% | Main regression: 44,184 output comparisons, zero errors. Course-template regression: another 1,152, zero errors. [Main results](results/simulation.json), [template results](results/template_simulation.json). |
| Part 1, FPGA mapping | 5% | Slow-corner 59.15 MHz; estimated 357.20 mW at 50 MHz and 20% input activity. [Metrics and conditions](results/fpga.json), [original Quartus reports](results/fpga_reports). |
| Part 1, Alpha | 20% | Channel tiling verified on three trained VGG layers; exact video fallback tested with zero through three fallback frames. [Layer results](results/simulation.json), [fallback results](results/adaptive_simulation.json), [policy and costs](results/adaptive_policy.json). |
| Part 2, differential video | 20% | Official inputs: 72→45 matrix passes, 166,668→105,852 cycles; full-8-bit error and saturation fraction are zero for every frame. [Simulation](results/simulation.json), [per-frame accuracy](vectors/video/accuracy.json), [host cost](results/host_delta.json). |
| Part 3, presentation and report | 20% | [Five-page report](docs/final_report.pdf), [poster](docs/poster.pdf), [official progress form](docs/progress_report.pdf), [talk notes](docs/presentation_notes.txt). The recorded presentation is ready for submission. |

The optional 5% Alpha bonus is separate. Power is a vectorless corelet estimate;
external SRAM and host work are excluded. Presentation and Canvas submission
remain to be completed.

## Layout

- `software/`: QAT model, fine-tuning, full-model evaluation, integer vector export.
- `rtl/`: core, SRAM model, corelet, array, MAC, L0, output FIFO and SFU.
- `tb/`: port-level controller testbenches and primitive regression.
- `vectors/`: text hexadecimal stimuli (`input.txt`, `weight.txt`), integer golden outputs (`psum.txt`) and case metadata; video files use `.hex`.
- `quartus/`: Quartus Prime 19.1 project and timing constraints. Top level: `corelet`.
- `scripts/`: simulation and document-generation entry points.

## RTL verification

Install Icarus Verilog and NumPy, then run from this directory. The submitted
regression was checked with Icarus 12.0 locally and Icarus 10.2 on the course host:

```bash
python3 software/make_vectors.py --model-vectors results/model/layer27.npz
python3 scripts/run_simulations.py
```

The runner compiles with `-g2012 -Wall` and writes one log per case. Testbenches
stop on a mismatch, FIFO overflow or timeout; `scripts/check_submission.py` also
checks the expected result counts. Layer and video tests read and write only
the ports of `core`; they never preload PE registers or inspect internal memories
to obtain an answer. Golden convolutions use NumPy integer arithmetic. The MAC
unit test exhausts all 4-bit operand encodings in both activation modes.

`make_vectors.py` without `--model-vectors` generates development cases using a
fixed random seed for bring-up. Use the command above for trained-layer
verification; the model vectors and logs record the checkpoint used.

## Model and evaluation

The Python model retains the course VGG16 layer numbering. `features[24]` is
256→8, `features[27]` is 8→8, and `features[30]` is 8→512. `features[28]` is an
identity, so the target convolution is followed directly by ReLU. The hardware
comparison uses the input hook of `features[30]`, before that layer's own
activation quantizer. I kept the bottleneck late in the network: its 4 × 4
feature map makes the full SRAM-to-SFU simulation manageable. The weight and
nonnegative activation quantizers come from HW6. Normalized RGB at the first
convolution instead uses explicit signed
4-bit levels -7…7, with clipping at both ends. The classifier and BN parameters
retain the course model's floating-point representation.

The training environment used Python 3.9, PyTorch 2.5.1+cpu, torchvision
0.20.1+cpu and NumPy 1.26.4 (`requirements-model.txt`). The prefix `features[:24]` is frozen. Its activations are cached as
float16, and the suffix trains with cross-entropy plus teacher-logit distillation.
Final evaluation runs the complete network on the 10,000 CIFAR-10 test images,
with quantized operands represented in float32.

To evaluate the submitted checkpoint and regenerate its integer vectors:

```bash
python software/export_model.py \
  --checkpoint checkpoints/vgg16_8x8_4bit.pth \
  --data /path/to/cifar10 --out build/model_recheck
```

Compare `build/model_recheck/metrics.json` with `results/model/metrics.json`.
Elapsed time will vary. To use the newly exported vectors, pass
`--model-vectors build/model_recheck/layer27.npz` to `make_vectors.py`.

A separate evaluation on the UCSD host reproduced 9,003 correct predictions,
the 4.77e-7 recovery error, and all 126,208 exported integer values. The
[recheck record](results/model_recheck.json) binds these results to the model
source and checkpoint hashes; the [evaluation log](results/model_recheck.log)
contains the full output.

To repeat fine-tuning from the external HW6 initialization and evaluate that
new run:

```bash
python software/train_qat.py \
  --baseline /path/to/HW6/vgg16_qat_4bit.pth \
  --data /path/to/cifar10 --epochs 16 --threads 4 \
  --cache build/retrain_features.pt --out build/qat_retrain
python software/export_model.py \
  --checkpoint build/qat_retrain/best.pth \
  --data /path/to/cifar10 --out build/retrained_model
```

Use a fresh cache path when changing the baseline, model or dataset. The cache
contains frozen-prefix features, labels and teacher logits; an existing cache
is reused without checking its source. Fine-tuning's final test evaluation uses
those cached features. `export_model.py` evaluates the complete network and
provides the reported full-model accuracy.

To create the dataset directory, use `torchvision.datasets.CIFAR10` with
`root="data/cifar10"` and `download=True` for both train and test splits.
Pass that directory as `--data`.

The HW6 initialization and CIFAR-10 dataset are external training inputs. The
saved project checkpoint supports evaluation and vector regeneration without
rerunning QAT. A fixed 5,000-image split is withheld from project fine-tuning
updates and selects the epoch. This split overlaps the full training set used
for the HW6 initialization.

## Controller and data flow

The course template's sequence is retained: host → L1 SRAM → L0 → PE registers
or MAC execution → output FIFO → psum SRAM → SFU → psum SRAM. A command bus
replaces the template's packed instruction bits to make the added video and
memory operations explicit. The testbench supplies this controller; it is not
part of the FPGA top level. There is no input FIFO separate from L0.

| Command | Operation |
|---:|---|
| 0 | Idle / pipeline drain |
| 1 | Host writes activation/weight SRAM |
| 2 | Synchronous SRAM read followed by L0 write |
| 3 | L0 simultaneous read; shift one column of weights east |
| 4 | L0 skewed read; execute activation vector |
| 5 | Pop aligned output FIFO and write psum SRAM |
| 6 | Synchronous psum read followed by SFU operation |
| 7 | Store SFU accumulator to psum SRAM |
| 8 | Read psum SRAM through the host-visible output |
| 9 | Initialize psum SRAM from the host |

Weights are loaded in reverse output-channel order over eight cycles. Activation
row r is delayed r cycles in L0. Results arrive in staggered columns and are
aligned by eight output FIFOs. I use blocks of at most 32 spatial positions to
leave headroom in the 64-entry FIFOs. SRAM reads take one cycle; SFU writeback
follows the read/compute pipeline. The task definitions in `tb/controller_tasks.vh`
show the required spacing.

### Completed course-template entry

`reference/core_tb_template.v` is the untouched course file. The additional
`tb/core_template_tb.v` completes its staged flow and retains its 34-bit
instruction layout. `tb/core_template_adapter.v` decodes those fields into the
same `core` port commands. Psums are widened to 24 bits, the SFU has an explicit
operation selector, and the final check reads the stored result through the
original `sfp_out` port name. The unused IFIFO fields remain zero.

| Required stage | Template controls and implementation |
|---|---|
| L1 activation and weight loading | Active-low xmem CEN/WEN and the original 11-bit address; stage 1 writes both operands. |
| Kernel loading through L0 into PEs | xmem read with `l0_wr`, then `load` with `l0_rd`; stages 2 and 3. |
| Activation loading into L0 | xmem read with `l0_wr`; stage 2 after kernel loading. |
| PE execution | `execute` with `l0_rd`; stage 4, followed by pipeline drain. |
| OFIFO to psum SRAM | `ofifo_rd` with active pmem write; stage 5 stores each kernel plane separately. |
| SFU accumulation and SRAM writeback | pmem read with `acc`, copy/add operations, then pmem write; stages 6 and 7. |
| SFU ReLU and SRAM writeback | Read the accumulated value, apply ReLU, then write it back; stages 6 and 7. |

Run `python3 scripts/run_template_simulation.py`. Nine trained-layer inputs
produce 1,152 exact integer comparisons. Results are in
`results/template_simulation.json`; `results/template_controller_trace.csv`
records the driven instruction, address and SFU operation for the first input.
Flipping one bit in a golden output makes the test fail with one mismatch
(`results/template_negative_control.log`).
The original staged schedule stores all nine kernel planes before accumulation;
its cycle count is separate from the streaming controller's published results.
Neither the adapter nor this testbench changes the synthesized `corelet`.

The array has 64 signed-weight multipliers. Each activation is either unsigned
4-bit or signed 4-bit, selected for the whole drained pass. Psums and SFU
accumulators are signed 24-bit. A 3×3, eight-input-channel convolution requires
at most 72 × 255 × 8 = 146,880 in magnitude, which exceeds signed 16-bit range
but fits in 19 bits. The extra width also accommodates the tiled test layers.

The behavioral L1 contains 2,048 × 32-bit activation/weight words and 4,096 ×
192-bit psum words. These SRAMs are outside the synthesized `corelet`. L0 and
output FIFOs remain inside the mapped corelet.

## Differential video

X0 is processed on the array as low and high nibbles. The SFU constructs
`Y0 = low + (high << 4)` and stores it in psum SRAM. The host forms each delta
against X0, clips to [-8, 7], and supplies it to the same array in signed mode.
The SFU adds each delta convolution to the stored Y0. These are raw convolution
outputs: no ReLU is applied to video reconstruction.

For each of the nine kernel positions, weights are loaded once and kept through
all passes. The conventional baseline also reuses weights: eight nibble passes
per kernel versus five passes for the differential method. Thus the complete
3×3 layer uses 72 versus 45 matrix passes. Simulation cycle counts include
scratchpad initialization, input/weight writes, L0 traffic, pipeline drain,
OFIFO traffic, accumulation and reconstruction; final answer-checking reads
are excluded for both methods. Host delta generation is reported separately.

The official batch has no saturated deltas. A separate `video_stress` case
deliberately exceeds the signed 4-bit range. Its conventional golden is full
8-bit convolution, while its differential golden includes host clipping.
For a saturating batch, the RTL matches the clipped golden but differs from
full 8-bit convolution; `accuracy.json` records that error for each frame.

## Alpha: channel tiling

The controller loops over input-channel tiles and output-channel tiles. Kernel
and input-tile contributions accumulate in psum SRAM; ReLU runs only after the
last contribution. The same 8 × 8 core is used for 8→8, 16→16 and 1×1 cases.
The vector format supports channel counts divisible by eight and a spatial
output that fits the allocated scratchpad addresses. Channel tails and a
hardware DMA controller are outside this implementation.

## Alpha: exact fallback for large video deltas

The required Part 2 clipped-delta implementation remains in `tb/video_tb.v`.
The additional `tb/adaptive_video_tb.v` uses a host-generated schedule. For each
later frame it checks whether every delta against X0 fits in [-8,7]. If so, one
signed pass suffices. Otherwise that frame uses two unsigned nibble passes and
the SFU reconstructs it directly. The same array and SFU execute both branches;
no PE changes or extra weight loads are introduced.

The decision is made once per frame to reuse the existing pass sequence.
One out-of-range element sends the whole frame through two nibble passes.
Smaller regions could save passes but
would need a different schedule and more metadata.

```bash
python3 software/make_vectors.py --model-vectors results/model/layer27.npz
python3 software/make_adaptive_vectors.py
python3 scripts/run_adaptive_simulations.py
```

The adaptive generator retains the saturation batch from `build/video_stress/`
and stores every adaptive input in `data/adaptive/`. Four batches exercise zero,
one, two and three fallback frames; the corresponding pass counts are 5, 6, 7
and 8 per kernel plane. Each batch also runs the conventional and required
clipped-delta controllers. The adaptive controller is compared directly with
full 8-bit convolution, rather than a clipped golden. On the official batch,
its cycle count equals the required five-pass controller. When every later
frame falls back, its cycle count equals the conventional controller.

`results/adaptive_policy.json` records per-frame choices, full-8-bit error,
activation payload size and a separate host benchmark. Host work includes
6,144 subtractions and 12,288 range comparisons. The benchmark includes
nibble/delta generation on cached arrays and excludes file I/O, packing and
transfers. The testbench reads a 13-word schedule descriptor; no physical
descriptor transfer or host/accelerator overlap is modeled. These host costs
remain separate from the simulated accelerator cycles.

The extra policy trades some pass reduction for exact outputs when deltas are
large. It does not change the required Part 2's signed one-pass delta experiment
or the mapped `corelet`; the existing FPGA reports still describe that hardware.

## FPGA reproduction

```bash
cd quartus
quartus_sh --flow compile corelet
quartus_pow corelet
```

The target is Cyclone IV GX EP4CGX150DF31I7AD. The SDC specifies a 50 MHz
clock and input/output delays. The QSF sets default input I/O and internal
toggle activity to 20%. Report frequency is the slow-corner post-fit value.
Power is a Quartus estimate at the constrained operating clock, not a physical
board measurement. SRAM and the testbench controller are excluded from this
corelet estimate. Original reports accompany the extracted metrics.

## Sources

- ECE284 FA26 project description and supplied `core_tb.v` template.
- Course repository: https://github.com/VVIPLab/ece284fa26
- `software/quant_layer.py`: course quantization implementation used in HW6,
  with comment corrections only. The original is retained byte for byte in
  `reference/quant_layer_course.py`. The active backward formula masks clipped
  weight gradients and gives unclipped weights zero contribution to the
  clipping-scale gradient; two old comments described different behavior.
  Hardware module boundaries and the L0/OFIFO scheduling follow HW6–HW7;
  the project implementations add explicit valid signals, signed activation
  support, SRAM control, SFU operations and channel tiling.
- Official video batch: Canvas file 19641528, November 23 update. Its original
  README specifies [8,16,16], channel-first ordering and unsigned 8-bit values.

The repository is public and can be read without signing in. Collaborator
invitations were also sent to `supermingu`, `Echo-Jiahui-Cheng` and
`devansh-gupta19`.

## Regenerating the documents

Install `requirements-docs.txt` in a separate Python environment if needed.
Run `python3 scripts/make_figures.py`, `python3 scripts/make_report.py` and
`python3 scripts/make_presentation_notes.py` after producing the JSON results.
For poster-only changes, run `python3 scripts/make_poster.py`.
The report uses Liberation fonts; the poster uses FreeSerif and FreeSans from
the system font directory. Its diagrams and tables are drawn directly in the PDF.
The filled official Progress Report is exported from the native Google Docs
copy linked in `docs/progress_report_link.txt`. The editable source is private;
use `docs/progress_report.pdf` for submission and review.
