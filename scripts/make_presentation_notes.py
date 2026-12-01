"""Prepare a short talk using the same measurements as the report."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
model=json.loads((root/'results/model/metrics.json').read_text())
fpga=json.loads((root/'results/fpga.json').read_text())
talk=f'''My project uses one sixty-four-PE array for narrow VGG layers, larger tiled layers, and video frames. I added channel tiling and an exact fallback for large video differences.

On the left, a sixteen-by-sixteen weight plane is split into four tiles. For each output tile, I accumulate every input tile and kernel position in psum SRAM. ReLU runs only after the final contribution, because negative terms must be allowed to cancel positive terms.

I verified three actual VGG layers, including two hundred fifty-six input channels and five hundred twelve output channels. Every integer output matched. The table shows the tradeoff: larger layers use the same hardware but require more passes and memory traffic.

The middle column shows the required video method. The reference frame uses two unsigned nibble passes on the array. The SFU combines them into Y-zero. Each later frame uses one signed delta pass, then adds the stored reference output. Each kernel weight plane stays loaded throughout.

For the official inputs, every delta fits in four bits. Five passes replace eight, and simulated cycles drop by 36.49 percent. All reconstructed outputs are exact. Both methods reuse weights, and the cycle counts include memory movement and reconstruction.

The stress test exposes a limitation: clipping larger deltas gives maximum errors of 291 and 1014 on two frames. My second extension checks the range before dispatch. A frame that fits uses one delta pass; a frame that does not fit uses two unsigned nibble passes.

On that stress batch, seven passes recover exact outputs while still reducing cycles by 12.16 percent against conventional processing. I tested zero through three fallback frames. The official batch keeps its five-pass result. If all three later frames fall back, the cycle count equals conventional processing. Host checks add work, which I measured separately.

The complete four-bit VGG model achieves {model['test_accuracy']:.2f} percent on ten thousand CIFAR-10 test images. The target layer is eight-by-eight with its following batch normalization removed. Recovered outputs match the next layer's input hook to less than one millionth.

Quartus reports {fpga['slow_fmax_mhz']:.2f} megahertz at the slow corner and {fpga['total_thermal_power_mw']:.2f} milliwatts estimated power at fifty megahertz with twenty-percent input activity. These are corelet results; external SRAM and host work are excluded.

The two extensions broaden layer coverage and preserve exact video outputs, with their extra passes and host costs shown explicitly.
'''
qa='''Possible questions

Why fall back for an entire frame?
It keeps the controller simple and reuses the existing two-pass path. One out-of-range element can trigger one extra pass for that frame. Finer-grained decisions could preserve more speedup but need more scheduling and metadata.

Does fallback require additional FPGA hardware?
The existing signed/unsigned PE mode and SFU already provide the required operations. Selection happens on the host and sequencing is emulated by the testbench. Those costs are outside the mapped corelet; this is not a claim that the complete system has zero overhead.

Why is the cycle reduction smaller than 37.5%?
Pass count drops by 37.5%, but initialization, memory traffic, weight loading and SFU reconstruction remain. The measured total reduction is 36.49%.

What happens when a delta exceeds four bits?
The required Part 2 controller clips it to [-8,7] and matches the clipped golden. The additional adaptive controller instead processes that whole frame in two unsigned nibble passes and matches full 8-bit convolution exactly.

Why use 24-bit psums?
For eight input channels and a 3x3 kernel, 72*255*8 = 146,880 already exceeds signed 16-bit range. Twenty-four bits also cover the larger channel-tiled test layers.

Did you execute the complete VGG network on the FPGA?
No. Full-network accuracy is evaluated in PyTorch. The hardware verification maps three actual convolution layers, and Quartus maps the corelet.

How was the final epoch selected?
By the highest accuracy on a fixed 5,000-image split withheld from project fine-tuning. The HW6 initialization had previously seen that training split. Final reported accuracy uses a full-network pass over the separate test set.

What is included in the power estimate?
The mapped corelet, including PEs, L0, output FIFOs and SFU. It excludes external scratchpad memories and host work. It is vectorless Quartus estimation with low activity-data confidence, not board measurement.

Where are deltas generated, and what do they cost?
On the host: 6,144 subtractions and clips for three delta frames. Packed deltas occupy 3,072 bytes. The separately reported host benchmark excludes file I/O, nibble packing and transfers.

What shapes can the tiling controller handle?
Input and output channel counts divisible by eight, with outputs fitting the allocated SRAM regions. Arbitrary tails and a hardware DMA controller are not implemented.
'''
words=len(talk.split())
notes=('ECE284 presentation notes — Zanyi Wang\n'
       f'Talk: {words} words. Target 3.5 minutes; rehearse with the actual poster.\n'
       'Recorded presentation approved by Jiahui. Submit a 3.5-minute video link and poster PDF by December 3, 12:20 PM (UCSD class time).\n\n'+talk+'\n'+qa)
(root/'docs/presentation_notes.txt').write_text(notes)
print('Talk words:',words)
