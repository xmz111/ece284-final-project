"""Prepare a short talk using the same measurements as the report."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
model=json.loads((root/'results/model/metrics.json').read_text())
fpga=json.loads((root/'results/fpga.json').read_text())
talk=f'''My main addition is channel tiling. The hardware still has sixty-four PEs, but the controller can map layers with more than eight input or output channels.

The diagram on the left shows a sixteen-by-sixteen weight plane split into four tiles. For each output tile, I run all input tiles and kernel positions, accumulating their contributions in psum SRAM. ReLU runs only after the final contribution. Applying it earlier would remove negative terms before they can cancel positive terms.

I tested this on three actual layers from the trained VGG model: two hundred fifty-six to eight channels, eight to eight, and eight to five hundred twelve. All integer outputs matched. The benefit is broader layer coverage using the same core. The cost is additional passes and memory traffic; tiling does not make a larger layer free.

The middle column shows differential video processing. The reference frame is unsigned eight-bit, so I split it into two four-bit nibbles. Both passes run on the array, and the SFU shifts and adds their outputs to produce Y-zero.

Each later frame uses one signed delta pass. I subtract the reference frame on the host, clip to the signed four-bit range, and send the delta to the array. The SFU adds that result to the stored reference output. Each kernel weight plane stays in the PEs throughout the passes.

The conventional method uses eight passes per kernel plane; the differential method uses five. Measured controller cycles fall from 166,668 to 105,852, a 36.49 percent reduction. Both methods reuse weights, and both counts include memory movement and reconstruction. Host delta generation is accounted for separately.

In the official batch, every delta fits in four bits. All reconstructed frames have zero maximum error and zero MSE. I also tested larger deltas: hardware still matches the clipped golden result, but clipping introduces error against full eight-bit convolution.

The full modified VGG16 achieves {model['test_accuracy']:.2f} percent on all ten thousand CIFAR-10 test images. Its target convolution has eight input and output channels, and the following batch normalization is removed. Recovered outputs match the next layer's input hook within {model['recovery_max_abs_error']:.3g}.

Quartus reports {fpga['slow_fmax_mhz']:.2f} megahertz at the slow corner and {fpga['total_thermal_power_mw']:.2f} milliwatts estimated power at a fifty-megahertz constraint with twenty-percent input activity. These are corelet results; external SRAM and the host are excluded.

The result is a verified core that handles both narrow and tiled layers, with fewer simulated cycles for the supplied video batch.
'''
qa='''Possible questions

Why is the cycle reduction smaller than 37.5%?
Pass count drops by 37.5%, but initialization, memory traffic, weight loading and SFU reconstruction remain. The measured total reduction is 36.49%.

What happens when a delta exceeds four bits?
The host clips it to [-8,7]. RTL must match the clipped integer golden exactly. Accuracy against full eight-bit convolution can then fall; the report includes a separate saturation stress test.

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
