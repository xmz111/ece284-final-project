"""Prepare a short talk using the same measurements as the report."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
model=json.loads((root/'results/model/metrics.json').read_text())
fpga=json.loads((root/'results/fpga.json').read_text())
talk=f'''I used one eight-by-eight array for the squeezed VGG layer, larger layers, and four video frames. The two additions are channel tiling and an exact fallback for large video differences.

On the left, the sixteen-by-sixteen weight plane becomes four tiles. For each output tile, I add the input-tile and kernel contributions in psum SRAM. ReLU has to wait until the sum is complete. Otherwise, a negative contribution would be lost before it could cancel a positive one.

I checked three trained VGG layers, including one with two hundred fifty-six input channels and another with five hundred twelve output channels. Every integer output matched. The layer with five hundred twelve outputs needs 576 matrix passes, so reusing the small array costs time.

For video, on the right, the reference frame takes two unsigned nibble passes. The SFU combines them into Y-zero. Each later frame takes one signed delta pass and adds the stored Y-zero. The weights stay in the PEs across these passes.

All supplied deltas fit in four bits. That gives five passes instead of eight, exact outputs, and 36.49 percent fewer simulated cycles. The conventional baseline also reuses weights. Both cycle counts include memory movement and reconstruction.

Larger deltas do not fit in four bits. Clipping gives maximum errors of 291 and 1014 on two stress frames. The host checks the range before choosing a pass. A frame that fits takes one delta pass. Otherwise, I run its two unsigned nibble passes.

I chose whole-frame fallback to keep the schedule simple. Even one outlier makes the whole frame fall back. On the stress batch, seven passes remove both errors and still save 12.16 percent of cycles. I tested zero through three fallback frames. With three, the cycle count equals conventional processing. The host checks take extra time, reported separately.

The four-bit VGG model reaches {model['test_accuracy']:.2f} percent on all ten thousand CIFAR-10 test images in PyTorch. The target convolution has eight input and output channels, with its following batch normalization removed. Its recovered output matches the next layer's input to less than one millionth.

The bottom row gives the FPGA results. Quartus reports {fpga['slow_fmax_mhz']:.2f} megahertz at the slow corner. Estimated power is {fpga['total_thermal_power_mw']:.2f} milliwatts at fifty megahertz and twenty-percent input activity. These figures cover the corelet; external SRAM and host work are outside that estimate.
'''
qa='''Possible questions

Why fall back for an entire frame?
I can reuse the existing two-pass path with one decision per frame. The downside is that one out-of-range element costs the whole frame an extra pass. Decisions per region could save work, but would need a different schedule and more metadata.

Does fallback require additional FPGA hardware?
The mapped corelet is unchanged: its signed/unsigned PE mode and SFU already support both paths. The host selects the path and the testbench sequences it. Those extra costs are outside the mapped corelet.

Why wait until the last tile to apply ReLU?
Suppose two tile contributions are +6 and -8. The correct result is ReLU(6 - 8) = 0. Applying ReLU to each tile first gives 6 + 0 = 6, which is wrong.

Did you check that the testbench catches a wrong answer?
Yes. Flipping one bit in a template test's golden output produced one mismatch and a failing simulator exit. That run is saved in results/template_negative_control.log.

Why is the cycle reduction smaller than 37.5%?
Pass count drops by 37.5%, but initialization, memory traffic, weight loading and SFU reconstruction remain. The measured total reduction is 36.49%.

What happens when a delta exceeds four bits?
The required Part 2 controller clips it to [-8,7] and matches the clipped golden. The additional adaptive controller instead processes that whole frame in two unsigned nibble passes and matches full 8-bit convolution exactly.

Why use 24-bit psums?
For eight input channels and a 3x3 kernel, 72*255*8 = 146,880 already exceeds signed 16-bit range. Twenty-four bits also cover the larger channel-tiled test layers.

Did you execute the complete VGG network on the FPGA?
No. Full-network accuracy is evaluated in PyTorch. The hardware verification maps three actual convolution layers, and Quartus maps the corelet.

How was the final epoch selected?
Epoch 12 had the highest accuracy on the fixed 5,000-image split held out from project fine-tuning. The HW6 initialization had already seen that split. The reported test accuracy comes from a full-network pass over the separate test set.

What is included in the power estimate?
The mapped corelet, including PEs, L0, output FIFOs and SFU. It excludes external scratchpad memories and host work. It is vectorless Quartus estimation with low activity-data confidence, not board measurement.

Where are deltas generated, and what do they cost?
The required clipped-delta method uses 6,144 host subtractions and clips; its packed deltas occupy 3,072 bytes. The fallback policy uses 6,144 subtractions and 12,288 range comparisons, and sends 5,120 to 8,192 bytes of packed activations including X0. Both host benchmarks exclude file I/O, packing and transfers.

What shapes can the tiling controller handle?
Input and output channel counts divisible by eight, with outputs fitting the allocated SRAM regions. Arbitrary tails and a hardware DMA controller are not implemented.
'''
words=len(talk.split())
notes=('ECE284 presentation notes — Zanyi Wang\n'
       f'Talk: {words} words. Target 3.5 minutes; rehearse with the actual poster.\n'
       'Recorded presentation approved by Jiahui. Submit a 3.5-minute video link and poster PDF by December 3, 12:20 PM (UCSD class time).\n\n'+talk+'\n'+qa)
(root/'docs/presentation_notes.txt').write_text(notes)
print('Talk words:',words)
