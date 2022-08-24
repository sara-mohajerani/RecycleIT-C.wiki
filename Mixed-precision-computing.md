## Floating Point Precision
The technical standard used for representing floating-point numbers in binary formats is [IEEE 754], established in 1985 by the Institute of Electrical and Electronics Engineering.

As set out in IEEE 754, there are various levels of floating-point precision, ranging from binary16 (**half-precision**) to binary256 (octuple-precision), where the number after “binary” equals the number of bits available for representing the floating-point value.

Unlike integer values, where the bits simply represent the binary form of the number, perhaps with a single bit reserved for the sign, floating-point values also need to consider an exponent. Therefore, the representation of these numbers in binary form is more nuanced and can significantly affect precision.

Historically, deep learning has used single-precision (binary32, or FP32) to represent parameters. In this format, one bit is reserved for the sign, 8 bits for the exponent (-126 to +127) and 23 bits for the digits. Half-precision, or FP16, on the other hand, reserves one bit for the sign, 5 bits for the exponent (-14 to +14) and 10 for the digits. For FP16, the absolute limit is 2^(-24) However, as denormalized numbers get smaller, the precision decreases.
![1_AIuEK27mLohLqauSG28kqA](https://user-images.githubusercontent.com/74295283/186168445-2461a859-8cd5-4a1f-837c-9b1023e0b397.png)

## Mixed Precision Training

During standard training of neural networks FP32 to represent model parameters at the cost of increased memory requirements. In mixed-precision training, FP16 is used instead to store the weights, activations and gradients during training iterations.

However, as we saw above this creates a problem, as the range of values that can be stored by FP16 is smaller than FP32, and precision decreases as number become very small. The result of this would be a decrease in the accuracy of the model, in line with the precision of the floating-point values calculated.

To combat this, a master copy of the weights is stored in FP32. This is converted into FP16 during part of each training iteration (one forward pass, back-propagation and weight update). At the end of the iteration, the weight gradients are used to update the master weights during the optimizer step.

![1_htZ4PF2fZ0ttJ5HdsIaAbQ](https://user-images.githubusercontent.com/74295283/186169183-4f9a3f73-6273-44fa-b6bc-d590c7e79468.png)

Here, we can see the benefit of keeping the FP32 copy of the weights. As the learning rate is often small, when multiplied by the weight gradients they can often be tiny values. For FP16, any number with magnitude smaller than 2^(-24) will be equated to zero as it cannot be represented (this is the **denormalized limit for FP16**). Therefore, by completing the updates in FP32, these update values can be preserved.
## Loss scaling
Although mixed-precision training solved, in the most part, the issue of preserving accuracy, experiments showed that there were cases where small gradient values occurred, even before being multiplied by the learning rate.
![1_re_VnoLEk-yXKtXuQuu2aA](https://user-images.githubusercontent.com/74295283/186173737-c48ba207-6887-4860-bb76-65f7741547e2.png)

The NVIDIA team showed that, although values **below 2^-27 were mainly irrelevant to training**, there were **values in the range [2^-27, 2^-24) which were important to preserve**, but **outside of the limit of FP16**, equating them to zero during the training iteration. This problem, where gradients are equated to zero due to precision limits, is known as underflow.
The use of both FP16 and FP32 is the reason this technique is called mixed-precision training.
Therefore, they suggest **loss scaling**, a process by which the loss value is multiplied by a scale factor after the forward pass is completed and before back-propagation. The chain rule dictates that all the gradients are subsequently scaled by the same factor, which moved them within the range of FP16.

Once the gradients have been calculated, they can then be divided by the same scale factor, before being used to update the master weights in FP32, as described in the previous section.
In the NVIDIA “Deep Learning Performance” [documentation](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html#scalefactor), the choice of scaling factor is discussed. In theory, there is no downside to choosing a large scaling factor, unless it is large enough to lead to overflow.

**Overflow** occurs when the gradients, multiplied by the scaling factor, exceed the maximum limit for FP16. When this occurs, the gradient becomes infinite and is set to NaN. It is relatively common to see the following message appear in the early epochs of neural network training:

_Gradient overflow. Skipping step, loss scaler 0 reducing loss scale to…_
In this case, the step is skipped, as the weight update cannot be calculated using an infinite gradient, and the loss scale is reduced for future iterations.

In only a few lines of code, training could be moved from FP32 to mixed precision on the GPU. This had [two key benefits](https://pytorch.org/blog/accelerating-training-on-nvidia-gpus-with-pytorch-automatic-mixed-precision/):

**Reduced training time** Training time was shown to be reduced by anywhere between **1.5x and 5.5x**, with no significant reduction in model performance.

**Reduced memory requirements** This freed up memory to increase other model elements, such as architecture size, batch size and input data size.