# A microscope you can query

**Proposed next experiment.** Only the target analysis below has been run. The four trained networks in the [results](RESULTS.md) still return object amplitude.

![Two ways to answer the same query](results/Proposal.png)

Give a single model a set of observed views. Ask what intensity it would see under a requested light direction, pupil and detector grid. The natural ML formulation is conditional novel-view synthesis with masked measurements. The variable here is the illumination and aperture, with a fixed specimen. The simulator can generate training pairs and also sit inside the computation graph. A direct gradient through it provides a self-supervised loss without an RL algorithm.

## How a query works

Each capture is logically a tuple of an image and metadata. Internally keep patch or pixel tokens so local structure survives. Each token receives a spatial position, a local feature, the 2D illumination vector and a pupil radius. With matched units and a simple on-axis microscope, the coherent radius in cycles per camera pixel is NA times the object-plane pixel pitch divided by the wavelength. Supply the sampling pitch, or the corresponding dimensionless radius and grid ratios. Keep the sign of the coordinates. A constant objective setting can be a shared input. A truly unknown pupil or light geometry needs to be estimated from the context, with residual ambiguity. Supplying nominal values is a distinct condition.

A query specifies the light, pupil and output pixel grid including position and pixel footprint. Encode the context once and reuse it for all queries. The target image must be absent from the encoder, all normalizations, calibration and model selection. A query specifies an entire measurement with a finite frequency passband. It does not request a single Fourier coefficient.

* **Direct decoder.** A grid of requested spatial tokens with the query metadata cross-attends to the encoded views. This can learn the response of a real instrument even when a simple simulator is wrong. Independent predictions can be inconsistent with a single physical sample.
* **Shared object.** Predict a high-resolution complex field, using two output channels for real and imaginary parts, plus a constrained shared instrument estimate if required. Render each requested measurement from that same field with the differentiable simulator. Our current amplitude-only networks would need an extension for objects with phase. This route forces cross-view consistency but is sensitive to instrument mismatch.

For an ideal coherent camera at the centre, the measurement is the squared magnitude of the field filtered by the pupil, integrated over each detector pixel. A large pupil with sufficiently fine pixels can approximate object intensity when it transmits the relevant spectrum. Phase is still unobserved in that image. A single fixed aperture in measured training data cannot teach arbitrary aperture dependence. Train explicitly on a range of requested apertures and samplings in simulation, including direct wide-aperture targets. Keep real aperture sweeps or a registered high-resolution reference for validation where available.

## Use two held-out views

![Same requests on two different specimens](results/Queries.png)

The paired data have identical arrays in the original slot order. To measure the information in a query, align the two stacks by actual illumination coordinate. Of 12,416 matched queries, 10,280 give exactly the same frame for both objects. Of the 2,136 that differ, 1,844 have a spatially varying difference. The others differ in average brightness alone. These counts describe the constructed pairs only. The illustration selects a particularly informative pair of lights using the simulator ground truth. It is a demonstration, not a sampling rule for measured data.

For ordinary training draw two different directions at a similar illumination radius, hide both images, and predict them from the other 95. Rotate the masks across updates. Include near-centre, transition and dark-field targets, and vary the number of context images. If the centre is withheld, disable any shortcut that could read it. Calibrate brightness using known exposures or context-derived parameters. Use a loss that accounts for shot noise, background and read noise. A freely fitted target gain or background can hide errors.

    e1 = predicted view 1 − measured view 1
    e2 = predicted view 2 − measured view 2
    loss = mean(e1² + e2²) + λ mean((e1 − e2)²)

This extra term compares two views of one object. The completed experiment compared two objects. Both emphasize an error that would disappear if averaged away. The view version is available on unlabelled real data. It can also reward exposure or noise differences, so retain the individual errors and include λ = 0 as a control. Use the same brightness units within each difference. Test several weights on validation data because the large weight in the object experiment hurt transfer.

## First comparison

Hold the encoder, observed sets, training objects and budget fixed. Cross the direct and shared-object decoders with plain and paired view losses. Give both synthetic supervision at physically attainable larger apertures, including arbitrary joint rotations of lights and specimen. Hold out entire objects and instruments as well as individual views. Reserve a final real acquisition that never supplies gradients. Keep ring 3 excluded and score July without adaptation. Report correct and shuffled light assignments, ordinary and directional-difference errors by ring, wide-aperture image error, stripe deletion and halo scores separately. Compare with a simple nearest-angle or interpolated-view baseline.

The decisive test is whether better prediction of unseen views accompanies a more accurate wider-aperture image on unseen setups. A model that can interpolate nearby views may have excellent camera error while losing the very feature we care about. Query a larger aperture only where the observed frequency coverage supports it, or label the extrapolated region explicitly.
