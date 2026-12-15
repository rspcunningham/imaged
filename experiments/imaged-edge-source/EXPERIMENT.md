# Experiment to locate the cause of edge overshoot

**Primary question.** If the true object has no rim, which part of the acquisition or reconstruction makes one appear and grow after step 200? A second question is whether the same changes that suppress the rim also erase genuine fine structure. Use the pilot to choose contrasts. Keep the confirmation targets separate.

## 1. Build a target whose answer is known

Create a complex transmission map on the July geometry. Use long isolated steps and opaque squares, bars at the measured group 8 and 9 pitches, clear regions and a set of edges with a deliberately weak, known bright shoulder. Choose a clear amplitude below unity so the true shoulders are feasible. Include a phase-only edge and a mixed amplitude and phase edge in separate patches. Use both orientations and a slanted step. Leave several optical resolution lengths between isolated edges and any other structure. Vary edge location relative to sensor pixels. Keep every evaluation patch fixed in object coordinates. Store the true amplitude and phase as well as the true intensity.

Generate a first **noiseless matched** acquisition with the ImAGeD forward model. Include pixel integration, the original 129 retained illuminations, the real exposure geometry and a fixed, known pupil, gains and backgrounds. Use the same no-ring-3 splits. Do not derive the true calibration from each reconstruction. For example use a unit-gain case and a second known nonuniform gain vector. Run a numerical control that passes the truth and its true calibration through the loss. Its residual must be at numerical precision. Follow up with a finer-grid independent simulator and a larger field of view cropped after propagation to test sampling and boundary assumptions.

For a baseline, compute the edge profile of the true **complex field** projected onto the union of the training pupils before squaring. Use both a hard support and a tapered support and report their effective resolution. An ideal isolated unit step with a rectangular low-pass response has a first peak about 8.95% above the amplitude step, or 18.7% above intensity for a zero-to-one field. This is a scale illustration, not a universal prediction or bound for ptychography. A finite aperture makes sharp edges hard to represent, but it cannot by itself explain which solution this solver selects.

## 2. Separate initial ringing from late amplification

Run the following ladder on the **same simulated frames**. First use fold 0 to identify failures. Then repeat the decisive contrasts on the four folds, several independently generated target placements and fresh noise realizations. Use the original central-image initialization, same optimizer, learning rates and step budget. Save fields, calibration parameters, optimizer state and predictions at 0, 50, 100, 200, 400, 500, 750 and 1,000, with extra saves around interventions. Pair runs by object, optics, noise and initialization.

| Arm | Free during fit | What a difference isolates |
|---|---|---|
| A | Object amplitude only, exact phase on a real amplitude chart | Base error from finite information, representation and optimization |
| B | Complex object, all optics and calibration true | Additional ambiguity from phase |
| C | B plus outer LED gains | Gain freedom alone |
| D | B plus all LED offsets | Additive background freedom alone |
| E | B plus pupil | Optical calibration freedom alone |
| F | Complex object, all gains, offsets and pupil | Interactions in the actual solver |

In arm B repeat from several initial phases and from the exact truth. Compare the original sigmoid-amplitude parameterization with a projected complex-field solver at matched training residuals and comparable resolution. If clean, calibrated solutions differ substantially in edge shape at the same residual, measure the spread before assigning blame to optics. A true-field start with a zero gradient is a numerical sanity check. It is insufficient to show that an ordinary start can recover the truth.

In F copy the complete state at step 200. Continue one branch unchanged. In a second freeze only gains on rings 4–6. In a third fix their **relative** values and permit a single common gain scale across all rings. In a fourth use known true gains. Copy the frozen state at 400 and release the gains in one copy. Track the same differences through step 1,000. Also freeze a comparable number of other nuisance parameters as a control when warranted. A late change on release tests amplification. To test onset, repeat with the gain restriction from initialization. A fixed but incorrect gain is not equivalent to oracle calibration.

## 3. Force competing explanations to make different predictions

For the most informative arms, introduce one error at a time. Choose the range from measurements or calibration uncertainty, plus a deliberately exaggerated positive control. Hold the reconstruction model fixed for the mismatch run. Then give it the true correction and repeat. Change only one input to the simulator at each step.

| Hypothesis | Intervention | Discriminating observation |
|---|---|---|
| Bandwidth or spectral weighting | Change the numerical aperture or outer illumination radius at fixed object. Compare with the corresponding projected truth. | Rim spacing tracks inverse usable bandwidth. Tapering reduces sidelobes at a measurable cost to edge width. |
| Gain–object compensation | Compare B, C and F, freeze and release gains, then give F independent gains. | A growing rim returns when gains are released. The effect shrinks when true relative gains are supplied. |
| Phase or pupil compensation | True versus learned phase and pupil, then inject known aberration or defocus. | A change in the phase or pupil freedom changes the artifact at fixed gains. Check where error goes in the other field component. |
| Inaccurate illumination or coherence | Introduce LED position errors, finite source extent or wavelength spread separately. | The effect increases with the error and falls after matching that nuisance in the inverse model. Directional residuals can identify affected LEDs. |
| Stray light or sensor model | Test spatial backgrounds, dark subtraction, pixel response and Bayer demosaicing separately. | The pattern follows the corresponding nuisance. An accurate sensor or background model reverses the increase. |
| Data boundaries | Simulate a larger field, then fit the crop with and without a larger reconstruction margin. | Crop-dependent or frame-locked ringing changes when the same physical edge moves relative to the border. |
| Noise fitting | Add shot noise and read noise with independent repeats. Separately compare shared and independent dark references. | Late gains in training accuracy fail to transfer to independent repeats. The component that varies across repeats grows with noise. |

Several mechanisms can coexist. If two interventions interact, complete the paired two-by-two comparison before interpreting the main effects. In particular test gain freedom with and without each mismatch that reproduces the real residuals.

## 4. Ask whether the data actually require the rim

An edit with every other variable frozen measures dependence of one solution on one feature. **Profile the loss** by allowing the solution to adapt. Fix the edge positions and white scale using a reference independent of the fitted iterate. Define a signed rim coefficient by projecting the edge profile onto a fixed bright-lobe template, separated from a fitted step height, location and width. Predefine this template on simulation or calibration data. Include the adjacent dark trough as a separate coefficient.

1. Constrain the rim coefficient to a grid that includes zero, ground truth, the observed early and late values, and the intentionally planted shoulder. Use a soft equality penalty or augmented Lagrangian. Check the achieved value and compare only the data term. Keep location, width and overall scale from drifting to evade the constraint.
2. At each value refit the remaining object coordinates to convergence on training data. Start from both high- and low-rim solutions and sweep in both directions. Compare to the same run with gains, then pupil and backgrounds freed. Record primal error and optimization residuals so failed convergence cannot masquerade as a sharp minimum.
3. Evaluate on untouched LEDs and independent repeat exposures. Use identical calibration budgets. On simulated data score with known test gains as well. Include the old local-edit curve as a fixed-parameter comparison. Use the real repeat noise distribution to determine which prediction differences can be resolved.
4. If the refitted curve is flat across a range much wider than the repeat uncertainty allows us to distinguish, the data are weakly informative about that coefficient under the tested model. If only the learned-calibration curve flattens, calibration freedom creates the ambiguity. If even independently calibrated predictions on a known zero-rim target consistently favor a nonzero value, test forward-model mismatch or solver bias. A planted real shoulder must be recoverable before trusting any suppression rule.

## 5. Endpoints and real confirmation

**Primary endpoint** is the change in overshoot error relative to truth from 200 to 1,000 steps. Report its paired change under each intervention along with dark undershoot, width of the 10–90% transition, displacement, integrated absolute profile error, amplitude and valid-region phase error after allowed gauge alignment. Report peak and trough at all edges, including slanted and rotated edges. An image with a lower peak but a wider, displaced or darker edge has not necessarily improved.

**Detail control** uses correct bar count, pitch, orientation, contrast and phase relative to known truth, together with the loss of planted weak shoulders and the false positive rate on empty regions. Report held-out error by ring, edge neighborhood and group 9, as well as the global score. Keep all LEDs in the primary comparison. Use separate random scenes and acquisitions as independent replicates. The four overlapping LED splits are paired checks of sensitivity, not four independent specimens.

For the first physical confirmation, acquire repeat raw frames of a calibrated sharp edge and resolution chart at two translations and a rotation, plus fresh dark frames, an independent high-resolution reference and independently characterized illumination output. Use a calibrated power measurement or reference scatterer for outer darkfield illumination, since a clear field can send almost no direct light into the objective there. Fix the scoring regions, method and calibration choices before inspecting this acquisition. Report which effects follow the specimen and which stay in sensor coordinates.
