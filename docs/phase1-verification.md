# Phase 1 verification

The final regression ran on x86 WSL in an isolated network namespace.

- The screening homepage loaded.
- The rice pest detector identified yellow stem borer.
- Llama through ExecuTorch selected the sourced `inspect_rice_stems`
  action for an Odia follow-up.
- The disease workflow withheld condition-specific advice for an
  unreviewed apple-scab case and returned sourced advice after review.
- A separate Chrome check showed the rice finding, sourced Odia advice,
  and audio playback.

On the same 129 held-out field photos across 17 mapped disease classes,
the previous model got 29 correct and the field-adapted model got 85
correct (65.9%). CPU PyTorch and ONNX agreed on all 129 predictions.

Native Arm execution and validated severity grading remain open.
The Odisha rice demo used national-scope guidance.

## Optional disease crop hint

The expanded offline audit scored 198/291 (68.0%) for image-only
disease screening across 9 crops and 17 evaluated labels. On those
same photos, supplying the correct crop from the dataset raised the
score to 238/291 (81.8%). The candidate offers 14 selectable crops.
The trial measures performance when the supplied crop is correct.

The installed workflow passed offline checks for blank and selected
crop inputs. Crop selection alone did not unlock condition-specific
treatment advice.

The pest audit matched 261/463 annotated class occurrences across
462 test photos. This is an image-level class-presence measure.
