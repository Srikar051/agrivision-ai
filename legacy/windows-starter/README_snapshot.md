# Early AgriVision work

This snapshot preserves the source from the original Windows project. The root
of this repository contains the current tested Phase 1 application.

- `app/`, `templates/` and `static/` preserve the original application.
- `training/` contains the earlier training, evaluation, error inspection and
  Grad-CAM review tools.
- `tools/` and `experiments/` contain dataset preparation, grouped and LeafSafe
  splits, duplicate and leakage checks, PlantDoc and PlantWild review, and
  out-of-distribution experiments. These include efficient-network features,
  nearest-neighbor tests, classwise thresholds and failure analysis.
- `tests/`, `reports/` and `models/` contain the available source tests,
  text evidence and model metadata included in this snapshot.

The early scripts were preserved for reference. Their original dataset paths
and environments may need to be configured before rerunning them. The Phase 1
report records the validation scope of the current application. Raw datasets,
local virtual environments and cached files can be provisioned separately.
