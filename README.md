# Doodle Alive

Draw a vehicle. A small neural network names it, and your drawing starts to move.

**Try it:** add your GitHub Pages link here.

- Runs entirely in the browser. Drawings never leave your device.
- Recognises: airplane, bicycle, bus, car, helicopter, motorbike, sailboat, train, truck.
- Tap a moving vehicle to turn it around.

## Rebuild the model
    python export_model.py path/to/vehicle_doodle.joblib

This writes `model.js`. The training script is `vehicle_doodle.py`.

## Credits
Training data: [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset)
by Google, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
