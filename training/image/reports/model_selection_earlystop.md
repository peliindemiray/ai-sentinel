# Early Stopping Experiments

- Dataset: 200,000 images
- Training: 180,000
- Validation: 10,000
- Test: 10,000
- Patience: 5
- Min delta: 0.0001
- Selection metric: Validation loss

## Selected model: ResNet-50

- Completed epochs: 12
- Best epoch: 7
- Validation loss: 0.16295
- Validation Macro-F1: 93.72%
- Internal test accuracy: 92.86%
- External test accuracy: 81%

ResNet-50 was selected based on validation performance.
EfficientNet-B0 achieved higher external test accuracy (86%).
The external benchmark contains 200 previously evaluated images.
The learning rate schedule also differs from the initial experiments.
