# Recomputed tables

### First site, noise variant (primary): macro-F1 on 294 real crops of 98 elements

| condition | held-out renders | macro-F1 | 95 % low | 95 % high | seeds | seed SD | floor progress error |
|---|---|---|---|---|---|---|---|
| plain | 0.988 | 0.503 | 0.371 | 0.611 | 0.497 0.548 0.465 | 0.042 | 0.556 |
| appearance | 0.977 | 0.818 | 0.701 | 0.902 | 0.836 0.810 0.808 | 0.015 | 0.082 |
| clutter | 0.957 | 0.686 | 0.552 | 0.780 | 0.617 0.735 0.706 | 0.061 | 0.373 |
| vlm_qwen25vl7b |  | 0.634 | 0.529 | 0.728 | 0.634 |  | 0.302 |
| constant_concrete |  | 0.464 | 0.443 | 0.481 | 0.464 |  | 0.135 |

Interval: bootstrap over elements, 10,000 draws, default_rng(0). It does not cover training seeds.

### First site, noise variant (primary): paired differences in macro-F1

| difference | value | 95 % low | 95 % high |
|---|---|---|---|
| clutter minus plain | +0.182 | +0.067 | +0.297 |
| clutter minus vlm_qwen25vl7b | +0.052 | -0.096 | +0.191 |
| appearance minus plain | +0.315 | +0.207 | +0.427 |
| clutter minus appearance | -0.132 | -0.195 | -0.078 |
| appearance minus vlm_qwen25vl7b | +0.185 | +0.048 | +0.312 |
| H1: plain on held-out renders minus plain on real crops | +0.484 | +0.377 | +0.617 |

### First site, noise variant (primary): wrong answers by type, all seeds together

| condition | answers | wrong | false starter bars | false formwork | missed formwork |
|---|---|---|---|---|---|
| plain | 882 | 556 (63.0 %) | 489 (55.4 %) | 60 (6.8 %) | 7 (0.8 %) |
| appearance | 882 | 145 (16.4 %) | 91 (10.3 %) | 19 (2.2 %) | 35 (4.0 %) |
| clutter | 882 | 396 (44.9 %) | 372 (42.2 %) | 9 (1.0 %) | 15 (1.7 %) |
| vlm_qwen25vl7b | 294 | 87 (29.6 %) | 0 (0.0 %) | 87 (29.6 %) | 0 (0.0 %) |
| constant_concrete | 294 | 39 (13.3 %) | 0 (0.0 %) | 0 (0.0 %) | 39 (13.3 %) |

False formwork is concrete read as formwork. Missed formwork is formwork read as concrete.

### First site, noise variant (primary): recall of each true state, all seeds together

| condition | formwork | concrete |
|---|---|---|
| plain | 0.504 | 0.349 |
| appearance | 0.675 | 0.860 |
| clutter | 0.556 | 0.550 |
| vlm_qwen25vl7b | 1.000 | 0.659 |
| constant_concrete | 0.000 | 1.000 |

No element of this test shows starter bars.

### First site, noise variant (primary): macro-F1 of each storey alone

| storey | condition | macro-F1 | 95 % low | 95 % high |
|---|---|---|---|---|
| lower storey, 50 elements | plain | 0.562 | 0.429 | 0.678 |
| lower storey, 50 elements | appearance | 0.967 | 0.934 | 0.993 |
| lower storey, 50 elements | clutter | 0.755 | 0.674 | 0.825 |
| lower storey, 50 elements | vlm_qwen25vl7b | 0.997 | 0.990 | 1.000 |
| lower storey, 50 elements | constant_concrete | 1.000 | 1.000 | 1.000 |
| upper storey, 48 elements | plain | 0.467 | 0.321 | 0.592 |
| upper storey, 48 elements | appearance | 0.770 | 0.636 | 0.876 |
| upper storey, 48 elements | clutter | 0.637 | 0.490 | 0.748 |
| upper storey, 48 elements | vlm_qwen25vl7b | 0.391 | 0.269 | 0.508 |
| upper storey, 48 elements | constant_concrete | 0.422 | 0.377 | 0.461 |

The lower storey shows only concrete, so its value measures false alarms.

### First site, noise variant (primary): only formwork and concrete allowed

| condition | macro-F1 | 95 % low | 95 % high |
|---|---|---|---|
| plain | 0.664 | 0.556 | 0.757 |
| appearance | 0.837 | 0.719 | 0.921 |
| clutter | 0.813 | 0.691 | 0.902 |
| vlm_qwen25vl7b | 0.634 | 0.529 | 0.728 |
| constant_concrete | 0.464 | 0.443 | 0.481 |
| clutter minus plain | +0.149 | +0.063 | +0.233 |
| clutter minus vlm_qwen25vl7b | +0.180 | +0.050 | +0.298 |
| appearance minus plain | +0.172 | +0.086 | +0.256 |
| clutter minus appearance | -0.023 | -0.051 | -0.000 |
| appearance minus vlm_qwen25vl7b | +0.203 | +0.070 | +0.326 |

A second reading, designed after development results. It does not replace the main result.

### First site, zero-noise variant (sensitivity check): macro-F1 on 294 real crops of 98 elements

| condition | held-out renders | macro-F1 | 95 % low | 95 % high | seeds | seed SD | floor progress error |
|---|---|---|---|---|---|---|---|
| plain | 0.988 | 0.502 | 0.378 | 0.604 | 0.463 0.531 0.512 | 0.035 | 0.581 |
| appearance | 0.977 | 0.825 | 0.710 | 0.908 | 0.823 0.812 0.840 | 0.014 | 0.083 |
| clutter | 0.957 | 0.696 | 0.567 | 0.787 | 0.620 0.740 0.727 | 0.066 | 0.386 |
| vlm_qwen25vl7b |  | 0.617 | 0.514 | 0.712 | 0.617 |  | 0.312 |
| constant_concrete |  | 0.464 | 0.443 | 0.481 | 0.464 |  | 0.135 |

Interval: bootstrap over elements, 10,000 draws, default_rng(0). It does not cover training seeds.

### First site, zero-noise variant (sensitivity check): paired differences in macro-F1

| difference | value | 95 % low | 95 % high |
|---|---|---|---|
| clutter minus plain | +0.194 | +0.096 | +0.297 |
| clutter minus vlm_qwen25vl7b | +0.079 | -0.066 | +0.216 |
| appearance minus plain | +0.323 | +0.235 | +0.420 |
| clutter minus appearance | -0.129 | -0.183 | -0.078 |
| appearance minus vlm_qwen25vl7b | +0.208 | +0.074 | +0.334 |
| H1: plain on held-out renders minus plain on real crops | +0.486 | +0.384 | +0.609 |

### First site, zero-noise variant (sensitivity check): wrong answers by type, all seeds together

| condition | answers | wrong | false starter bars | false formwork | missed formwork |
|---|---|---|---|---|---|
| plain | 882 | 574 (65.1 %) | 511 (57.9 %) | 57 (6.5 %) | 6 (0.7 %) |
| appearance | 882 | 145 (16.4 %) | 96 (10.9 %) | 15 (1.7 %) | 34 (3.9 %) |
| clutter | 882 | 399 (45.2 %) | 384 (43.5 %) | 6 (0.7 %) | 9 (1.0 %) |
| vlm_qwen25vl7b | 294 | 92 (31.3 %) | 0 (0.0 %) | 91 (31.0 %) | 1 (0.3 %) |
| constant_concrete | 294 | 39 (13.3 %) | 0 (0.0 %) | 0 (0.0 %) | 39 (13.3 %) |

False formwork is concrete read as formwork. Missed formwork is formwork read as concrete.

### First site, zero-noise variant (sensitivity check): recall of each true state, all seeds together

| condition | formwork | concrete |
|---|---|---|
| plain | 0.530 | 0.322 |
| appearance | 0.675 | 0.860 |
| clutter | 0.573 | 0.544 |
| vlm_qwen25vl7b | 0.974 | 0.643 |
| constant_concrete | 0.000 | 1.000 |

No element of this test shows starter bars.

### First site, zero-noise variant (sensitivity check): macro-F1 of each storey alone

| storey | condition | macro-F1 | 95 % low | 95 % high |
|---|---|---|---|---|
| lower storey, 50 elements | plain | 0.549 | 0.416 | 0.665 |
| lower storey, 50 elements | appearance | 0.969 | 0.937 | 0.993 |
| lower storey, 50 elements | clutter | 0.748 | 0.667 | 0.818 |
| lower storey, 50 elements | vlm_qwen25vl7b | 0.997 | 0.990 | 1.000 |
| lower storey, 50 elements | constant_concrete | 1.000 | 1.000 | 1.000 |
| upper storey, 48 elements | plain | 0.450 | 0.311 | 0.570 |
| upper storey, 48 elements | appearance | 0.775 | 0.646 | 0.878 |
| upper storey, 48 elements | clutter | 0.647 | 0.506 | 0.754 |
| upper storey, 48 elements | vlm_qwen25vl7b | 0.352 | 0.229 | 0.470 |
| upper storey, 48 elements | constant_concrete | 0.422 | 0.377 | 0.461 |

The lower storey shows only concrete, so its value measures false alarms.

### First site, zero-noise variant (sensitivity check): only formwork and concrete allowed

| condition | macro-F1 | 95 % low | 95 % high |
|---|---|---|---|
| plain | 0.666 | 0.557 | 0.761 |
| appearance | 0.834 | 0.716 | 0.919 |
| clutter | 0.806 | 0.682 | 0.897 |
| vlm_qwen25vl7b | 0.617 | 0.514 | 0.712 |
| constant_concrete | 0.464 | 0.443 | 0.481 |
| clutter minus plain | +0.140 | +0.051 | +0.225 |
| clutter minus vlm_qwen25vl7b | +0.189 | +0.059 | +0.307 |
| appearance minus plain | +0.168 | +0.081 | +0.253 |
| clutter minus appearance | -0.028 | -0.060 | -0.002 |
| appearance minus vlm_qwen25vl7b | +0.217 | +0.088 | +0.337 |

A second reading, designed after development results. It does not replace the main result.

### Second site, 11 November, window crops: 521 crops, 119 elements

| reader | models | balanced accuracy | 95 % low | 95 % high | seeds | seed SD | balanced accuracy, mixed storey | element accuracy | progress error (pp) |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2 heads | 30 | 0.795 | 0.759 | 0.827 | 0.864 0.808 0.714 | 0.076 | 0.486 | 0.806 | 12.5 |
| V-JEPA 2 heads | 30 | 0.700 | 0.674 | 0.727 | 0.753 0.713 0.634 | 0.061 | 0.487 | 0.663 | 22.0 |
| Qwen2.5-VL-7B, zero-shot | 1 | 0.846 | 0.807 | 0.882 | one run |  | 0.702 | 0.825 | 9.6 |
| Qwen2.5-VL-3B, tuned | 3 | 0.914 | 0.882 | 0.940 | 0.960 0.874 0.908 | 0.043 | 0.714 | 0.929 | 4.5 |
| Qwen3-VL-8B, zero-shot | 1 | 0.938 | 0.901 | 0.967 | one run |  | 0.926 | 0.924 | 4.6 |
| Qwen3-VL-4B, zero-shot | 1 | 0.942 | 0.916 | 0.965 | one run |  | 0.851 | 0.944 | 3.7 |
| Qwen3-VL-4B, tuned | 3 | 0.968 | 0.951 | 0.982 | 0.989 0.941 0.973 | 0.025 | 0.873 | 0.978 | 1.4 |
| Storey majority (reference, uses the labels) |  | 0.931 | 0.898 | 0.965 |  |  | 0.500 | 0.912 | 5.9 |

Interval: bootstrap over elements within each storey, 2,000 draws, default_rng(0).

### Second site, 11 November, window crops: paired differences in balanced accuracy

| difference | storeys | value | 95 % low | 95 % high |
|---|---|---|---|---|
| qwen3vl4b_tuned minus qwen3vl4b_zeroshot | all storeys | +0.026 | +0.002 | +0.051 |
| qwen3vl4b_tuned minus qwen3vl4b_zeroshot | mixed storey | +0.022 | -0.022 | +0.064 |
| qwen3vl4b_tuned minus qwen3vl8b_zeroshot | all storeys | +0.030 | +0.002 | +0.065 |
| qwen3vl4b_tuned minus qwen3vl8b_zeroshot | mixed storey | -0.053 | -0.069 | -0.034 |
| qwen3vl4b_tuned minus qwen25vl3b_tuned | all storeys | +0.054 | +0.036 | +0.075 |
| qwen3vl4b_tuned minus qwen25vl3b_tuned | mixed storey | +0.159 | +0.111 | +0.231 |

### Second site, 11 November, window crops: wrong answers by storey and true state

| storey | true state | crops | reader | models | wrong (%) |
|---|---|---|---|---|---|
| S1 | concrete | 181 | DINOv2 heads | 30 | 19.6 |
| S1 | concrete | 181 | V-JEPA 2 heads | 30 | 58.8 |
| S1 | concrete | 181 | Qwen2.5-VL-7B, zero-shot | 1 | 22.7 |
| S1 | concrete | 181 | Qwen2.5-VL-3B, tuned | 3 | 8.7 |
| S1 | concrete | 181 | Qwen3-VL-8B, zero-shot | 1 | 3.3 |
| S1 | concrete | 181 | Qwen3-VL-4B, zero-shot | 1 | 3.9 |
| S1 | concrete | 181 | Qwen3-VL-4B, tuned | 3 | 2.9 |
| S2 | concrete | 47 | DINOv2 heads | 30 | 72.9 |
| S2 | concrete | 47 | V-JEPA 2 heads | 30 | 88.4 |
| S2 | concrete | 47 | Qwen2.5-VL-7B, zero-shot | 1 | 59.6 |
| S2 | concrete | 47 | Qwen2.5-VL-3B, tuned | 3 | 48.2 |
| S2 | concrete | 47 | Qwen3-VL-8B, zero-shot | 1 | 12.8 |
| S2 | concrete | 47 | Qwen3-VL-4B, zero-shot | 1 | 29.8 |
| S2 | concrete | 47 | Qwen3-VL-4B, tuned | 3 | 22.7 |
| S2 | formwork | 100 | DINOv2 heads | 30 | 29.9 |
| S2 | formwork | 100 | V-JEPA 2 heads | 30 | 14.2 |
| S2 | formwork | 100 | Qwen2.5-VL-7B, zero-shot | 1 | 0.0 |
| S2 | formwork | 100 | Qwen2.5-VL-3B, tuned | 3 | 9.0 |
| S2 | formwork | 100 | Qwen3-VL-8B, zero-shot | 1 | 2.0 |
| S2 | formwork | 100 | Qwen3-VL-4B, zero-shot | 1 | 0.0 |
| S2 | formwork | 100 | Qwen3-VL-4B, tuned | 3 | 2.7 |
| S3 | starter_bars | 193 | DINOv2 heads | 30 | 0.9 |
| S3 | starter_bars | 193 | V-JEPA 2 heads | 30 | 10.9 |
| S3 | starter_bars | 193 | Qwen2.5-VL-7B, zero-shot | 1 | 16.1 |
| S3 | starter_bars | 193 | Qwen2.5-VL-3B, tuned | 3 | 0.0 |
| S3 | starter_bars | 193 | Qwen3-VL-8B, zero-shot | 1 | 11.4 |
| S3 | starter_bars | 193 | Qwen3-VL-4B, zero-shot | 1 | 8.3 |
| S3 | starter_bars | 193 | Qwen3-VL-4B, tuned | 3 | 0.0 |

S2 is the mixed storey of 11 November. Counted after scoring.

### Second site, 11 November, window crops: differences between the simulators

| reader | difference | storeys | value | 95 % low | 95 % high | seeds |
|---|---|---|---|---|---|---|
| dinov2_head | isaac minus 2.5-d | all storeys | +0.060 | +0.034 | +0.087 | +0.015 +0.118 +0.048 |
| dinov2_head | isaac minus browser | all storeys | +0.182 | +0.162 | +0.202 | +0.050 +0.129 +0.366 |
| dinov2_head | browser minus 2.5-d | all storeys | -0.122 | -0.143 | -0.100 | -0.036 -0.011 -0.319 |
| dinov2_head | isaac minus 2.5-d | mixed storey | -0.059 | -0.098 | -0.011 | -0.150 +0.084 -0.112 |
| dinov2_head | isaac minus browser | mixed storey | +0.173 | +0.144 | +0.211 | -0.044 +0.152 +0.412 |
| dinov2_head | browser minus 2.5-d | mixed storey | -0.232 | -0.264 | -0.198 | -0.105 -0.068 -0.523 |
| vjepa2_head | isaac minus 2.5-d | all storeys | +0.146 | +0.114 | +0.180 | +0.070 +0.144 +0.224 |
| vjepa2_head | isaac minus browser | all storeys | -0.008 | -0.035 | +0.021 | -0.017 -0.012 +0.005 |
| vjepa2_head | browser minus 2.5-d | all storeys | +0.154 | +0.123 | +0.184 | +0.087 +0.155 +0.219 |
| vjepa2_head | isaac minus 2.5-d | mixed storey | +0.013 | -0.025 | +0.058 | -0.013 +0.095 -0.044 |
| vjepa2_head | isaac minus browser | mixed storey | -0.011 | -0.063 | +0.040 | -0.043 +0.020 -0.011 |
| vjepa2_head | browser minus 2.5-d | mixed storey | +0.024 | -0.028 | +0.083 | +0.030 +0.075 -0.033 |
| qwen25vl3b_tuned | isaac minus 2.5-d | all storeys | +0.081 | +0.053 | +0.111 | +0.081 |
| qwen25vl3b_tuned | isaac minus browser | all storeys | -0.018 | -0.027 | -0.010 | -0.018 |
| qwen25vl3b_tuned | browser minus 2.5-d | all storeys | +0.099 | +0.072 | +0.129 | +0.099 |
| qwen25vl3b_tuned | isaac minus 2.5-d | mixed storey | -0.067 | -0.133 | -0.003 | -0.067 |
| qwen25vl3b_tuned | isaac minus browser | mixed storey | -0.071 | -0.105 | -0.047 | -0.071 |
| qwen25vl3b_tuned | browser minus 2.5-d | mixed storey | +0.004 | -0.064 | +0.073 | +0.004 |

Mean over the training sets of each simulator (2.5-D: 2, browser: 2, Isaac Sim: 6). Post hoc.

### Second site, 11 November, window crops: every training set

| reader | training set | balanced accuracy | seed SD | seeds |
|---|---|---|---|---|
| dinov2_head | sim25d | 0.783 | 0.047 | 0.830 0.737 0.782 |
| dinov2_head | sim25d_nosite | 0.784 | 0.097 | 0.895 0.740 0.716 |
| dinov2_head | browser | 0.681 | 0.169 | 0.807 0.746 0.489 |
| dinov2_head | browser_nosite | 0.643 | 0.244 | 0.846 0.710 0.372 |
| dinov2_head | isaac_varied | 0.847 | 0.091 | 0.924 0.871 0.746 |
| dinov2_head | isaac_varied_nosite | 0.829 | 0.093 | 0.917 0.839 0.731 |
| dinov2_head | isaac_single | 0.789 | 0.038 | 0.746 0.812 0.810 |
| dinov2_head | isaac_single_nosite | 0.812 | 0.025 | 0.827 0.783 0.825 |
| dinov2_head | isaac_even | 0.910 | 0.030 | 0.927 0.927 0.875 |
| dinov2_head | isaac_even_nosite | 0.876 | 0.071 | 0.923 0.909 0.794 |
| vjepa2_head | sim25d | 0.602 | 0.128 | 0.717 0.624 0.464 |
| vjepa2_head | sim25d_nosite | 0.562 | 0.112 | 0.671 0.567 0.447 |
| vjepa2_head | browser | 0.760 | 0.047 | 0.800 0.773 0.709 |
| vjepa2_head | browser_nosite | 0.710 | 0.063 | 0.762 0.729 0.640 |
| vjepa2_head | isaac_varied | 0.770 | 0.038 | 0.811 0.764 0.736 |
| vjepa2_head | isaac_varied_nosite | 0.702 | 0.025 | 0.727 0.704 0.677 |
| vjepa2_head | isaac_single | 0.748 | 0.053 | 0.805 0.741 0.699 |
| vjepa2_head | isaac_single_nosite | 0.680 | 0.080 | 0.739 0.713 0.589 |
| vjepa2_head | isaac_even | 0.752 | 0.046 | 0.779 0.779 0.699 |
| vjepa2_head | isaac_even_nosite | 0.711 | 0.030 | 0.722 0.734 0.676 |
| qwen25vl3b_tuned | sim25d | 0.777 |  | 0.777 |
| qwen25vl3b_tuned | sim25d_nosite | 0.908 |  | 0.908 |
| qwen25vl3b_tuned | browser | 0.944 |  | 0.944 |
| qwen25vl3b_tuned | browser_nosite | 0.939 |  | 0.939 |
| qwen25vl3b_tuned | isaac_varied | 0.914 | 0.043 | 0.960 0.874 0.908 |
| qwen25vl3b_tuned | isaac_varied_nosite | 0.892 |  | 0.892 |
| qwen25vl3b_tuned | isaac_single | 0.941 |  | 0.941 |
| qwen25vl3b_tuned | isaac_single_nosite | 0.901 |  | 0.901 |
| qwen25vl3b_tuned | isaac_even | 0.941 |  | 0.941 |
| qwen25vl3b_tuned | isaac_even_nosite | 0.904 |  | 0.904 |

### Second site, 11 November, mask crops: 521 crops, 119 elements

| reader | models | balanced accuracy | 95 % low | 95 % high | seeds | seed SD | balanced accuracy, mixed storey | element accuracy | progress error (pp) |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2 heads | 10 | 0.874 | 0.853 | 0.893 | seed 0 only |  | 0.717 | 0.894 | 7.1 |
| V-JEPA 2 heads | 10 | 0.802 | 0.778 | 0.824 | seed 0 only |  | 0.682 | 0.794 | 12.4 |
| Qwen2.5-VL-7B, zero-shot | 1 | 0.783 | 0.749 | 0.815 | one run |  | 0.761 | 0.791 | 12.4 |
| Qwen2.5-VL-3B, tuned | 1 | 0.938 | 0.907 | 0.962 | seed 0 only |  | 0.871 | 0.963 | 2.4 |
| Qwen3-VL-8B, zero-shot | 1 | 0.949 | 0.923 | 0.971 | one run |  | 0.932 | 0.953 | 2.3 |
| Qwen3-VL-4B, zero-shot | 1 | 0.953 | 0.928 | 0.976 | one run |  | 0.862 | 0.961 | 2.6 |
| Qwen3-VL-4B, tuned | 3 | 0.942 | 0.926 | 0.955 | 0.962 0.977 0.886 | 0.048 | 0.910 | 0.970 | 2.0 |

Interval: bootstrap over elements within each storey, 2,000 draws, default_rng(0).

### Second site, 11 November, mask crops: paired differences in balanced accuracy

| difference | storeys | value | 95 % low | 95 % high |
|---|---|---|---|---|
| qwen3vl4b_tuned minus qwen3vl4b_zeroshot | all storeys | -0.012 | -0.033 | +0.010 |
| qwen3vl4b_tuned minus qwen3vl4b_zeroshot | mixed storey | +0.048 | -0.033 | +0.106 |
| qwen3vl4b_tuned minus qwen3vl8b_zeroshot | all storeys | -0.007 | -0.030 | +0.017 |
| qwen3vl4b_tuned minus qwen3vl8b_zeroshot | mixed storey | -0.022 | -0.073 | +0.028 |
| qwen3vl4b_tuned minus qwen25vl3b_tuned | all storeys | +0.004 | -0.018 | +0.030 |
| qwen3vl4b_tuned minus qwen25vl3b_tuned | mixed storey | +0.039 | -0.013 | +0.108 |

### Second site, 11 November, mask crops: wrong answers by storey and true state

| storey | true state | crops | reader | models | wrong (%) |
|---|---|---|---|---|---|
| S1 | concrete | 181 | DINOv2 heads | 10 | 7.2 |
| S1 | concrete | 181 | V-JEPA 2 heads | 10 | 34.6 |
| S1 | concrete | 181 | Qwen2.5-VL-7B, zero-shot | 1 | 21.0 |
| S1 | concrete | 181 | Qwen2.5-VL-3B, tuned | 1 | 3.9 |
| S1 | concrete | 181 | Qwen3-VL-8B, zero-shot | 1 | 1.7 |
| S1 | concrete | 181 | Qwen3-VL-4B, zero-shot | 1 | 3.3 |
| S1 | concrete | 181 | Qwen3-VL-4B, tuned | 3 | 3.1 |
| S2 | concrete | 47 | DINOv2 heads | 10 | 36.8 |
| S2 | concrete | 47 | V-JEPA 2 heads | 10 | 58.3 |
| S2 | concrete | 47 | Qwen2.5-VL-7B, zero-shot | 1 | 46.8 |
| S2 | concrete | 47 | Qwen2.5-VL-3B, tuned | 1 | 14.9 |
| S2 | concrete | 47 | Qwen3-VL-8B, zero-shot | 1 | 10.6 |
| S2 | concrete | 47 | Qwen3-VL-4B, zero-shot | 1 | 27.7 |
| S2 | concrete | 47 | Qwen3-VL-4B, tuned | 3 | 17.0 |
| S2 | formwork | 100 | DINOv2 heads | 10 | 19.8 |
| S2 | formwork | 100 | V-JEPA 2 heads | 10 | 5.3 |
| S2 | formwork | 100 | Qwen2.5-VL-7B, zero-shot | 1 | 1.0 |
| S2 | formwork | 100 | Qwen2.5-VL-3B, tuned | 1 | 11.0 |
| S2 | formwork | 100 | Qwen3-VL-8B, zero-shot | 1 | 3.0 |
| S2 | formwork | 100 | Qwen3-VL-4B, zero-shot | 1 | 0.0 |
| S2 | formwork | 100 | Qwen3-VL-4B, tuned | 3 | 1.0 |
| S3 | starter_bars | 193 | DINOv2 heads | 10 | 4.7 |
| S3 | starter_bars | 193 | V-JEPA 2 heads | 10 | 14.5 |
| S3 | starter_bars | 193 | Qwen2.5-VL-7B, zero-shot | 1 | 37.8 |
| S3 | starter_bars | 193 | Qwen2.5-VL-3B, tuned | 1 | 1.6 |
| S3 | starter_bars | 193 | Qwen3-VL-8B, zero-shot | 1 | 8.8 |
| S3 | starter_bars | 193 | Qwen3-VL-4B, zero-shot | 1 | 5.7 |
| S3 | starter_bars | 193 | Qwen3-VL-4B, tuned | 3 | 10.5 |

S2 is the mixed storey of 11 November. Counted after scoring.

### Second site, 11 November, mask crops: differences between the simulators

| reader | difference | storeys | value | 95 % low | 95 % high | seeds |
|---|---|---|---|---|---|---|
| dinov2_head | isaac minus 2.5-d | all storeys | +0.260 | +0.230 | +0.290 | +0.260 |
| dinov2_head | isaac minus browser | all storeys | -0.036 | -0.055 | -0.014 | -0.036 |
| dinov2_head | browser minus 2.5-d | all storeys | +0.296 | +0.266 | +0.325 | +0.296 |
| dinov2_head | isaac minus 2.5-d | mixed storey | +0.233 | +0.172 | +0.301 | +0.233 |
| dinov2_head | isaac minus browser | mixed storey | -0.128 | -0.167 | -0.081 | -0.128 |
| dinov2_head | browser minus 2.5-d | mixed storey | +0.361 | +0.295 | +0.435 | +0.361 |
| vjepa2_head | isaac minus 2.5-d | all storeys | +0.216 | +0.173 | +0.261 | +0.216 |
| vjepa2_head | isaac minus browser | all storeys | -0.037 | -0.063 | -0.011 | -0.037 |
| vjepa2_head | browser minus 2.5-d | all storeys | +0.253 | +0.215 | +0.292 | +0.253 |
| vjepa2_head | isaac minus 2.5-d | mixed storey | +0.332 | +0.263 | +0.413 | +0.332 |
| vjepa2_head | isaac minus browser | mixed storey | +0.056 | -0.023 | +0.152 | +0.056 |
| vjepa2_head | browser minus 2.5-d | mixed storey | +0.276 | +0.204 | +0.341 | +0.276 |
| qwen25vl3b_tuned | isaac minus 2.5-d | all storeys | -0.007 | -0.024 | +0.009 | -0.007 |
| qwen25vl3b_tuned | isaac minus browser | all storeys | -0.020 | -0.037 | -0.005 | -0.020 |
| qwen25vl3b_tuned | browser minus 2.5-d | all storeys | +0.013 | -0.002 | +0.028 | +0.013 |
| qwen25vl3b_tuned | isaac minus 2.5-d | mixed storey | -0.099 | -0.151 | -0.056 | -0.099 |
| qwen25vl3b_tuned | isaac minus browser | mixed storey | -0.082 | -0.128 | -0.045 | -0.082 |
| qwen25vl3b_tuned | browser minus 2.5-d | mixed storey | -0.018 | -0.050 | +0.013 | -0.018 |

Mean over the training sets of each simulator (2.5-D: 2, browser: 2, Isaac Sim: 6). Post hoc.

### Second site, 18 November, window crops: 349 crops, 93 elements

| reader | models | accuracy | 95 % low | 95 % high | seeds | seed SD | balanced accuracy, mixed storey | element accuracy | progress error (pp) |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2 heads | 30 | 0.811 | 0.781 | 0.838 | 0.879 0.831 0.723 | 0.079 |  | 0.796 | 13.4 |
| V-JEPA 2 heads | 30 | 0.750 | 0.713 | 0.786 | 0.800 0.767 0.684 | 0.060 |  | 0.800 | 13.2 |
| Qwen2.5-VL-7B, zero-shot | 1 | 0.934 | 0.906 | 0.959 | one run |  |  | 0.968 | 1.8 |
| Qwen2.5-VL-3B, tuned | 3 | 0.912 | 0.879 | 0.940 | 0.963 0.911 0.862 | 0.050 |  | 0.946 | 3.5 |
| Qwen3-VL-8B, zero-shot | 1 | 0.991 | 0.980 | 1.000 | one run |  |  | 0.988 | 0.8 |
| Qwen3-VL-4B, zero-shot | 1 | 0.994 | 0.985 | 1.000 | one run |  |  | 0.988 | 0.8 |
| Qwen3-VL-4B, tuned | 3 | 0.981 | 0.965 | 0.992 | 0.986 0.994 0.963 | 0.016 |  | 0.976 | 1.6 |
| Storey majority (reference, uses the labels) |  | 0.994 | 0.985 | 1.000 |  |  |  | 0.988 | 0.8 |

Interval: bootstrap over elements within each storey, 2,000 draws, default_rng(0).

### Second site, 18 November, window crops: paired differences in accuracy

| difference | storeys | value | 95 % low | 95 % high |
|---|---|---|---|---|
| qwen3vl4b_tuned minus qwen3vl4b_zeroshot | all storeys | -0.013 | -0.030 | +0.000 |
| qwen3vl4b_tuned minus qwen3vl8b_zeroshot | all storeys | -0.011 | -0.022 | +0.000 |
| qwen3vl4b_tuned minus qwen25vl3b_tuned | all storeys | +0.069 | +0.046 | +0.097 |

### Second site, 18 November, window crops: wrong answers by storey and true state

| storey | true state | crops | reader | models | wrong (%) |
|---|---|---|---|---|---|
| S2 | concrete | 190 | DINOv2 heads | 30 | 13.1 |
| S2 | concrete | 190 | V-JEPA 2 heads | 30 | 33.7 |
| S2 | concrete | 190 | Qwen2.5-VL-7B, zero-shot | 1 | 10.5 |
| S2 | concrete | 190 | Qwen2.5-VL-3B, tuned | 3 | 1.9 |
| S2 | concrete | 190 | Qwen3-VL-8B, zero-shot | 1 | 0.0 |
| S2 | concrete | 190 | Qwen3-VL-4B, zero-shot | 1 | 0.0 |
| S2 | concrete | 190 | Qwen3-VL-4B, tuned | 3 | 0.0 |
| S3 | formwork | 157 | DINOv2 heads | 30 | 25.6 |
| S3 | formwork | 157 | V-JEPA 2 heads | 30 | 14.1 |
| S3 | formwork | 157 | Qwen2.5-VL-7B, zero-shot | 1 | 0.6 |
| S3 | formwork | 157 | Qwen2.5-VL-3B, tuned | 3 | 16.6 |
| S3 | formwork | 157 | Qwen3-VL-8B, zero-shot | 1 | 0.6 |
| S3 | formwork | 157 | Qwen3-VL-4B, zero-shot | 1 | 0.0 |
| S3 | formwork | 157 | Qwen3-VL-4B, tuned | 3 | 4.2 |
| S3 | starter_bars | 2 | DINOv2 heads | 30 | 45.0 |
| S3 | starter_bars | 2 | V-JEPA 2 heads | 30 | 58.3 |
| S3 | starter_bars | 2 | Qwen2.5-VL-7B, zero-shot | 1 | 100.0 |
| S3 | starter_bars | 2 | Qwen2.5-VL-3B, tuned | 3 | 50.0 |
| S3 | starter_bars | 2 | Qwen3-VL-8B, zero-shot | 1 | 100.0 |
| S3 | starter_bars | 2 | Qwen3-VL-4B, zero-shot | 1 | 100.0 |
| S3 | starter_bars | 2 | Qwen3-VL-4B, tuned | 3 | 0.0 |

Counted after scoring.

### Second site, 18 November, window crops: differences between the simulators

| reader | difference | storeys | value | 95 % low | 95 % high | seeds |
|---|---|---|---|---|---|---|
| dinov2_head | isaac minus 2.5-d | all storeys | +0.136 | +0.091 | +0.180 | +0.050 +0.221 +0.137 |
| dinov2_head | isaac minus browser | all storeys | +0.318 | +0.276 | +0.362 | +0.106 +0.260 +0.589 |
| dinov2_head | browser minus 2.5-d | all storeys | -0.182 | -0.215 | -0.152 | -0.056 -0.039 -0.453 |
| vjepa2_head | isaac minus 2.5-d | all storeys | +0.205 | +0.162 | +0.250 | +0.170 +0.192 +0.254 |
| vjepa2_head | isaac minus browser | all storeys | -0.021 | -0.047 | +0.007 | -0.014 -0.021 -0.027 |
| vjepa2_head | browser minus 2.5-d | all storeys | +0.226 | +0.176 | +0.276 | +0.185 +0.213 +0.281 |
| qwen25vl3b_tuned | isaac minus 2.5-d | all storeys | +0.154 | +0.120 | +0.188 | +0.154 |
| qwen25vl3b_tuned | isaac minus browser | all storeys | -0.008 | -0.018 | +0.002 | -0.008 |
| qwen25vl3b_tuned | browser minus 2.5-d | all storeys | +0.162 | +0.127 | +0.199 | +0.162 |

Mean over the training sets of each simulator (2.5-D: 2, browser: 2, Isaac Sim: 6). Post hoc.

### Second site, 18 November, window crops: every training set

| reader | training set | accuracy | seed SD | seeds |
|---|---|---|---|---|
| dinov2_head | sim25d | 0.729 | 0.047 | 0.782 0.693 0.711 |
| dinov2_head | sim25d_nosite | 0.803 | 0.117 | 0.937 0.719 0.754 |
| dinov2_head | browser | 0.600 | 0.178 | 0.716 0.688 0.395 |
| dinov2_head | browser_nosite | 0.567 | 0.370 | 0.891 0.648 0.163 |
| dinov2_head | isaac_varied | 0.908 | 0.060 | 0.946 0.940 0.840 |
| dinov2_head | isaac_varied_nosite | 0.892 | 0.070 | 0.954 0.905 0.817 |
| dinov2_head | isaac_single | 0.849 | 0.075 | 0.762 0.897 0.888 |
| dinov2_head | isaac_single_nosite | 0.861 | 0.022 | 0.842 0.854 0.885 |
| dinov2_head | isaac_even | 0.968 | 0.027 | 0.977 0.989 0.937 |
| dinov2_head | isaac_even_nosite | 0.934 | 0.077 | 0.977 0.980 0.845 |
| vjepa2_head | sim25d | 0.623 | 0.145 | 0.762 0.633 0.473 |
| vjepa2_head | sim25d_nosite | 0.541 | 0.055 | 0.559 0.585 0.479 |
| vjepa2_head | browser | 0.848 | 0.065 | 0.883 0.888 0.774 |
| vjepa2_head | browser_nosite | 0.768 | 0.036 | 0.808 0.756 0.739 |
| vjepa2_head | isaac_varied | 0.877 | 0.032 | 0.905 0.883 0.842 |
| vjepa2_head | isaac_varied_nosite | 0.796 | 0.020 | 0.799 0.814 0.774 |
| vjepa2_head | isaac_single | 0.794 | 0.073 | 0.877 0.762 0.742 |
| vjepa2_head | isaac_single_nosite | 0.726 | 0.081 | 0.794 0.748 0.636 |
| vjepa2_head | isaac_even | 0.804 | 0.072 | 0.814 0.871 0.728 |
| vjepa2_head | isaac_even_nosite | 0.726 | 0.072 | 0.797 0.728 0.653 |
| qwen25vl3b_tuned | sim25d | 0.679 |  | 0.679 |
| qwen25vl3b_tuned | sim25d_nosite | 0.926 |  | 0.926 |
| qwen25vl3b_tuned | browser | 0.977 |  | 0.977 |
| qwen25vl3b_tuned | browser_nosite | 0.951 |  | 0.951 |
| qwen25vl3b_tuned | isaac_varied | 0.912 | 0.050 | 0.963 0.911 0.862 |
| qwen25vl3b_tuned | isaac_varied_nosite | 0.888 |  | 0.888 |
| qwen25vl3b_tuned | isaac_single | 0.991 |  | 0.991 |
| qwen25vl3b_tuned | isaac_single_nosite | 0.946 |  | 0.946 |
| qwen25vl3b_tuned | isaac_even | 0.991 |  | 0.991 |
| qwen25vl3b_tuned | isaac_even_nosite | 0.957 |  | 0.957 |

### Second site, 18 November, mask crops: 349 crops, 93 elements

| reader | models | accuracy | 95 % low | 95 % high | seeds | seed SD | balanced accuracy, mixed storey | element accuracy | progress error (pp) |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2 heads | 10 | 0.885 | 0.864 | 0.904 | seed 0 only |  |  | 0.877 | 7.8 |
| V-JEPA 2 heads | 10 | 0.822 | 0.797 | 0.844 | seed 0 only |  |  | 0.853 | 9.5 |
| Qwen2.5-VL-7B, zero-shot | 1 | 0.802 | 0.739 | 0.858 | one run |  |  | 0.818 | 10.1 |
| Qwen2.5-VL-3B, tuned | 1 | 0.934 | 0.902 | 0.961 | seed 0 only |  |  | 0.964 | 1.6 |
| Qwen3-VL-8B, zero-shot | 1 | 0.977 | 0.960 | 0.991 | one run |  |  | 0.988 | 0.8 |
| Qwen3-VL-4B, zero-shot | 1 | 0.991 | 0.980 | 1.000 | one run |  |  | 0.988 | 0.8 |
| Qwen3-VL-4B, tuned | 3 | 0.973 | 0.954 | 0.988 | 0.960 0.983 0.977 | 0.012 |  | 0.984 | 0.8 |

Interval: bootstrap over elements within each storey, 2,000 draws, default_rng(0).

### Second site, 18 November, mask crops: paired differences in accuracy

| difference | storeys | value | 95 % low | 95 % high |
|---|---|---|---|---|
| qwen3vl4b_tuned minus qwen3vl4b_zeroshot | all storeys | -0.018 | -0.034 | -0.006 |
| qwen3vl4b_tuned minus qwen3vl8b_zeroshot | all storeys | -0.004 | -0.020 | +0.012 |
| qwen3vl4b_tuned minus qwen25vl3b_tuned | all storeys | +0.039 | +0.017 | +0.064 |

### Second site, 18 November, mask crops: wrong answers by storey and true state

| storey | true state | crops | reader | models | wrong (%) |
|---|---|---|---|---|---|
| S2 | concrete | 190 | DINOv2 heads | 10 | 3.5 |
| S2 | concrete | 190 | V-JEPA 2 heads | 10 | 27.6 |
| S2 | concrete | 190 | Qwen2.5-VL-7B, zero-shot | 1 | 33.7 |
| S2 | concrete | 190 | Qwen2.5-VL-3B, tuned | 1 | 0.5 |
| S2 | concrete | 190 | Qwen3-VL-8B, zero-shot | 1 | 1.1 |
| S2 | concrete | 190 | Qwen3-VL-4B, zero-shot | 1 | 0.0 |
| S2 | concrete | 190 | Qwen3-VL-4B, tuned | 3 | 2.3 |
| S3 | formwork | 157 | DINOv2 heads | 10 | 20.2 |
| S3 | formwork | 157 | V-JEPA 2 heads | 10 | 5.1 |
| S3 | formwork | 157 | Qwen2.5-VL-7B, zero-shot | 1 | 1.9 |
| S3 | formwork | 157 | Qwen2.5-VL-3B, tuned | 1 | 12.7 |
| S3 | formwork | 157 | Qwen3-VL-8B, zero-shot | 1 | 2.5 |
| S3 | formwork | 157 | Qwen3-VL-4B, zero-shot | 1 | 0.6 |
| S3 | formwork | 157 | Qwen3-VL-4B, tuned | 3 | 1.9 |
| S3 | starter_bars | 2 | DINOv2 heads | 10 | 90.0 |
| S3 | starter_bars | 2 | V-JEPA 2 heads | 10 | 90.0 |
| S3 | starter_bars | 2 | Qwen2.5-VL-7B, zero-shot | 1 | 100.0 |
| S3 | starter_bars | 2 | Qwen2.5-VL-3B, tuned | 1 | 100.0 |
| S3 | starter_bars | 2 | Qwen3-VL-8B, zero-shot | 1 | 100.0 |
| S3 | starter_bars | 2 | Qwen3-VL-4B, zero-shot | 1 | 100.0 |
| S3 | starter_bars | 2 | Qwen3-VL-4B, tuned | 3 | 100.0 |

Counted after scoring.

### Second site, 18 November, mask crops: differences between the simulators

| reader | difference | storeys | value | 95 % low | 95 % high | seeds |
|---|---|---|---|---|---|---|
| dinov2_head | isaac minus 2.5-d | all storeys | +0.425 | +0.351 | +0.493 | +0.425 |
| dinov2_head | isaac minus browser | all storeys | +0.012 | -0.010 | +0.034 | +0.012 |
| dinov2_head | browser minus 2.5-d | all storeys | +0.413 | +0.344 | +0.478 | +0.413 |
| vjepa2_head | isaac minus 2.5-d | all storeys | +0.484 | +0.416 | +0.555 | +0.484 |
| vjepa2_head | isaac minus browser | all storeys | +0.034 | +0.009 | +0.060 | +0.034 |
| vjepa2_head | browser minus 2.5-d | all storeys | +0.450 | +0.382 | +0.518 | +0.450 |
| qwen25vl3b_tuned | isaac minus 2.5-d | all storeys | +0.086 | +0.054 | +0.122 | +0.086 |
| qwen25vl3b_tuned | isaac minus browser | all storeys | +0.006 | -0.021 | +0.031 | +0.006 |
| qwen25vl3b_tuned | browser minus 2.5-d | all storeys | +0.080 | +0.048 | +0.116 | +0.080 |

Mean over the training sets of each simulator (2.5-D: 2, browser: 2, Isaac Sim: 6). Post hoc.

### 40 held-out scenes, deterministic actions, one flight per scene

| policy | coverage | 95 % low | 95 % high | complete flights | path (m) | refused steps per flight |
|---|---|---|---|---|---|---|
| learned | 0.955 | 0.898 | 0.995 | 36 of 40 | 625.4 | 118.8 |
| greedy | 0.971 | 0.920 | 0.998 | 32 of 40 | 273.9 | 58.1 |
| hybrid | 0.998 | 0.996 | 1.000 | 35 of 40 | 337.4 | 20.9 |
| oracle | 1.000 | 1.000 | 1.000 | 40 of 40 | 266.6 | 0.0 |
| learned_before_isaac | 0.203 | 0.176 | 0.235 | 0 of 40 | 655.0 | 0.2 |

Interval: bootstrap over scenes sorted by name, 2,000 draws, default_rng(0). Scene H36 has the same true map and start as six training scenes; without it the learned policy covers 0.954.

### 40 held-out scenes, deterministic actions: paired differences

| difference | metric | value | 95 % low | 95 % high |
|---|---|---|---|---|
| learned minus greedy | coverage | -0.016 | -0.061 | +0.016 |
| learned minus greedy | path_m | +351.475 | +314.622 | +380.183 |
| learned minus greedy | refused | +60.750 | -24.504 | +158.114 |
| learned minus greedy | success | +0.100 | -0.050 | +0.250 |
| learned minus hybrid | coverage | -0.043 | -0.095 | -0.003 |
| learned minus hybrid | path_m | +287.944 | +254.080 | +314.551 |
| learned minus hybrid | refused | +97.950 | +33.127 | +178.729 |
| learned minus hybrid | success | +0.025 | -0.050 | +0.100 |
| hybrid minus greedy | coverage | +0.027 | -0.000 | +0.075 |
| hybrid minus greedy | path_m | +63.531 | +41.930 | +82.688 |
| hybrid minus greedy | refused | -37.200 | -111.335 | +21.976 |
| hybrid minus greedy | success | +0.075 | -0.100 | +0.225 |

### 40 held-out scenes, sampled actions, one flight per scene

| policy | coverage | 95 % low | 95 % high | complete flights | path (m) | refused steps per flight |
|---|---|---|---|---|---|---|
| learned | 0.999 | 0.996 | 1.000 | 39 of 40 | 647.2 | 31.3 |
| hybrid | 0.994 | 0.989 | 0.998 | 30 of 40 | 483.4 | 37.5 |
| learned_before_isaac | 0.256 | 0.211 | 0.303 | 0 of 40 | 654.7 | 1.5 |

Interval: bootstrap over scenes sorted by name, 2,000 draws, default_rng(0).

### 40 held-out scenes, sampled actions: paired differences

| difference | metric | value | 95 % low | 95 % high |
|---|---|---|---|---|
| learned minus hybrid | coverage | +0.005 | -0.000 | +0.010 |
| learned minus hybrid | path_m | +163.812 | +142.230 | +183.852 |
| learned minus hybrid | refused | -6.175 | -41.462 | +24.252 |
| learned minus hybrid | success | +0.225 | +0.075 | +0.375 |

### 150 random storeys: coverage by prop density, deterministic actions

| policy | low | mid | high | pooled | complete flights |
|---|---|---|---|---|---|
| learned | 0.958 | 0.954 | 0.784 | 0.899 | 109 of 150 |
| learned_rules_off | 0.642 | 0.481 | 0.149 | 0.424 | 14 of 150 |
| learned_before_rules | 0.645 | 0.509 | 0.130 | 0.428 | 10 of 150 |
| learned_before_isaac | 0.658 | 0.535 | 0.113 | 0.435 | 16 of 150 |
| greedy | 1.000 | 1.000 | 1.000 | 1.000 | 150 of 150 |
| hybrid | 1.000 | 1.000 | 0.999 | 1.000 | 148 of 150 |
| oracle | 1.000 | 1.000 | 1.000 | 1.000 | 150 of 150 |

Prop spacing: low 1.4 to 1.6 m, mid 1.1 to 1.4 m, high 0.9 to 1.1 m.

### 150 random storeys: paired differences in coverage

| difference | prop density | value | 95 % low | 95 % high |
|---|---|---|---|---|
| learned minus greedy | low | -0.042 | -0.089 | -0.005 |
| learned minus greedy | mid | -0.046 | -0.086 | -0.016 |
| learned minus greedy | high | -0.216 | -0.302 | -0.134 |
| learned minus greedy | pooled | -0.101 | -0.138 | -0.068 |
| learned minus learned_rules_off | low | +0.315 | +0.235 | +0.401 |
| learned minus learned_rules_off | mid | +0.473 | +0.385 | +0.562 |
| learned minus learned_rules_off | high | +0.635 | +0.548 | +0.722 |
| learned minus learned_rules_off | pooled | +0.475 | +0.430 | +0.521 |
| learned minus learned_before_rules | low | +0.312 | +0.237 | +0.395 |
| learned minus learned_before_rules | mid | +0.446 | +0.363 | +0.528 |
| learned minus learned_before_rules | high | +0.654 | +0.561 | +0.742 |
| learned minus learned_before_rules | pooled | +0.471 | +0.424 | +0.519 |

Interval: bootstrap over the 50 floor plans, 2,000 draws, default_rng(0).

### 150 random storeys: the learned policy with sampled actions

| prop density | coverage | seeds of the action draws | SD | path (m) | complete flights (%) |
|---|---|---|---|---|---|
| low | 0.999 | 0.999 1.000 0.997 | 0.002 | 278.9 | 98.0 |
| mid | 0.995 | 0.998 0.989 0.999 | 0.005 | 305.5 | 96.0 |
| high | 0.924 | 0.937 0.940 0.896 | 0.025 | 439.7 | 74.0 |
| pooled | 0.973 | 0.978 0.976 0.964 | 0.008 | 341.4 | 89.3 |
