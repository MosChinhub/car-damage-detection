# Car dent and scratch detection

Can a small AI model look at a car photo and decide whether a person needs to check it?

This project trains a YOLO26n model to find dents and scratches. Each photo then gets one of two decisions: **pass**, or **review** by a person.

**Contents:** [Purpose](#purpose) · [Big picture](#big-picture) · [Data](#data) · [Model](#model) · [Training](#training) · [How I tested it](#how-i-tested-it) · [Results](#results) · [Conclusion](#conclusion) · [How to run](#how-to-run)

## Purpose

In visual inspection there are two kinds of mistakes:

- **A miss:** a damaged car passes.
- **A false alarm:** an undamaged car is sent to a person, which wastes their time.

Damage datasets mostly contain damaged cars, so a model trained on one never learns what an undamaged car looks like. I wanted to answer two questions:

1. Does adding photos of undamaged panels to the training data reduce false alarms?
2. Is the model really looking at the damage, or at something else in the photo?

## Big picture

```mermaid
flowchart TD
    A[CarDD<br/>damaged cars] --> P[Model 1: plain]
    A --> G[Model 2: with_good]
    B[Carparts-seg<br/>no-damage panels] --> G
    P --> T[Set a threshold for each model<br/>about 5% of damaged validation photos missed]
    G --> T
    T --> C[Keep the model with<br/>fewer false alarms]
    C --> E[Final test]
    C --> H[Hide-the-damage test]
```

**How a photo gets its decision:** the model draws boxes around possible damage, each with a confidence from 0 to 1. The highest one is the photo's score. If the score reaches the threshold (0.312 for the final model), the photo goes to review. Otherwise it passes.

## Data

| Dataset | What it has | What I use it for |
| --- | --- | --- |
| [CarDD](https://cardd-ustc.github.io/) | 4,000 photos of damaged cars with labelled boxes | Dents and scratches |
| [Carparts-seg](https://docs.ultralytics.com/datasets/segment/carparts-seg) | Car photos with each part outlined | Panels with no damage |

**Damaged photos.** I kept the CarDD photos with a dent or scratch, and left out 1,026 that only had other damage such as cracks or broken glass. I also removed 2 near-duplicate photos that appeared in more than one split.

**No-damage panels.** CarDD has no undamaged cars, so I cropped doors, hoods, bumpers and other panels from Carparts-seg. I checked the crops by hand and deleted any that showed damage.

![How a no-damage panel is cropped](figures/panel_crop.png)

| | Train | Validation | Test |
| --- | --- | --- | --- |
| Damaged photos | 2,099 | 603 | 270 |
| No-damage panels | 241 | 78 | 50 |

## Model

I used **YOLO26n**, the smallest YOLO26 model (about 2.4 million parameters). It finds all the boxes in one pass, and it is small enough to train on a free Colab GPU.

```mermaid
flowchart LR
    I[Photo<br/>resized to 640 px] --> B[Backbone<br/>finds edges, textures and shapes]
    B --> N[Neck<br/>mixes fine detail with the wider view]
    N --> S[Small objects]
    N --> M[Medium objects]
    N --> L[Large objects]
    S --> O[Boxes: dent or scratch<br/>+ confidence]
    M --> O
    L --> O
```

Looking at three sizes matters here, because damage can be a thin scratch or a dent across a whole door.

## Training

I trained two models with the same settings. The only difference is the data:

| Model | Training data |
| --- | --- |
| `plain` | 2,099 damaged photos |
| `with_good` | The same 2,099 photos + 241 no-damage panels |

The no-damage panels have no boxes. They teach the model that sometimes the right answer is "nothing here".

Both start from weights already trained on everyday objects, so they don't learn from zero. Settings: 50 epochs, 640 px images, batch size 16, and YOLO's default augmentation (flips, colour and scale changes, and mixing photos together).

![Training curves of with_good](figures/training_curves.png)

*Training curves of `with_good`. The loss goes down while precision, recall and mAP go up, then level off near the end.*

## How I tested it

**1. Whole photos.** How many damaged photos are missed, and how many no-damage panels are flagged?

This test has a weakness: the damaged photos and the no-damage panels come from different datasets. The model could learn to tell the *datasets* apart instead of the damage.

**2. Patches.** To make it fairer, I cut two squares of the same size from the same photo, one on the damage and one away from it. Camera, light and car are now the same, so only the damage is different. I checked the clean patches by hand.

![How the patches are cut](figures/patches.png)

**3. Hide the damage.** I covered the damage with grey and scored the photo again. If the model really uses the damage, the score should drop. To check that the grey box itself isn't the cause, I also covered random areas of the same size.

![Hiding the damage](figures/hide_damage.png)

*On this photo, covering the scratch drops the score from 0.90 to 0.14. Covering a random area barely changes it (0.89).*

## Results

### Do no-damage panels help? Yes

Both models use a threshold that misses about 5% of the damaged validation photos, so the false alarms can be compared fairly:

| Validation | `plain` | `with_good` |
| --- | --- | --- |
| Damaged photos missed | 30 of 603 | 30 of 603 |
| No-damage panels flagged | 35 of 78 | **0 of 78** |
| Clean patches flagged | 20 of 81 | **5 of 81** |

`with_good` gives far fewer false alarms, so I kept it. The clean patches are the stronger evidence, because `with_good` was trained on panels from the same dataset as the no-damage panels.

### Final test of `with_good`

![Test errors](figures/rates.png)

It misses few whole photos (5 of 270), but more close-up patches (20 of 85). For drawing the boxes in the right place, it scores 0.609 mAP50 and 0.342 mAP50-95 (1 is perfect).

A different threshold would trade misses for false alarms. Moving left on this chart means fewer misses but more photos to review:

![Trade-off](figures/tradeoff.png)

### Examples

Left is the CarDD label, right is what `with_good` predicts:

![Label vs prediction on four test photos](figures/cardd_examples.png)

1. **Scratched bumper:** found, and the box almost matches the label.
2. **Dented door:** finds the main dent, but adds two extra boxes and has no close match for the two small dents.
3. **Dent and scratch:** finds both, but the dent box is too wide.
4. **Dented door, missed:** the score is only 0.06, so this damaged car passes.

### Is it looking at the damage? Mostly

| 148 test photos | Sent to review | Mean score |
| --- | --- | --- |
| Original | 144 | 0.731 |
| Damage covered | **57** | **0.247** |
| Random area covered | 143 | 0.725 |

Covering the damage changes the decision for most photos, and covering a random area changes almost nothing. But 57 photos were still flagged, so the model also reacts to something else.

## Conclusion

Adding no-damage panels to the training data cut false alarms on clean patches from 20 to 5 of 81 without missing more damage. The model finds most damaged photos but does worse on close-up patches, where it missed 20 of 85. It also still flagged 57 of 148 photos with the damage covered, so it is not using only the damage.

**What surprised me**

- The same photo can get a different score depending on how it is padded at inference. Scoring photos in batches added different padding than scoring them one at a time, so I now score every photo one at a time.
- CarDD has no undamaged cars, but I could work around that by combining two datasets, then using the validation and test sets to check whether it really helped.

**What I would do next**

- Find out why damaged patches are missed.
- Add good-quality synthetic images to make up for the limited data.
- Test on my own photos, and try different light angles.
- Train a small CNN to check whether a clean patch is usable. Right now I check them by hand and lose most of them: only 85 of 270 test photos gave a patch pair, and only 27 of those clean patches were kept.

## Limitations

- These are public photos of used cars, so the results don't carry over to factory inspection.
- The clean patch test is small (27 images).
- Photos with only other damage (cracks, glass, lamps, tires) are left out.

## How to run

1. Request [CarDD](https://cardd-ustc.github.io/) from its authors and save it as `data/CarDD_release.zip`.
2. Run `setzip.ipynb` on your computer to make `CarDD_COCO.zip`.
3. Upload `CarDD_COCO.zip` to `MyDrive/cardamage/` in Google Drive.
4. Open `main.ipynb` in Colab, choose a T4 GPU and run all cells.

## Credits

- **CarDD**: X. Wang, W. Li and Z. Wu, "CarDD: A New Dataset for Vision-Based Car Damage Detection", *IEEE Transactions on Intelligent Transportation Systems*, vol. 24, no. 7, pp. 7202-7214, 2023, doi: [10.1109/TITS.2023.3258480](https://doi.org/10.1109/TITS.2023.3258480). The CarDD photos shown here belong to the PIC Lab and are used with the authors' permission. Please don't reuse them. Request the dataset from the authors instead.
- **[Carparts-seg](https://docs.ultralytics.com/datasets/segment/carparts-seg)** by Gianmarco Russo, CC BY 4.0. Used for the no-damage panels; the pickup photo above is from this dataset, with outlines added and cropped.

## License

The code is under [AGPL-3.0](LICENSE). The photos are not covered by it: see [Credits](#credits).
