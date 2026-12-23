# Car dent and scratch detection

Can a small AI model look at a car photo and decide whether a person needs to check it?

## Abstract

A model that checks cars can make two mistakes: it can **miss damage**, or it can **flag a car that is fine** (a false alarm).

Most damage datasets only show damaged cars. **My question: if the model also sees undamaged car parts during training, does it do better?**

**What I did.** I trained the same small AI model (YOLO26n) twice. `plain` saw only damaged cars. `with_good` saw the same damaged cars plus 241 pictures of undamaged car parts. To compare them fairly, I set each model to miss about 5% of the damaged validation photos, then counted the false alarms.

**What I found.** On the test images, `with_good` flagged far fewer undamaged panels (1 of 50 instead of 27 with `plain`). Both models missed about the same number of the 270 damaged photos (5 for `with_good`, 6 for `plain`). But those panels come from the same dataset as its extra training pictures, so this may look better than it really is.

**What I noticed after that.** For a fairer check, I also tested patches, which are small squares cut from the damaged-car photos, so the model can't use the dataset to guess. On the validation patches, `with_good` flagged fewer clean ones (5 of 81 instead of 20) but missed more damaged ones (55 of 209 instead of 22). When I set both models to miss the same number of damaged patches, the advantage in false alarms disappeared. **So on patches it became more cautious about flagging, not clearly better at telling damaged from clean.** I suspect close-up images are harder for it than whole photos, but I have not tested this.

**Contents:** [Purpose](#purpose) · [Big picture](#big-picture) · [Data](#data) · [Model](#model) · [Training](#training) · [How I tested it](#how-i-tested-it) · [Results](#results) · [Conclusion](#conclusion) · [Limitations](#limitations) · [How to run](#how-to-run)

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

The photos are split into three groups. The model learns from the **training** photos. I use the **validation** photos to set the threshold and choose between models, and keep the **test** photos for the final check.

| Dataset | What it has | What I use it for |
| --- | --- | --- |
| [CarDD](https://cardd-ustc.github.io/) | 4,000 photos of damaged cars with labelled boxes | Dents and scratches |
| [Carparts-seg](https://docs.ultralytics.com/datasets/segment/carparts-seg) | Car photos with each part outlined | Panels with no damage |

**Damaged photos.** I kept the CarDD photos with a dent or scratch, and left out 1,026 that only had other damage such as cracks or broken glass. I also removed 2 near-duplicate photos that appeared in more than one group.

**No-damage panels.** CarDD has no undamaged cars, so I cropped doors, hoods, bumpers and other panels from Carparts-seg. I checked the crops by hand and deleted any that showed damage.

![How a no-damage panel is cropped](figures/panel_crop.png)

### What each type of image looks like

![One example of each type of image](figures/data_examples.png)

*Red: damaged. Green: no damage (I did not check every whole car).*

| Image | From | Train | Validation | Test |
| --- | --- | --- | --- | --- |
| 1. Damaged photo | CarDD | 2,099 | 603 | 270 |
| 2. Damaged patch (close-up) | CarDD | not used | 209 | 85 |
| 3. Clean patch (close-up) | CarDD | not used | 81 | 27 |
| 4. No-damage panel | Carparts-seg | 241 (`with_good` only) | 78 | 50 |
| 5. Whole car | Carparts-seg | not used | not used | 128 (extra check) |

The patches are cut from the CarDD validation and test photos ([how](#how-i-tested-it)), and the models never train on them. The examples show test photos; the validation images are made the same way. I also compared the source photos of the training panels with the 128 whole cars and found no shared photos.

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

*Training curves of `with_good`. Left and middle: the model's error, lower is better. Right: how well it finds damage, higher is better. An epoch is one pass through the training photos.*

## How I tested it

**1. Whole photos.** How many damaged photos are missed, and how many no-damage panels are flagged?

This test has a weakness: the damaged photos and the no-damage panels come from different datasets. The model could learn to tell the *datasets* apart instead of the damage.

**2. Patches.** To make it fairer, I cut two squares of the same size from the same photo, one on the damage and one away from it. Camera, light and car are now the same, so the model can't use the dataset to guess. The two patches still show different parts of the car. I checked the clean patches by hand and removed the unusable ones, so there are fewer clean patches than damaged ones.

![How the patches are cut](figures/patches.png)

**3. Hide the damage.** I covered the damage with grey and scored the photo again. If the model really uses the damage, the score should drop. To check that covering part of a photo doesn't lower the score by itself, I also covered random areas of the same size. Only 148 of the 270 test photos had room for this away from the damage.

![Hiding the damage](figures/hide_damage.png)

*On this photo, covering the scratch drops the score from 0.90 to 0.14. Covering a random area barely changes it (0.89).*

## Results

### Does `with_good` do better? Fewer false alarms, about the same misses

Each model has its own threshold, set to miss about 5% of the damaged validation photos (30 of 603). With the misses equal, I can compare the false alarms:

| Validation | `plain` | `with_good` |
| --- | --- | --- |
| Damaged photos missed | 30 of 603 | 30 of 603 |
| No-damage panels flagged | 35 of 78 | **0 of 78** |
| Clean patches flagged | 20 of 81 | **5 of 81** |

`with_good` had fewer false alarms, so I chose it as the final model. Then I ran both models on the test images with the same thresholds:

| Test | `plain` | `with_good` |
| --- | --- | --- |
| Damaged photos missed | 6 of 270 | 5 of 270 |
| No-damage panels flagged | 27 of 50 | **1 of 50** |
| Clean patches flagged | 5 of 27 | 2 of 27 |
| Whole cars flagged (extra check, most look undamaged) | 75 of 128 | **9 of 128** |

### A closer look at the misses

After choosing the model, I also compared the damaged patches, and here `with_good` did worse:

| Damaged patches missed | `plain` | `with_good` |
| --- | --- | --- |
| Validation | **22 of 209** | 55 of 209 |
| Test | **8 of 85** | 20 of 85 |

The test patches, damaged and clean together, as percentages:

| | What it asks | `plain` | `with_good` |
| --- | --- | --- | --- |
| Recall | Of the damaged patches, how many were caught? | **90.6%** | 76.5% |
| Specificity | Of the clean patches, how many passed? | 81.5% | **92.6%** |
| Precision | Of the flagged patches, how many were damaged? | 93.9% | **97.0%** |
| Accuracy | How many were right overall? | **88.4%** | 80.4% |

Accuracy needs care: 76% of these patches are damaged, so flagging everything would already score 76%.

The chart shows the validation patches at every possible threshold:

![Patch trade-off of both models](figures/patch_tradeoff.png)

When fewer than about 12% of damaged patches may be missed, `plain` is clearly better. After that, the two lines are close. So on patches, `with_good` is mostly more cautious about flagging, not better at telling damaged from clean.

Across all thresholds, `with_good` was not better at separating damaged from clean patches: its AUC was 0.891 on validation, and `plain` scored 0.917. The gap is small enough to be luck (95% range -0.059 to +0.005). AUC is the chance that a random damaged patch scores higher than a random clean one (1 is perfect, 0.5 is guessing).

**My hypothesis:** the only close-up crops `with_good` trained on were panels with no damage (image 4 above), so it may have learned that close-ups are usually fine. I have not tested this. It needs more experiments.

### How well are the boxes placed?

mAP measures how well the predicted boxes match the labels (1 is perfect). `with_good` scores 0.609 when a rough overlap counts (mAP50) and 0.342 when the boxes must also be tight (mAP50-95). It often finds the damage but draws the box loosely.

### Examples

Left is the CarDD label, right is what `with_good` predicts:

<img src="figures/cardd_examples.png" width="700" alt="Label vs prediction on four test photos">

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

Covering the damage changes the decision for most photos, and covering a random area changes almost nothing. But 57 photos were still flagged. The cause could be damage outside the labelled box, another part of the car, or the grey box itself. This test can't tell which.

## Conclusion

> [!IMPORTANT]
> **Adding undamaged parts to the training data made the model more cautious about flagging on patches, but not clearly better at telling damaged from clean.** With both models set to miss about 5% of damaged validation photos, `with_good` flagged fewer clean validation patches (5 of 81 instead of 20). But it also missed more damaged ones (55 of 209 instead of 22), and the test patches showed the same pattern.
>
> I suspect this has to do with close-up images, but the extra pictures also came from another dataset, and I compared only one training run of each model. More experiments are needed to find the cause.

The final model finds most damaged photos. Covering the damage usually lowers its score, so it seems to use the damage in many photos, but not only the damage.

**What surprised me**

- The same photo can get a different score depending on its padding, the grey border YOLO adds to fit a photo to the model. Scoring photos in batches added different padding than scoring them one at a time, so I now score every photo one at a time.
- CarDD has no undamaged cars, but I could work around that by combining two datasets. Checking on validation and test photos showed me that this has a downside too.

**What I would do next**

- Test my hypothesis about close-ups: find out why damaged patches are missed.
- Change one thing at a time (dataset, cropped panel or full photo, image quality) and train each version several times, to see what really causes the difference.
- Train with damaged close-ups and whole undamaged cars too, so the model can't learn that a close-up means no damage.
- Add good-quality synthetic images to make up for the limited data.
- Test both models on my own photos of damaged and undamaged cars, taken with the same camera, and try different light angles.
- Train a small CNN to check whether a clean patch is usable. Right now I check them by hand and lose most of them: only 85 of 270 test photos gave a patch pair, and only 27 of those clean patches were kept.

## Limitations

- **Not factory photos.** These are public photos of used cars. Lighting, cameras and defects are different in a factory, so these results may not carry over.
- **The undamaged images come from another dataset.** `with_good` was trained on Carparts-seg panels and then tested on Carparts-seg panels and whole cars. It may partly recognise the dataset, so those results could look better than they should.
- **The whole cars were not all checked.** Most of the 128 look undamaged, but I did not check each one for small damage.
- **Small test sets.** Only 27 clean test patches were left. With 2 flagged, the true rate could be anywhere from about 2% to 23%.
- **Misses more damaged patches.** `with_good` missed 20 of 85 damaged test patches. I suspect close-ups are harder for it, but I have not tested this.
- **Patches are not real close-ups.** They are cut out of larger photos and enlarged, so a real close-up from a camera could give a different result.
- **One training run of each model compared.** I retrained `with_good` once, after removing one training crop, and used only the new version. Training again could give somewhat different results, and I did not measure how much.
- **Test set used more than once.** I scored it in a draft run before checking the patches, again after checking them and retraining `with_good`, and again after fixing the padding problem described above. That fix changed the misses from 4 to 5 photos, and I kept the same model.
- **Checked by one person.** I decided which patches looked clean, and removed most of them. The ones left may be easier than average.
- **Dents and scratches only.** The model was not trained on other damage, so a car with only a broken window could pass.

## How to run

1. Request [CarDD](https://cardd-ustc.github.io/) from its authors and save it as `data/CarDD_release.zip`.
2. Run `setzip.ipynb` on your computer to make `CarDD_COCO.zip`.
3. Upload `CarDD_COCO.zip` to `MyDrive/cardamage/` in Google Drive.
4. Open `main.ipynb` in Colab, choose a T4 GPU and run the cells up to and including **Patches**.
5. Look through `cardamage/cardd/data/good` and the `clean` folders in `cardamage/cardd/data/patches` in your Drive, and delete any image that shows damage.
6. Run the rest. Your numbers may differ a little, because the checking is done by hand.

## Credits

- **CarDD**: X. Wang, W. Li and Z. Wu, "CarDD: A New Dataset for Vision-Based Car Damage Detection", *IEEE Transactions on Intelligent Transportation Systems*, vol. 24, no. 7, pp. 7202-7214, 2023, doi: [10.1109/TITS.2023.3258480](https://doi.org/10.1109/TITS.2023.3258480). The CarDD photos shown here belong to the PIC Lab and are used with the authors' permission. Please don't reuse them. Request the dataset from the authors instead.
- **[Carparts-seg](https://docs.ultralytics.com/datasets/segment/carparts-seg)** by Gianmarco Russo, CC BY 4.0. Used for the no-damage panels and whole cars; the pickup photo above is from this dataset, with outlines added and cropped.

## License

The code is under [AGPL-3.0](LICENSE). The CarDD photos are not covered by it. They belong to the PIC Lab and may not be reused or used commercially without their permission. The Carparts-seg photo is CC BY 4.0. See [Credits](#credits).
