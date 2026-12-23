# Car dent and scratch detection

A YOLO26n model that finds dents and scratches in car photos, then decides whether each photo can **pass** or needs a person to **review** it.

The score of a photo is its most confident box. If the score is at or above the threshold, the photo goes to review.

## Does training on undamaged panels help?

I trained two models and set each threshold so that about 5% of the damaged validation photos are missed:

- `plain`: damaged cars only
- `with_good`: damaged cars + 241 car panels with no damage

| Validation | `plain` | `with_good` |
| --- | --- | --- |
| Damaged photos missed | 30 of 603 | 30 of 603 |
| No-damage panels flagged | 35 of 78 | **0 of 78** |
| Clean patches flagged | 20 of 81 | **5 of 81** |

Both miss the same number of damaged photos, but `with_good` gives far fewer false alarms. The clean patches are the fairer comparison: they are cut from the same photos as the damage, while the no-damage panels come from the same dataset `with_good` was trained on.

## Test results (`with_good`)

![Test errors](figures/rates.png)

| | |
| --- | --- |
| Damaged photos missed | 5 of 270 |
| No-damage panels flagged | 1 of 50 |
| Damaged patches missed | 20 of 85 |
| Clean patches flagged | 2 of 27 |
| mAP50 / mAP50-95 | 0.609 / 0.342 |

Changing the threshold trades missed damage for false alarms:

![Trade-off](figures/tradeoff.png)

**Is it really looking at the damage?** I covered the damage with grey and scored 148 test photos again. Photos sent to review dropped from 144 to 57. Covering random areas of the same size instead left it at 143.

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

## Data

- **CarDD**: X. Wang, W. Li and Z. Wu, "CarDD: A New Dataset for Vision-Based Car Damage Detection", *IEEE Transactions on Intelligent Transportation Systems*, vol. 24, no. 7, pp. 7202-7214, 2023, doi: [10.1109/TITS.2023.3258480](https://doi.org/10.1109/TITS.2023.3258480). Its licence does not allow sharing the images, so none are included here.
- **[Carparts-seg](https://docs.ultralytics.com/datasets/segment/carparts-seg)** by Gianmarco Russo, CC BY 4.0. Used for the no-damage panels.
