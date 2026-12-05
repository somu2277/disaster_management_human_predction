# Datasets, Licenses, and Provenance

Every dataset download is logged with SHA-256 hashes, file counts, and corruption checks in [data/MANIFEST.json](../data/MANIFEST.json) and [reports/data_checks/download_summary.md](../reports/data_checks/download_summary.md).

## 1. xBD (xView2 Challenge Dataset)
- **Used for:** Building localization (`building`) and 4-class building damage severity (`no_damage`, `minor_damage`, `major_damage`, `destroyed`).
- **Source:** Kaggle `tunguz/xview2-challenge-dataset-train-and-test`
- **License:** **CC BY-NC-SA 4.0** (Attribution-NonCommercial-ShareAlike 4.0 International — non-commercial, academic research use only).
- **Verified raw counts:** `7,464` images (`10,496.75 MB`, `0` corrupt), `5,598` JSON label files.
- **Raw damage subtype counts:** `no-damage: 117,426`, `minor-damage: 14,980`, `major-damage: 14,161`, `destroyed: 13,227`, `un-classified: 2,993` (`un-classified` dropped during preprocessing).
- **Split design (no leakage):** Because the Kaggle mirror's `test/test/images` contains `1,866` unlabeled test images without `labels/`, labeled post-disaster tiles (`2,799` across 10 events) are split strictly by disaster event (`val`: `hurricane-florence`, `santa-rosa-wildfire`; `test`: `hurricane-matthew`, `midwest-flooding`; `train`: remaining 6 events) so no crop, image, or event leaks across splits.
- **Citation:** Gupta et al., *"Creating xBD: A Dataset for Assessing Building Damage from Satellite Imagery"*, CVPR EarthVision Workshop, 2019.

## 2. VisDrone2019-DET
- **Used for:** Survivor detector Stage 1 (aerial person detection).
- **Source:** Ultralytics GitHub mirror (`v0.0.0`) of `VisDrone/VisDrone-Dataset`.
- **License:** VisDrone Academic / Research Dataset Terms (non-commercial research).
- **Verified raw counts:** `8,629` images (`1,850.27 MB`, `0` corrupt), `8,629` annotation `.txt` files.
- **Preprocessing (`ml/data/prepare_visdrone.py`):** Merged `pedestrian` (`109,187`) and `people` (`38,560`) into a single class `person`; dropped all other categories (`car`, `van`, etc.) and `ignored` regions.
- **Citation:** Zhu et al., *"Detection and Tracking Meet Drones Challenge"*, IEEE TPAMI, 2021.

## 3. SARD (Search and Rescue Dataset)
- **Used for:** Survivor detector Stage 2 fine-tuning (people in rescue-like aerial poses).
- **Source:** Kaggle `nikolasgegenava/sard-search-and-rescue`
- **License:** Academic research dataset terms (see Kaggle dataset metadata).
- **Verified raw counts:** `5,755` images (`623.09 MB`, `0` corrupt), `5,757` label `.txt` files (`7,424` human boxes).
- **Preprocessing (`ml/data/prepare_sard.py`):** Remapped class `0: human` to `0: person` across `train` (`4,041`), `val` (`1,144`), and `test` (`570`) splits.
