# Viva & Technical Presentation Notes

Plain-language guide to the deep learning and software engineering concepts used in this project.

## 1. Core Deep Learning Concepts

- **Convolutional Neural Network (CNN):** A neural network that slides small learnable spatial filters (kernels) across an image to detect edges, textures, roofs, rubble patterns, and shapes regardless of where they appear.
- **Transfer Learning:** Instead of initializing network weights randomly (which requires millions of labeled images), we start from weights already trained on large datasets (COCO for YOLOv8, ImageNet for ResNet50) and fine-tune them on disaster imagery.
- **Epoch:** One full pass through every training sample in the training split.
- **Forward Propagation:** Passing an input image tensor layer-by-layer through the model to compute predicted bounding boxes or damage class probabilities.
- **Loss Function:** A numerical score measuring how wrong the model's prediction is compared to ground truth (for example, class-weighted Cross-Entropy with label smoothing `0.05` for damage severity, and box/CIoU + classification + DFL loss for YOLOv8).
- **Backward Propagation (Backprop):** Using the chain rule of calculus (`loss.backward()`) to compute the gradient of the loss with respect to every trainable weight.
- **Optimizer (`AdamW`):** Updates network weights using gradients, momentum, adaptive per-parameter step sizes, and decoupled weight decay (regularization) while clipping large gradients (`grad_clip_norm = 1.0`) for stability.

## 2. Model Choices

- **YOLOv8 (`yolov8s`):** A fast single-stage object detector that predicts bounding boxes and objectness/class scores in one forward pass at multiple feature pyramid scales — ideal for locating buildings (`damage-service` Stage A) and small aerial people (`survivor-service`).
- **ResNet50:** A 50-layer Residual Network with skip (shortcut) connections (`x + F(x)`) that prevent vanishing gradients. Used as `damage-service` Stage B to classify each cropped building (`224x224` with `15%` surrounding context padding) into one of 4 damage levels.
- **Two-Stage Fine-Tuning (Damage Classifier):** First train the new 4-class linear head + `layer4` (high-level features), then unfreeze `layer3` with a lower learning rate (`1e-4`) so earlier features adapt gently without forgetting ImageNet representations.
- **Two-Stage Fine-Tuning (Survivor Detector):** Stage 1 learns general aerial human appearance on VisDrone (`147,744` person boxes); Stage 2 adapts with a lower learning rate (`0.002`) to SARD rescue poses (lying down, crouching, occluded).

## 3. Evaluation & Data Integrity Decisions

- **Why Macro-F1 instead of Accuracy:** xBD is heavily imbalanced (`~73%` of labeled buildings are `no_damage`). A trivial model that predicts `no_damage` on everything gets ~73% accuracy while missing every destroyed building. Macro-F1 averages F1 equally across all 4 classes, forcing the model to perform well on rare `major_damage` and `destroyed` classes.
- **Why Splits Must Not Leak:** Two buildings next to each other in the same satellite tile share lighting, sensor angle, background soil, and disaster context. If crops from one image were split randomly across train and test, the classifier could memorize tile backgrounds instead of genuine building damage. Splitting by entire disaster event guarantees zero image leakage and zero event leakage.
- **Why Recall Matters for Survivors:** Missing an actual survivor (false negative) is far worse in triage than checking a false alarm (false positive). Therefore, the confidence threshold is selected on the validation PR curve to maximize recall subject to `precision >= 0.50`.
- **Why Decoupled Microservices:** Separating `damage-service` (`:8001`), `survivor-service` (`:8002`), and `gateway` (`:8000`) lets each model scale independently, use separate dependencies, and keep the dashboard functional even if one AI service fails.

## 4. Why the LLM Does Not Make Predictions

- **Strict Separation of Perception vs Communication:** Our deep learning vision models (`YOLOv8s` and `ResNet50`) perform all spatial localization, damage classification, survivor counting, and deterministic priority scoring (`0–10`). The optional Groq LLM (`POST /chat/completions`) **never sees any image**, never generates bounding boxes, and never alters a single count, confidence, GPS coordinate, or priority score.
- **Why not let an LLM/VLM predict damage or priority?** Vision-language APIs are non-deterministic, cannot reliably count 50+ tiny buildings or occluded survivors in aerial imagery, can hallucinate numbers, require cloud connectivity, and violate strict reproducibility.
- **Safe Grounded Summarization:** Instead, the LLM acts purely as a downstream text formatter on a separate non-blocking endpoint (`GET /api/results/{id}/briefing`), receiving only aggregate counts and priority, checked by a numeric validator (`validator.py`), and backed by a deterministic template fallback so predictions remain identical even if Groq is offline, disabled, or failing.

## 5. Honest Real-Results Examiner Q&A (5 Viva Questions)

1. **Q: Your `damage_classifier` got `0.8493` `destroyed` recall, why is its overall test `macro_f1` only `0.2963` (`major_damage` recall `0.0462`, `minor_damage` recall `0.0599`)?**
   - **Honest Answer:** Three real engineering reasons explain this clearly: (1) our test split is strictly **event-grouped** (`hurricane-matthew` and `midwest-flooding`), meaning the model was evaluated on completely unseen disasters with flooding textures instead of random crops from training tiles; (2) we used **post-disaster crops only** without pre-disaster reference images, which makes `minor_damage` vs `no_damage` vs `major_damage` visually ambiguous from top-down RGB roofs; and (3) xBD has severe class imbalance (`~73%` `no_damage`) and we ran `10` epochs (`4` head + `6` fine-tune) on a free Colab T4 GPU. As a result, the model reliably catches intact (`0.6445`) and completely `destroyed` (`0.8493`) buildings on `18,388` test crops, while intermediate classes (`minor`/`major`) often overlap with intact or destroyed predictions.

2. **Q: Why did `building_detector` achieve `0.6097` `mAP50` (`0.5449` recall) in Colab validation, yet only `0.2782` building detection recall in the 24-image `xbd_acceptance_test.py` run?**
   - **Honest Answer:** Colab `YOLOv8s` trained and evaluated at `imgsz=640`, whereas `xBD` tiles are `1024x1024` pixels often packing `100–300+` tiny buildings (`5,903` ground-truth boxes in just 24 tiles). At `640px` resolution and `conf=0.25`, very small sheds/houses shrink below reliable anchor size or merge with neighbors, and the acceptance test additionally requires strict 1-to-1 greedy `IoU >= 0.35` matching against unpadded ground-truth polygons. Larger input resolution (`1024x1024`) or tiled building inference and more epochs (`50+`) would improve small-building recall.

3. **Q: Why does `survivor_detector` score `0.9076` `mAP50` (`0.8319` recall) on SARD, yet drop to `0.032` `mAP50` on `visdrone_val` and trigger false detections at `~0.022` confidence on satellite images?**
   - **Honest Answer:** This is a textbook example of **catastrophic forgetting** plus **precision-recall threshold tradeoff**. In Stage 1 (`visdrone_person`, 15 epochs), the model reached `0.496 mAP50` on tiny high-altitude VisDrone crowds (more than 2x the COCO baseline `0.2376`). In Stage 2 (`sard_person`, 15 epochs), training on SARD images alone specialized the detector for low-altitude rescue poses (`0.9076 mAP50`) while overwriting VisDrone tiny-person weights (`0.032 mAP50`). Also, our automatic PR-curve selector picked `confidence_threshold=0.02` (`maximize recall >= 0.5 precision` on SARD val -> `92.75%` recall), which admits ~2% confidence noise on empty satellite roofs (`xbd_test_disaster.png`). Mixing VisDrone replay samples into Stage 2 or raising `confidence_threshold` (`0.15–0.25`) is the clear future fix.

4. **Q: What happens if a user uploads a non-drone street photo or a QR code? Why did the system detect `18` `major_damage` buildings on a QR code?**
   - **Honest Answer:** Our models assume in-domain overhead imagery (**closed-world assumption**) and have no `"non-building"` or `"out-of-domain"` classifier gate. To `YOLOv8s` trained on square top-down roofs, high-contrast QR blocks mimic urban grid rooftops, and `ResNet50` must assign Softmax probabilities summing to `1.0` across the 4 damage classes — mapping fragmented black-and-white patterns to `major_damage`. Adding an out-of-domain detector (embedding similarity/entropy threshold) and a minimum building detector confidence threshold (`>= 0.40–0.50`) would filter invalid uploads.

5. **Q: How does the priority score (`0–10`) work, and can Groq or any LLM alter your model's detections or metrics?**
   - **Honest Answer:** No. The priority score is 100% deterministic (`min(10, max_building_severity + min(3, survivor_count))`), and the optional Groq briefing (`BRIEFING_ENABLED=false` by default) never sees images or bounding boxes. Even when enabled, Groq only receives aggregate counts and priority to write a `<= 4`-sentence summary verified by `validator.py`, with automatic template fallback on timeout or rate limit.


