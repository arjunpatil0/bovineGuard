# BovineGuard Distress Monitoring AI
## Comprehensive Project Report

### Executive Summary
The BovineGuard project has successfully transitioned from a pure cow-tracking system into a fully automated, behavior-based **Distress Monitoring AI**. By integrating YOLOv8 detection, temporal tracking, and a custom-trained EfficientNetB0 distress classifier, the pipeline can now monitor video feeds, evaluate cow posture/behavior in real-time, and trigger persistent alerts when a cow exhibits sustained distress.

---

## Technical Pipeline & Phases Accomplished

### Phase 1: Baseline Model Verification & Archiving
- **Objective:** Validate and safely archive the legacy CBVD-5 behavior model.
- **Actions:** 
  - Ran overfitting analysis and verified training vs. validation curves.
  - Successfully archived the previous 5-class behaviour model to `checkpoints_archive/cbvd5_behaviour_model/` to clear the slate for the new distress-focused binary classifier.

### Phase 2 & 3: Video Standardization & Video-Level Splitting
- **Objective:** Prepare the raw data while strictly preventing data leakage.
- **Actions:**
  - Renamed all 100+ raw videos to a standardized format (e.g., `NORMAL_001.mp4`, `DISTRESS_LAME_001.mp4`) while preserving distress subtypes (lameness, posture, tail) for traceability.
  - Split the dataset into **Train (70%)**, **Val (15%)**, and **Test (15%)** strictly at the **video level**. This critical step ensures that frames from the exact same video never leak across splits, ensuring valid model evaluation.

### Phase 4: Frame Extraction
- **Objective:** Convert video data into image data without exploding the dataset size.
- **Actions:**
  - Extracted frames from the split videos precisely at **5 FPS**.
  - Generated comprehensive lineage metadata mapping every extracted frame back to its source video and exact timestamp.

### Phase 5: Intelligent Duplicate Removal (SSIM)
- **Objective:** Prevent the model from "memorizing" static backgrounds (overfitting) by pruning highly redundant consecutive frames.
- **Actions:**
  - Implemented a Structural Similarity Index (SSIM) filter.
  - **Dynamic Thresholding:** Normal frames used a strict threshold (>0.92 = duplicate). Distress frames used a lenient threshold (>0.95 = duplicate) because distress behaviors (like abnormal posture) often involve the cow standing perfectly still.
  - **Results:** Safely pruned **17.2% (768 frames)** of the dataset, leaving 3,700 high-quality, dynamic frames. Duplicates were moved to a safe backup directory rather than permanently deleted.

### Phase 6 & 7: Metadata Generation & Cow Crop Extraction
- **Objective:** Remove background noise (barn walls, fences) so the model learns purely bovine features.
- **Actions:**
  - Used **YOLOv8** to detect bounding boxes for every cow in the 3,700 frames.
  - Expanded bounding boxes by exactly **10% padding** to ensure crucial extremities (hooves for lameness, tail for tail distress) were not cropped out.
  - Successfully generated **3,267 clean cow crops** and organized them into the `distress_dataset_crops` directory.

### Phase 8 & 9: Model Architecture, Training & Explainability
- **Objective:** Train the binary distress classifier (Normal vs Distress) and verify its decision-making.
- **Actions:**
  - Built an **EfficientNetB0** transfer-learning pipeline with frozen base layers and a custom classification head (GlobalAveragePooling -> Dropout -> Dense).
  - Implemented **Dynamic Class Weights** to heavily penalize missing the minority "Normal" class, forcing the model to prioritize high Distress Recall.
  - **Kaggle Execution:** The model was successfully trained on Kaggle T4 GPUs, achieving an impressive **87% Distress Recall** and **93% Distress Precision** (Overall Accuracy: 85%).
  - **Grad-CAM Integration:** Successfully implemented a robust Gradient-weighted Class Activation Mapping (Grad-CAM) script that traces the feature maps without breaking the Keras nested graph, proving the model is looking at the cow's anatomy.

### Phase 10 & 11: Real-Time Inference & Alert Engine
- **Objective:** Build the final production pipeline that analyzes video, tracks cows, and triggers actionable alerts without spamming false positives.
- **Actions:**
  - **Integration:** Combined YOLOv8 detection, ByteTrack identity assignment, and the new EfficientNetB0 classifier into a single real-time loop.
  - **Temporal Smoothing:** Implemented a rolling moving average (30-frame window). Instead of relying on a single flickering frame, the system smooths the distress probability over time.
  - **Spatial ID Patch:** Built a temporary Intersection-over-Union (IoU) spatial memory patch to handle ByteTrack identity drops. If ByteTrack loses an ID due to occlusion, the patch forcefully merges the new ID with the old one, preventing the distress score from resetting.
  - **State Machine Alerts:** Bounding boxes visually transition from **GREEN (Normal)** to **ORANGE (Warning > 70% Prob)**. If the cow sustains a >70% probability for **3 continuous seconds**, the box turns **RED** and logs a permanent `HIGH_RISK_ALERT` to the registry.

---

## Next Steps / Future Enhancements

1. **Re-ID Model Integration:** 
   - Replace the temporary spatial IoU patch in `11_alert_engine.py` with the true OpenCows2020 Re-ID embeddings. This will make tracking 100% robust against severe occlusion and crowding.
2. **Dataset Expansion:** 
   - As new raw distress videos are collected from the farm, drop them into `data/raw_videos` and run the established pipeline scripts (`01` through `07`) to effortlessly expand the dataset.
3. **Demo UI Deployment:** 
   - Wrap the `11_alert_engine.py` logic in a sleek frontend dashboard (React/Streamlit) for farm operators to monitor live camera feeds and review the `alerts.csv` logs visually.
