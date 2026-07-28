# BovineGuard – Tomorrow’s Presentation Plan (Focused & Realistic)

**Goal for Tomorrow:**  
Create a **strong, clean, visual story** showing:
- Baseline model (CBVD-5 normal behaviours) fails on distress clips.
- New binary distress model performs significantly better.
- Clear Grad-CAM evidence (good predictions + limitations).
- A simple but impressive frontend/dashboard.

**Do NOT** work on Re-ID integration or real-time pipeline tomorrow. Focus only on the above.

---

## Phase 1: Create Strong CBVD-5 Baseline (1–1.5 hours)

**Objective:** Show that the original 5-class CBVD-5 model (only normal behaviours) performs poorly on distress clips.

**Steps:**

1. Copy your existing CBVD-5 model to a new folder:
   ```bash
   cp -r outputs_efficientnet/ checkpoints_archive/cbvd5_baseline/
   ```

2. Create a small script `scripts/baseline_test_on_distress.py`:
   - Load the CBVD-5 model.
   - Run inference on your `val` distress crops.
   - Map all 5 CBVD-5 classes to “normal”.
   - Compute how often it predicts “normal” vs “distress” (you expect very low distress recall).

3. Save results:
   - Confusion matrix (baseline vs new model)
   - Accuracy / Recall on distress class

This gives you a powerful “Baseline vs Ours” story.

---

## Phase 2: Fine-Tune / Finalize Distress Model (1 hour)

You already have a good model. Do this quick final run:

- Unfreeze the last 20–30 layers with very low learning rate (1e-5).
- Train for max 10–15 epochs with your existing callbacks.
- Save the **best checkpoint** based on `val_recall`.

---

## Phase 3: Collect All Metrics & Visuals (1.5 hours)

Run this evaluation script (I will give you the full code if needed):

- Classification Report (Precision, Recall, F1)
- Confusion Matrix (side-by-side with baseline)
- ROC / AUC curve
- 6–8 Grad-CAM examples:
  - 4 good predictions (strong heat on legs/spine/tail)
  - 2 limitation cases (heat on background or wrong area)

---

## Phase 4: Build Simple but Stunning Dashboard (2–3 hours)

Use **Streamlit** — it is fast and looks professional.

Create `dashboard.py`:

```python
import streamlit as st
# ... load best model, sample images, etc.

st.title("BovineGuard - Behavioral Distress Monitoring")

# Sidebar: Model Info + Metrics
st.sidebar.metric("Distress Recall", "0.87")
st.sidebar.metric("Distress Precision", "0.93")

# Main area:
st.subheader("Live Demo")
# Upload video or use sample video
# Show frames with bounding boxes + distress score + Grad-CAM

st.subheader("Grad-CAM Evidence")
# Show 4 good + 2 limitation cases side-by-side

st.subheader("Baseline vs Our Model")
# Show confusion matrices + key metrics comparison
```

I will give you the full working Streamlit code once you finish the metrics.

---

## Tomorrow’s Timeline (Realistic)

- **9:00 – 10:30** → Phase 1 (Baseline with CBVD-5)
- **10:30 – 11:30** → Phase 2 (Final fine-tuning)
- **11:30 – 13:00** → Phase 3 (Metrics + Grad-CAM examples)
- **14:00 – 17:00** → Phase 4 (Streamlit dashboard)

**By end of day tomorrow you will have:**
- Strong baseline comparison story
- Clean metrics + visuals
- Professional dashboard ready for presentation
