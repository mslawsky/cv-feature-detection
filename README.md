
# <img src="cockatiel_emoji_64.png" width="32" align="center"> When Computer Vision Models Learn to Cheat

### Investigating Shortcut Learning, Feature Detection, and Preprocessing Artifacts with Grad-CAM

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-blue)
![XAI](https://img.shields.io/badge/Explainable_AI-Grad--CAM-purple)

> What happens when a computer vision model learns to exploit the background instead of recognizing the subject?

## 📌 Project Overview 

Computer vision models learn to identify visual patterns that are predictive of class labels. However, these patterns are not necessarily relevant to the intended classification task.

A model may exploit background objects, facial structures, silhouettes, high-contrast edges, or other incidental visual features to make accurate predictions.

This phenomenon is known as **shortcut learning**.

Developed as an applied extension of my Data Science Nanodegree coursework in Computer Vision Pipelines, this project investigates how image preprocessing can eliminate existing classification shortcuts while potentially introducing new ones.

The experimental dataset consists of photographs of two cockatiels, Tweety and Typo.

![Meet Tweety and Typo](meet-tweety-and-typo.png)

The birds provide a practical classification problem through which to investigate feature detection, feature extraction, image segmentation, and explainable AI.

---

## 🔬 Research Question 

Can removing irrelevant visual features prevent shortcut learning, or does preprocessing simply introduce new shortcuts?

The investigation explores three potential classification shortcuts:

| Iteration | Suspected Shortcut |
|---|---|
| Baseline | Human facial features in the background | 🫡
| Trial 1 | Black shadows and silhouettes | 👤
| Trial 2 | High-contrast regions and artificial boundaries | ⏹️

![Evolution of Potential Classification Shortcuts](shortcut-learning-comparison.png)

The same photograph is correctly classified across all three experimental conditions, despite substantial changes to the available visual information.

---

## 👁️ Computer Vision Fundamentals 

### What Is a Visual Feature? 🖼️

A visual feature is a measurable pattern within an image. 

A digital image contains multiple types of visual information that 
computer vision algorithms can extract and analyze.

![Visual Feature Detection](typo-visual-features.png)

*Figure 1. Seven visual feature concepts demonstrated using 
the same original photograph.*

Traditional computer vision techniques use explicitly designed algorithms to detect these features.

Convolutional neural networks (CNNs), by contrast, utilize learned feature representations.

Earlier convolutional layers generally capture simpler visual patterns, while deeper layers combine these patterns into more complex representations.

However, a neural network does not inherently distinguish between a relevant feature and an irrelevant feature.

If a background pattern consistently predicts a class label, that pattern may become useful for classification.

### Shortcut Learning ⏱️

Shortcut learning occurs when a model exploits incidental correlations rather than learning the intended underlying concept.

For example, a classifier may associate:

- A particular background with a product category.
- A hospital watermark with a medical diagnosis.
- A ruler with a particular type of skin lesion.
- A human face with the identity of a bird.

These associations may produce accurate predictions within a dataset while failing to generalize to new environments.

---

## 📁 Dataset and Model 

The dataset consists of 84 original photographs.

| Class | Total | Training | Validation |
|---|---:|---:|---:|
| Tweety | 53 | 42 | 11 |
| Typo | 31 | 25 | 6 |
| Total | 84 | 67 | 17 |

A pretrained ResNet18 convolutional neural network is used for feature extraction and image classification.

The experiments incorporate:

- Transfer learning
- Stratified training-validation splitting
- Image resizing and normalization
- YOLOv8 object detection
- Foreground segmentation
- Person-specific instance segmentation
- Class-weighted training
- Grad-CAM visualizations

---

## 🌡️ Investigating Shortcuts with Grad-CAM 

Gradient-weighted Class Activation Mapping (Grad-CAM) generates spatial heatmaps highlighting regions that contribute positively to a class prediction.

| Color | Relative Activation |
|---|---|
| 🔴 Red | High |
| 🟡 Yellow | Elevated |
| 🟢 Green | Intermediate |
| 🔵 Blue | Low |

Each image includes the true class label, predicted class label, and model confidence.

Grad-CAM provides a diagnostic tool for investigating potentially unintended feature associations.

It identifies influential spatial regions rather than explicitly identifying individual learned features or proving causal relationships.

---

## 🧪 Baseline: Learning Background Features 

### Observation

Photographs of Tweety consistently contain a human companion, creating a potential correlation between human-associated visual information and the class label.

### Hypothesis 1 (H1)

The classifier may exploit human facial features in the background as a shortcut for identifying Tweety.

Potential classification shortcut:

**Human Face → Tweety**

### Results

Validation accuracy: **88.24%**

<p align="center">
  <img src="baseline-confusion-matrix.png" width="450">
</p>

The classifier correctly identified all 11 Tweety photographs but misclassified two of the six Typo photographs.

### Visual Evidence

![Baseline Grad-CAM](hotspots-1.png)

*Figure 1. Grad-CAM visualizations generated using raw, uncropped photographs.*

Several heatmaps reveal prominent activation around human facial regions, clothing, and surrounding objects.

In particular, the photograph in the fourth row, second column is correctly classified as Tweety with 97% confidence, despite substantial activation overlapping the human face.

### Connection to Feature Detection

Human faces contain complex combinations of visual features:

- Edges and contours
- Intensity gradients
- Local textures
- Spatial relationships
- Geometric structures

These features can contribute to classification even when they are unrelated to the intended subject.

The model may therefore achieve high accuracy by exploiting background information.

### Next Question

What happens if the background is removed?

---

## ✂️ Intermediate Step: Object Detection and Cropping 

YOLOv8 object detection is used to restrict photographs to bird-focused regions.

A center-crop fallback is applied when bird detection is unsuccessful.

Validation accuracy increases from 88.24% to 94.12%.

However, cropping does not necessarily eliminate human-associated features.

This motivates the use of pixel-level segmentation.

---

## 🧪 Trial 2: Removing the Background 

### Hypothesis 2 (H2)

Removing background information may reduce the availability of irrelevant visual features and improve classification performance.

### Intervention

- Apply generic foreground segmentation using U²-Net.
- Replace removed background pixels with black.
- Introduce class weighting, augmentation, and dropout.
- Retrain the classifier.

### Results

Validation accuracy: **88.24%**

### Visual Evidence

![Background Removal Grad-CAM](hotspots-3.png)

*Figure 2. Grad-CAM visualizations following background removal and class-weighted training.*

Generic foreground segmentation retains human features in several photographs.

Additionally, replacing background pixels with black introduces new visual patterns that were not present in the original images.

### An Emerging Shortcut

**Black Shadow or Silhouette → Tweety?**

The classifier may exploit the shape, size, position, or intensity of black regions if these characteristics correlate with bird identity.

### Connection to Feature Detection

Background removal introduces or modifies:

- Foreground silhouettes
- Black pixel regions
- Artificial contours
- Sharp intensity transitions
- Geometric boundaries

From a computer vision perspective, these are additional detectable visual patterns.

Removing information does not necessarily eliminate predictive features. It can introduce new ones.

### Hypothesis Assessment

The combined intervention did not improve validation accuracy over the baseline.

The possibility that the classifier exploits black regions or silhouettes remains an emerging hypothesis rather than a confirmed finding.

### Next Question

What happens if human-associated features are specifically removed instead of applying generic background removal?

---

## 🧪 Trial 3: Removing Human Features 

### Hypothesis 3 (H3)

Targeted removal of human-associated visual features may reduce contextual shortcut learning and improve classification performance.

### Intervention

- Return to the bird-cropped dataset.
- Apply YOLOv8 person-specific instance segmentation.
- Replace detected human-associated pixels with black.
- Retain class weighting, augmentation, and dropout.
- Retrain the classifier.

### Results

Validation accuracy: **100%**

All 17 validation photographs are correctly classified.

### Visual Evidence

![Person Masking Grad-CAM](hotspots-4.png)

*Figure 3. Grad-CAM visualizations following targeted person masking and class-weighted training.*

Although classification performance improves, several heatmaps exhibit activation around high-contrast boundaries and regions adjacent to the masks.

### Another Emerging Shortcut

**High-Contrast Region → Class Identity?**

The model may exploit differences in:

- Foreground-to-background contrast
- Boundary geometry
- Relative spatial proportions
- Mask size and position
- Silhouette shape

### Connection to Edge Detection

An edge represents a significant change in pixel intensity.

Replacing human-associated pixels with black creates artificial intensity gradients at the boundaries between masked and unmasked regions.

These boundaries may provide useful information for classification, even though they are artifacts of preprocessing.

The classifier may therefore learn to exploit the geometry of the mask rather than the identity of the original subject.

### Hypothesis Assessment

Targeted person masking produces the strongest observed validation performance.

However, perfect validation accuracy does not establish that shortcut learning has been eliminated.

The model may have replaced one shortcut with another.

---

## 📊 Comparative Results 

| Experiment | Accuracy | Typo Recall | Potential Shortcut |
|---|---:|---:|---|
| Raw Baseline | 88.24% | 66.67% | Human facial features |
| Bird-Focused Cropping | 94.12% | 83.33% | Remaining contextual features |
| Trial 1: Background Removal | 88.24% | 66.67% | Black regions and silhouettes |
| Trial 2: Person Masking | 100% | 100% | High-contrast boundaries |

### Same Photograph, Different Visual Information

![Grad-CAM Comparison](shortcut-learning-comparison.png)

| Baseline | Trial 1 | Trial 2 |
|---|---|---|
| Tweety | Tweety | Tweety |
| 97% Confidence | 97% Confidence | 98% Confidence |
| Human facial region | Foreground silhouette | High-contrast boundary |

The model consistently produces the correct classification despite substantial changes to the available visual information.

This raises a fundamental question:

**Has the model learned to recognize the subject, or has it learned increasingly effective shortcuts?**

---

## 🔮 Future Investigation: Testing Preprocessing Artifacts 

The Grad-CAM visualizations motivate additional hypotheses regarding the visual features exploited by the classifier.

| Proposed Experiment | Shortcut Under Investigation |
|---|---|
| Replace black masks with white | Black pixel intensity |
| Randomize mask colors | Background color and contrast |
| Blur segmentation boundaries | Sharp edges and intensity gradients |
| Preserve original aspect ratios | Resizing and geometric distortion |
| Train on masks alone | Silhouette geometry |
| Remove the birds but retain context | Background feature dependence |
| Randomize backgrounds | Environmental correlations |

These controlled experiments could help determine whether classification performance depends on the subject or on unintended visual information.

---

## 💡 Key Findings 

### 1. Predictive Features Are Not Necessarily Relevant Features

A CNN may exploit visual patterns that correlate with class labels without recognizing the intended subject.

### 2. Background Removal Can Introduce New Features

Segmentation changes the available visual information by introducing artificial boundaries, silhouettes, and intensity transitions.

### 3. Eliminating One Shortcut May Introduce Another

Removing human facial information may leave behind other predictive patterns, including mask geometry and high-contrast regions.

### 4. Accuracy Does Not Establish Feature Relevance

The final model achieves 100% validation accuracy, but the visualizations suggest that further investigation is necessary.

### 5. Explainable AI Can Guide Experimental Design

Grad-CAM helps identify potential shortcut learning and formulate hypotheses for subsequent experiments.

---

## ⚠️ Limitations 

This is an exploratory investigation using a small dataset and a repeatedly evaluated 17-image validation set.

There is no independent held-out test dataset.

Several training parameters changed alongside preprocessing interventions, preventing complete isolation of individual effects.

Grad-CAM identifies spatial attribution rather than proving reliance on specific features.

The suspected silhouette and contrast-based shortcuts require additional controlled experiments.

---
 
## 💡 Takeaways 
- **Hand-crafted features** are transparent: you know what they measure. ⚒️
- **Learned features** are powerful, but the model uses whatever clue works. ⚙️
- **Check what the model sees**, not just its score. 🔎

---

## 🛠️ Technical Skills Demonstrated 

- Computer vision pipelines
- Digital image representation
- Visual feature extraction
- Convolutional neural networks
- Transfer learning
- Object detection
- Image segmentation
- Image preprocessing
- Class imbalance mitigation
- Model evaluation
- Explainable AI
- Hypothesis-driven experimentation
- Data visualization and storytelling

---

## 💻 Project Files 

- [Jupyter Notebook](Cockatiel_Classifier.ipynb)
- [Python Source Export](cockatiel_classifier.py)

---


## 🚀 Run It 
```bash
pip install -r requirements.txt
```
`notebooks/1_cv_pipeline_fashion_mnist.ipynb` · `notebooks/2_cockatiel_classifier.ipynb` (Colab; personal photos are not included)

---

## 🙏 Acknowledgments 
Part 1 is based on the Computer Vision Pipelines course in the [Udacity Data Science Nanodegree](https://www.udacity.com/course/data-scientist-nanodegree--nd025). [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) · [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) · [rembg](https://github.com/danielgatis/rembg) · Grad-CAM (Selvaraju et al., 2017).
 
## 📫 Contact 
[LinkedIn](https://www.linkedin.com/in/melissaslawsky/) · [Client Results](https://melissaslawsky.com/portfolio/) · [Tableau Portfolio](https://public.tableau.com/app/profile/melissa.slawsky1925/vizzes) · [Email](mailto:melissa@melissaslawsky.com)
 
© 2026 Melissa Slawsky. All Rights Reserved.
