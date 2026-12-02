# Proposed text — Section II. Datasets

*(English, to match the blog. IEEE-style references at the end; numbering [1]–[8] can be merged with the global reference list.)*

---

## II. DATASETS

FreshSense relies on two complementary datasets: a real image dataset for visual recognition and freshness classification, and a synthetic tabular dataset for shelf-life regression.

### A. Image dataset

We use the *Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality* [1], [2], released under a CC BY 4.0 license. It contains 3,200 original JPEG images of eight fruits (apple, banana, orange, grape, guava, jujube, pomegranate and strawberry), each in a fresh and a rotten state, giving 16 balanced classes of 200 images. The authors captured the images with a Nikon D5600 camera in fruit shops and fields in Savar, Bangladesh, in March 2022, and validated the labels with an agricultural domain expert [2]. We preferred it over the popular Kaggle "Fruits fresh and rotten for classification" set because the latter lists its license as *unknown* and documents no collection protocol.

The authors also distribute 12,335 augmented images. We deliberately discard them: augmented copies of an original image appearing in both the training and test sets would inflate test accuracy (data leakage).

**Preprocessing.** (i) Stratified split per class into 70 % training, 15 % validation and 15 % test with a fixed seed; exact duplicates (identical files) are kept in the same subset. (ii) Each image is resized so that its shorter side is 224 px and center-cropped to 224×224, the input size of MobileNetV2 and EfficientNet-B0. (iii) Pixel normalization is applied at loading time according to the backbone: scaling to [−1, 1] for MobileNetV2, raw [0, 255] input for Keras EfficientNet, whose normalization is built into the model [3]. (iv) Random flips, rotations, zooms and contrast changes are applied on the fly to the training set only.

### B. Shelf-life dataset

To our knowledge, no open dataset pairs food images with storage temperature, relative humidity (RH) and a measured remaining shelf life in days. The closest resources either provide only coarse shelf-life intervals without storage conditions [4] or require a paid subscription and cover a single product [5]. We therefore built a **synthetic** dataset of 20,000 samples grounded in public references, and we state clearly that it is simulated.

For each sample, a reference shelf life at refrigerator temperature is drawn uniformly within the range given by the USDA FoodKeeper database [6] (e.g. apples 4–6 weeks, strawberries 2–3 days). We assign this range to 4.4 °C (40 °F), the maximum refrigerator temperature recommended by the USDA [7]. The shelf life is then rescaled to the sampled storage temperature (0–30 °C) using the temperature coefficients (Q10 = 3.0, 2.5, 2.0 and 1.5 for successive 10 °C bands) reported by the FAO for non-chilling-sensitive produce [8]. Relative humidity (40–100 %) has no effect within the 85–95 % range recommended for fruits [8]; outside this range we apply a linear penalty whose coefficients are a modeling assumption, since [8] describes the effect only qualitatively. Multiplicative noise represents variability between individual fruits. The target variable is the remaining shelf life after a random number of elapsed days, and a simulated "probability of freshness" stands in for the CNN output. Jujube is excluded because it is absent from FoodKeeper.

**Limitations.** Storage conditions are assumed constant, chilling injury is not modeled, and the generic FAO coefficients do not fit every fruit: compared with FoodKeeper pantry durations under an assumed 20 °C, the model underestimates apples and oranges and overestimates pomegranates. The regression models of Section III therefore learn our simulation, not real spoilage; validating them on real measurements is future work.

### References
[1] N. Sultana, M. Jahan, and M. S. Uddin, "Fresh and rotten fruits dataset for machine-based evaluation of fruit quality," Mendeley Data, V1, 2022, doi: 10.17632/bdd69gyhv8.1.

[2] N. Sultana, M. Jahan, and M. S. Uddin, "An extensive dataset for successful recognition of fresh and rotten fruits," *Data in Brief*, vol. 44, p. 108552, 2022, doi: 10.1016/j.dib.2022.108552.

[3] Keras, "EfficientNet preprocessing utilities" and "MobileNet preprocessing utilities," keras.io. [Online]. Available: https://keras.io/api/applications/ (accessed Dec. 2, 2026).

[4] M. J. Hossain *et al.*, "AgriFreshNET freshness and shelf-life image dataset," Mendeley Data, V1, 2026, doi: 10.17632/42m5tb7yv9.1.

[5] G. I. Njoku, A. U. Eneh, C. C. Osewemen, and J. N. Njoku-Vowels, "FreshLab-Tomato: A longitudinal shelf-life dataset," IEEE DataPort, 2026, doi: 10.21227/wvqh-5c80.

[6] U.S. Department of Agriculture, Food Safety and Inspection Service, "FoodKeeper data," data.gov. [Online]. Available: https://catalog.data.gov/dataset/fsis-foodkeeper-data (accessed Dec. 2, 2026).

[7] U.S. Department of Agriculture, Food Safety and Inspection Service, "Refrigeration and food safety." [Online]. Available: https://www.fsis.usda.gov/food-safety/safe-food-handling-and-preparation/food-safety-basics/refrigeration (accessed Dec. 2, 2026).

[8] A. A. Kader and R. S. Rolle, *The Role of Post-Harvest Management in Assuring the Quality and Safety of Horticultural Produce*, FAO Agricultural Services Bulletin 152. Rome: FAO, 2004.
