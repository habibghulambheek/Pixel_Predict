# Binary Digit Classifier (0 vs Not-0)

A beginner-friendly neural network project that classifies MNIST images into two categories:

* **No** → Digit is not "0"
* **Yes** → Digit is "0"

This project explores simple dense neural networks trained on the MNIST dataset, experimenting with different hidden layer configurations to identify the most accurate architecture.

---

## 📁 Folder Structure

Below is a clean visual representation of the repository structure.
```
Pixel Predict/
├── Tests/                  # Sample test images
│   ├── 0.jpg
│   ├── 0(1).jpg
│   ├── 0(2).jpg
│   ├── 1 (4).jpg
│   ├── 1.jpg
│   ├── 1(2).jpg
│   └── 1(3).jpg
│
├── trainingSet/            # Training dataset
│   └── trainingS.../
│       ├── 0/              # Images of digit 0
│       └── 1/              # Images of digit 1
│
├── binary_number.ico       # Project icon
├── creating_dataset.py     # Script to create dataset
├── main.py                 # Main script to run the model
├── Metrices For different... # Evaluation metrics files
├── mnist_binary.csv        # CSV of binary MNIST data
├── My_model.keras          # Trained model file
├── README.md               # Project documentation
├── requirements.txt        # Dependencies
└── Trainer.py              # Script to train the model
```
---

## 📌 Features

* Binary classification using MNIST dataset.
* Preprocessing with grayscale normalization.
* Model architecture tuning by varying the number of neurons in the first and second layers.
* Comprehensive evaluation using Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
* Final model selection based on best test performance.

---

## 🧠 Dataset

The [MNIST dataset](http://yann.lecun.com/exdb/mnist/) contains:

* **Training images:** 60,000 handwritten digits
* **Test images:** 10,000 handwritten digits

For this binary classifier, \*\*only images of digits \*\*`** and **` were used:

* Digit **0** → labeled `"No"`
* Digit **1** → labeled `"Yes"`

---

## ⚙️ Model Architectures Tested

Five architectures were tested, varying the number of units in the first and second hidden layers:

| First Layer Units | Second Layer Units | Test Accuracy | Recall      | Precision  | F1 Score   |
| ----------------- | ------------------ | ------------- | ----------- | ---------- | ---------- |
| 10                | 5                  | 99.83%        | 99.89%      | 99.79%     | 99.84%     |
| 15                | 10                 | 99.83%        | 100.00%     | 99.68%     | 99.84%     |
| **20**            | **10**             | **99.89%**    | **100.00%** | **99.79%** | **99.89%** |
| 25                | 15                 | 99.83%        | 100.00%     | 99.68%     | 99.84%     |
| 30                | 20                 | 99.77%        | 100.00%     | 99.58%     | 99.79%     |

**Selected Model:** `First Layer = 20 units`, `Second Layer = 10 units` Chosen for its **highest overall test accuracy and F1 score**.

---

## 📊 Performance of Final Model (20–10 units)

**Training Accuracy**

```
Accuracy:       100.00 %
Recall:         100.00 %
Precision:      100.00 %
F1 Score:       100.00 %
Confusion Matrix:
Actual Value    No      Yes
No              3311    0
Yes             0       3741
```

**Test Accuracy**

```
Accuracy:       99.89 %
Recall:         100.00 %
Precision:      99.79 %
F1 Score:       99.89 %
Confusion Matrix:
Actual Value    No      Yes
No              821     2
Yes             0       941
```

---
## ⚡ Preprocessing & Thresholding

To make the model robust for **colored images or images with varying backgrounds**, a **thresholding step** is applied during prediction:

* Converts the uploaded image to **grayscale**.
* Resizes it to **28×28 pixels** (matching MNIST input size).
* Applies **thresholding**:

  ```python
  vec_img = (vec_img >= 128).astype(np.uint8) * 255
  ```

  * This ensures **dark foreground (digit) and bright background**, which matches the training data.
  * Helps the model avoid confusion caused by different shades of gray or colored images.

This preprocessing step allows the classifier to correctly predict digits even if the uploaded image is **colored or has non-standard contrast**, improving accuracy in real-world usage.

---


## 🚀 How to Run

1. Clone this repository.

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the script:

   ```bash
   python main.py
   ```

---

## 📌 Future Improvements

* Extend to a **multi-class digit classifier (0–9)**.
* Create a **Tkinter or Streamlit UI** for real-time digit recognition.

---

## 🤝 Contributions Welcome

Contributions are welcome. Fork the repo, make improvements, and submit a pull request.

---