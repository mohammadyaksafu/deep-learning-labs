# Deep Learning Labs — TensorFlow / Keras

TensorFlow/Keras দিয়ে ৩টা Deep Learning ল্যাব, প্রতিটা ফাংশনের **বাংলা ব্যাখ্যা** সহ — যাতে বুঝে নিজে কোড লেখা যায়।

## 🖥️ Slides (স্লাইড)

👉 **[এখানে স্লাইড দেখো / View the slides](https://mohammadyaksafu.github.io/deep-learning-labs/)**

(GitHub Pages চালু হলে উপরের লিংকটা কাজ করবে। লোকালেও `index.html` ব্রাউজারে খুললে স্লাইড দেখা যাবে।)

## 📂 ফাইলসমূহ

| ফাইল | কী |
|---|---|
| `index.html` | রিভিল.js স্লাইড ডেক (সব ল্যাবের ব্যাখ্যা) |
| `Lab1.ipynb` | Tensors, GradientTape, Binary Classification |
| `Lab2.ipynb` | RNN family — SimpleRNN, LSTM, GRU, Bidirectional |
| `Lab3.ipynb` | CNN family — 1D, Dilated, Residual, 2D/3D demo |
| `daily_temperature.csv` | Lab 2 ও Lab 3-এর training ডেটা (১০০০ সারি) |
| `Lab1_Notes.md` | Lab 1 — লাইন ধরে বাংলা নোট |
| `Lab2_Notes.md` | Lab 2 — লাইন ধরে বাংলা নোট |
| `Lab3_Notes.md` | Lab 3 — লাইন ধরে বাংলা নোট |

## ⚙️ লোকালে চালানো (Run locally)

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
jupyter notebook   # অথবা VS Code / Jupyter Lab
```

> **⚠️ Colab থেকে লোকালে আনলে:** Lab 2 ও Lab 3-এ থাকা
> ```python
> from google.colab import drive
> drive.mount('/content/drive')
> ```
> লাইন দুটো **বাদ দাও**, আর CSV path বদলে শুধু `"daily_temperature.csv"` করো
> (ফাইলটা একই ফোল্ডারে আছে)।

## 🧠 প্রতিটা মডেলের কমন ধাপ

```
ডেটা → প্রস্তুতি (scale/shape) → মডেল → compile → fit → evaluate / predict
```

- **Classification:** output `Dense(1, "sigmoid")`, loss `binary_crossentropy`
- **Regression:** output `Dense(1)`, loss `mse` — **MSE ছোট = ভালো**
