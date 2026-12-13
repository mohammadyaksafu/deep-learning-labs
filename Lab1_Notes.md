# Lab 1 — TensorFlow Tensor, Operations & GradientTape (বাংলা নোট)

> এই ল্যাবে দুইটা বড় কাজ আছে:
> **(A)** Tensor বানানো ও তার উপর বিভিন্ন অপারেশন করা।
> **(B)** একটা ছোট Neural Network দিয়ে **Binary Classification** করা।

---

## 🔹 অংশ A: Tensor Operations এবং GradientTape

### Tensor কী? (ধারণা)
- **Tensor** = সংখ্যার একটা multi-dimensional array (numpy array-এর মতো, কিন্তু GPU-তে চলতে পারে এবং gradient হিসাব রাখতে পারে)।
- `shape` = কয় সারি × কয় কলাম। `ndim` = কয় dimension (2D, 3D ইত্যাদি)।

### কোড ব্যাখ্যা

```python
import tensorflow as tf

A = tf.constant([[1, 2], [3, 4]])   # 2x2 ধ্রুবক (constant) tensor
B = tf.constant([[5, 6], [7, 8]])   # আরেকটা 2x2 tensor
```
- `tf.constant(...)` → এমন একটা tensor যার মান পরিবর্তন হবে না (fixed)।

```python
print(A.shape)   # (2, 2) → 2 সারি, 2 কলাম
print(A.ndim)    # 2      → 2 মাত্রা (dimension)
```

#### ১. Element-wise (একটার সাথে একটা) অপারেশন
```python
addition = A + B          # প্রতিটা ঘরের সাথে ঐ পজিশনের ঘর যোগ হয়
multiplication = A * B    # প্রতিটা ঘর আলাদা আলাদা গুণ হয় (matrix গুণ নয়!)
```
- `A + B` → `[[1+5, 2+6], [3+7, 4+8]] = [[6,8],[10,12]]`
- `A * B` → `[[1*5, 2*6], [3*7, 4*8]] = [[5,12],[21,32]]` (এটা **element-wise গুণ**, ম্যাট্রিক্স গুণ না)

#### ২. Matrix Multiplication (ম্যাট্রিক্স গুণ)
```python
matrix_multiplication = tf.matmul(A, B)
```
- এটা আসল ম্যাট্রিক্স গুণ (সারি × কলাম নিয়ম)।
- ফল: `[[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19,22],[43,50]]`
- ⚠️ পার্থক্য মনে রাখবে: `A * B` = element-wise, `tf.matmul(A,B)` = matrix গুণ।

#### ৩. GradientTape — Gradient (ঢাল/derivative) বের করা
```python
l_rate = 0.1              # learning rate (শেখার হার)
x = tf.Variable(3.0)      # Variable = এমন মান যা train করা যায় (পরিবর্তনযোগ্য)

with tf.GradientTape() as tape:
    y = x**2 + 2*x + 1    # আমাদের function: y = x² + 2x + 1

gradient = tape.gradient(y, x)   # dy/dx বের করবে
```
- **GradientTape** একটা "রেকর্ডার" — ভিতরে যা যা হিসাব হয় সব রেকর্ড করে, পরে derivative বের করে দেয়।
- গণিতে: y = x² + 2x + 1 → dy/dx = **2x + 2**।
- x = 3 হলে gradient = 2(3)+2 = **8.0**।

```python
x_new = x - l_rate * gradient    # Gradient Descent-এর এক ধাপ
```
- **সূত্র:** `new_weight = old_weight − (learning_rate × gradient)`
- এখানে: `3.0 − 0.1 × 8.0 = 3.0 − 0.8 = 2.2`
- 👉 এটাই Neural Network শেখার মূল নিয়ম: gradient-এর উল্টা দিকে ছোট ছোট ধাপে গিয়ে loss কমানো।

**আউটপুট সারাংশ:** x=3.0, y=16.0, gradient=8.0, new x=2.2

---

## 🔹 অংশ B: Keras দিয়ে Binary Classification

### লক্ষ্য
২টা সংখ্যা (feature) দিলে মডেল বলবে উত্তর **0 নাকি 1** (দুই শ্রেণির একটা = binary)।

### ডেটা তৈরি (NumPy দিয়ে)
```python
X = np.array([[0,0],[0,1],[1,0],[1,1],
              [0.2,0.1],[0.9,0.8],[0.1,0.9],[0.8,0.2]], dtype=np.float32)
y = np.array([0,0,0,1,0,1,0,1], dtype=np.float32)
```
- `X` = ইনপুট (৮টা উদাহরণ, প্রতিটায় ২টা feature)।
- `y` = সঠিক উত্তর (label)। যেমন `[1,1]→1`, `[0.9,0.8]→1`, বাকিগুলো বেশিরভাগ 0।
- `dtype=np.float32` → TensorFlow ছোট দশমিক সংখ্যা পছন্দ করে (দ্রুত ও কম মেমরি)।

### মডেল তৈরি (Sequential = স্তরে স্তরে)
```python
model = keras.Sequential([
    keras.layers.Input(shape=(2,)),              # ইনপুটে ২টা সংখ্যা ঢুকবে
    keras.layers.Dense(8, activation="relu"),    # ১ম hidden layer: 8 নিউরন
    keras.layers.Dense(4, activation="relu"),    # ২য় hidden layer: 4 নিউরন
    keras.layers.Dense(1, activation="sigmoid")  # output: 1 নিউরন (0~1 প্রোবাবিলিটি)
])
```
- **Dense** = fully-connected layer (আগের সব নিউরন পরের সব নিউরনের সাথে যুক্ত)।
- **ReLU** activation → ঋণাত্মক হলে 0, ধনাত্মক হলে যেমন আছে তেমন। মডেলকে non-linear (জটিল প্যাটার্ন শেখার) ক্ষমতা দেয়।
- **Sigmoid** → যেকোনো সংখ্যাকে **0 থেকে 1**-এর মধ্যে চাপে। তাই এটা "সম্ভাবনা" (probability) হিসেবে পড়া যায়। Binary classification-এর output-এ সবসময় sigmoid।

### Compile (শেখার নিয়ম ঠিক করা)
```python
model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])
```
- **optimizer="adam"** → ওজন (weight) কীভাবে আপডেট হবে তার স্মার্ট পদ্ধতি (উপরের GradientTape-এর অটোমেটিক রূপ)।
- **loss="binary_crossentropy"** → ভুল মাপার সূত্র, দুই-শ্রেণির সমস্যার জন্য উপযুক্ত। (loss যত কম, মডেল তত ভালো)
- **metrics=["accuracy"]** → শতকরা কত শতাংশ সঠিক, সেটা দেখাবে।

### Train (শেখানো)
```python
history = model.fit(X, y, epochs=50, validation_split=0.25, verbose=1)
```
- **epochs=50** → পুরো ডেটা ৫০ বার দেখবে।
- **validation_split=0.25** → ২৫% ডেটা আলাদা রেখে যাচাই করবে মডেল নতুন ডেটায় কেমন করছে।
- **history** → প্রতি epoch-এর loss/accuracy জমা থাকে (পরে গ্রাফ আঁকতে কাজে লাগে)।

### Evaluate ও Predict
```python
loss, accuracy = model.evaluate(X, y, verbose=0)      # পুরো ডেটায় চূড়ান্ত স্কোর
sample = np.array([[1, 1]], dtype=np.float32)
probability = model.predict(sample, verbose=0)[0][0]  # [1,1]-এর সম্ভাবনা
predicted_class = 1 if probability >= 0.5 else 0       # 0.5-এর বেশি হলে class 1
```
- **নিয়ম:** probability ≥ 0.5 → class 1, নাহলে class 0।

### Trainable Parameters (শেখার যোগ্য প্যারামিটার) গোনা
```python
total_parameters = sum(np.prod(v.shape) for v in model.trainable_variables)
```
- প্রতিটা connection-এর একটা **weight** + প্রতিটা নিউরনের একটা **bias**।
- হিসাব: Layer1 = 2×8+8 = 24, Layer2 = 8×4+4 = 36, Layer3 = 4×1+1 = 5 → **মোট 65**।
- (সূত্র: `(ইনপুট সংখ্যা × নিউরন) + নিউরন`)

### Loss গ্রাফ
```python
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.show()
```
- গ্রাফে লাইন **নিচে নামতে থাকলে** = মডেল শিখছে (loss কমছে) ✅।

---

## ✅ মূল টেকঅ্যাওয়ে (মনে রাখার পয়েন্ট)
1. `A*B` (element-wise) আর `tf.matmul` (matrix) আলাদা।
2. GradientTape দিয়ে derivative বের হয়; `new = old − lr×grad` হলো শেখার সূত্র।
3. Binary classification = hidden layer-এ **ReLU** + output-এ **sigmoid** + loss **binary_crossentropy**।
4. Params = `(inputs × units) + units` প্রতি layer-এ।
5. Loss গ্রাফ নিচে নামা = ভালো শেখা।
