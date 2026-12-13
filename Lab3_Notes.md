# Lab 3 — CNN পরিবার দিয়ে Temperature Prediction (বাংলা নোট)

> **লক্ষ্য:** একই `daily_temperature.csv` ডেটা দিয়ে, আগের **৫ দিন** থেকে **পরের দিনের** তাপমাত্রা অনুমান করা — কিন্তু এবার **CNN** (Convolutional) আর্কিটেকচার দিয়ে, এবং কয়েক রকম CNN তুলনা করা।

---

## 🔹 ০. CNN পরিবার — কোনটা কীসের জন্য (ধারণা)

| মডেল | কী করে | কখন |
|---|---|---|
| **1D CNN** | এক দিক বরাবর (সিকোয়েন্সে) filter চালায় | time-series, audio, signal |
| **2D CNN** | উচ্চতা × প্রস্থ জুড়ে filter | ছবি (image) |
| **3D CNN** | উচ্চতা × প্রস্থ × সময়/গভীরতা | ভিডিও, 3D মেডিকেল স্ক্যান |
| **CNN + Pooling** | conv + pooling দিয়ে আকার ছোট করে মূল feature রাখে | কম হিসাব/ছোট রূপ দরকার হলে |
| **Dilated CNN** | filter-এর ঘরে ফাঁক রেখে বড় এলাকা দেখে | লম্বা-পাল্লার প্যাটার্ন |
| **Residual CNN (ResNet)** | shortcut connection দিয়ে খুব গভীর নেট ট্রেন করা যায় | খুব deep মডেল |

**এখানে কেন বেশিরভাগ 1D CNN?** তাপমাত্রা ডেটা এক-মাত্রিক (একটা সংখ্যার ধারা)। তাই **1D CNN-ই স্বাভাবিক পছন্দ**। 2D/3D শুধু "কীভাবে reshape করে চালানো যায়" তা দেখানোর জন্য (বাস্তবে এই ডেটায় দরকার নেই)।

**CNN time-series-এ কীভাবে কাজ করে?** filter (kernel) একটা ছোট জানালা যেটা সিকোয়েন্সের উপর স্লাইড করে স্থানীয় প্যাটার্ন (যেমন "পরপর বাড়ছে") ধরে।

---

## 🔹 ১. Drive mount (শুধু Colab)
```python
from google.colab import drive
drive.mount('/content/drive')
```
- ⚠️ লোকালে **বাদ দাও**; CSV path `"daily_temperature.csv"` করো।

---

## 🔹 ২–৫. ডেটা প্রস্তুতি (Lab2-এর হুবহু একই)

```python
df = pd.read_csv("daily_temperature.csv")
temp = df["temperature"].values.reshape(-1, 1)
scaler = MinMaxScaler(); temp_scaled = scaler.fit_transform(temp)   # 0~1 এ আনা

sequence_length = 5
X, y = [], []
for i in range(len(temp_scaled) - 5):
    X.append(temp_scaled[i:i+5])   # ৫ দিন
    y.append(temp_scaled[i+5])     # পরের দিন
X = np.array(X)   # (995, 5, 1)
y = np.array(y)   # (995, 1)

split = int(len(X)*0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
```
- (ব্যাখ্যা Lab2 নোটের ধাপ ৪-এর মতোই: window বানানো, scale করা, time-order বজায় রেখে split।)

---

## 🔹 ৬. 1D CNN
```python
one_d_cnn_model = Sequential([
    Conv1D(filters=16, kernel_size=2, activation="relu", input_shape=(5, 1)),
    GlobalAveragePooling1D(),
    Dense(8, activation="relu"),
    Dense(1)
])
one_d_cnn_model.compile(optimizer="adam", loss="mse")
one_d_cnn_model.fit(X_train, y_train, epochs=20, verbose=1)
```
- **Conv1D** → সিকোয়েন্সে filter স্লাইড করে স্থানীয় প্যাটার্ন ধরে।
  - `filters=16` → ১৬টা আলাদা প্যাটার্ন-ডিটেক্টর।
  - `kernel_size=2` → একসাথে পরপর ২ দিন দেখে।
  - `activation="relu"` → non-linearity।
- **GlobalAveragePooling1D** → সব টাইমস্টেপের গড় নিয়ে একটা স্থির আকারের ভেক্টর বানায় (Flatten-এর বিকল্প, কম parameter)।
- **Dense(8)→Dense(1)** → শেষে সাধারণ স্তর দিয়ে একটা সংখ্যা (temp) বের করে।

---

## 🔹 ৭. Dilated CNN
```python
Conv1D(filters=16, kernel_size=2, dilation_rate=2, activation="relu", input_shape=(5, 1))
```
- **একমাত্র পার্থক্য: `dilation_rate=2`** → filter-এর দুই ঘরের মাঝে ১ ঘর ফাঁক রাখে।
- ফলে একই ছোট kernel দিয়ে **আরও দূরের/বড় এলাকা** দেখা যায়, parameter না বাড়িয়েই। লম্বা-পাল্লার প্যাটার্নে উপকারী।

---

## 🔹 ৮. Residual 1D CNN (ResNet ধারণা)

এটা Sequential নয় — **Functional API** (layer-কে ফাংশনের মতো কল করে যুক্ত করা), কারণ এখানে দুটো পথ যোগ করতে হয়।

```python
inputs = Input(shape=(5, 1))

# মূল পথ (main path): পরপর দুটো Conv
x = Conv1D(16, 2, padding="same", activation="relu")(inputs)
x = Conv1D(16, 2, padding="same")(x)

# শর্টকাট পথ (shortcut): ইনপুটকে সরাসরি একই আকারে আনা
shortcut = Conv1D(16, 1, padding="same")(inputs)

# দুই পথ যোগ (residual connection)
x = Add()([x, shortcut])

x = GlobalAveragePooling1D()(x)
x = Dense(8, activation="relu")(x)
outputs = Dense(1)(x)

residual_cnn_model = Model(inputs=inputs, outputs=outputs)
residual_cnn_model.compile(optimizer="adam", loss="mse")
residual_cnn_model.fit(X_train, y_train, epochs=20, verbose=1)
```
- **Residual connection কী?** মূল পথের আউটপুটের সাথে ইনপুটকে সরাসরি **যোগ** করা (`output + input`)।
- **কেন?** গভীর নেটওয়ার্কে gradient হারিয়ে যাওয়া (vanishing) সমস্যা কমে; মডেল "শুধু পরিবর্তনটুকু" শিখলেই চলে, তাই training সহজ হয়।
- **`padding="same"`** → conv-এর পর আউটপুটের দৈর্ঘ্য ইনপুটের সমান থাকে (তাই Add করার সময় আকার মেলে)।
- **shortcut-এ `kernel_size=1`** → channel সংখ্যা ১৬ তে মিলিয়ে নেওয়ার জন্য (আকার মেলাতে)।
- **Add()** → দুই টেনসর element-wise যোগ করে।

---

## 🔹 ৯. তিন CNN তুলনা
```python
one_d_cnn_loss   = one_d_cnn_model.evaluate(X_test, y_test, verbose=0)
dilated_cnn_loss = dilated_cnn_model.evaluate(X_test, y_test, verbose=0)
residual_cnn_loss= residual_cnn_model.evaluate(X_test, y_test, verbose=0)
# MSE ছোট = ভালো
```

---

## 🔹 ১০. 2D CNN (শুধু reshape করে দেখানো)
```python
X_train_2d = X_train.reshape(-1, 5, 1, 1)     # (samples, height=5, width=1, channel=1)
X_test_2d  = X_test.reshape(-1, 5, 1, 1)

cnn_2d_model = Sequential([
    Conv2D(8, (2, 1), activation="relu", input_shape=(5, 1, 1)),  # kernel 2x1
    Flatten(),
    Dense(8, activation="relu"),
    Dense(1)
])
# compile + fit (epochs=20) + evaluate → 2D CNN Test MSE
```
- **Conv2D** আসলে ছবির জন্য (উচ্চতা×প্রস্থ)। এখানে ডেটাকে কৃত্রিমভাবে (5,1,1) আকার দিয়ে "ছবির মতো" বানানো হয়েছে শুধু **দেখানোর জন্য** — তাপমাত্রার মতো 1D ডেটায় এটা দরকার নেই।
- **Flatten()** → multi-dim আউটপুটকে ১ সারিতে সমতল করে Dense-এ দেয়।

---

## 🔹 ১১. 3D CNN (একইভাবে শুধু reshape)
```python
X_train_3d = X_train.reshape(-1, 5, 1, 1, 1)   # 5 dim ইনপুট
X_test_3d  = X_test.reshape(-1, 5, 1, 1, 1)

cnn_3d_model = Sequential([
    Conv3D(8, (2, 1, 1), activation="relu", input_shape=(5, 1, 1, 1)),
    Flatten(),
    Dense(8, activation="relu"),
    Dense(1)
])
# compile + fit + evaluate → 3D CNN Test MSE
```
- **Conv3D** ভিডিও/3D স্ক্যানের জন্য। এখানেও শুধু reshape করে দেখানো — বাস্তব প্রয়োজন নেই।

---

## 🔹 ১২. চূড়ান্ত তুলনা
```python
print("1D CNN MSE :", one_d_cnn_loss)
print("2D CNN MSE :", cnn_2d_mse)
print("3D CNN MSE :", cnn_3d_mse)
```
- **উপসংহার:** এই এক-মাত্রিক ডেটায় সাধারণত **1D CNN**-ই সবচেয়ে মানানসই ও ভালো; 2D/3D জোর করে লাগানো, তাই সুবিধা দেয় না।

---

## ✅ মূল টেকঅ্যাওয়ে
1. 1D ডেটার জন্য **1D CNN** স্বাভাবিক; 2D/3D শুধু reshape-এর ডেমো।
2. **Conv1D**: `filters`=ক'টা প্যাটার্ন, `kernel_size`=জানালার আকার।
3. **Dilated** = kernel-এ ফাঁক (`dilation_rate`) দিয়ে বড় এলাকা, কম parameter।
4. **Residual** = main path + shortcut **Add** → গভীর নেট সহজে ট্রেন (Functional API লাগে)।
5. **GlobalAveragePooling1D** = গড় নিয়ে সমতল (Flatten-এর হালকা বিকল্প)।
6. Regression → **loss=mse**, শেষ **Dense(1)**; **MSE ছোট = ভালো**।
