# Lab 2 — RNN পরিবার দিয়ে Temperature Prediction (বাংলা নোট)

> **লক্ষ্য:** নিজের বানানো তাপমাত্রার time-series ডেটা দিয়ে আগের **৫ দিনের** তাপমাত্রা থেকে **পরের দিনের** তাপমাত্রা ভবিষ্যদ্বাণী করা — এবং ৪ রকম RNN তুলনা করা।

---

## 🔹 ০. RNN পরিবার — কোনটা কখন (ধারণা)

| মডেল | কী করে | কখন ব্যবহার |
|---|---|---|
| **Simple / Vanilla RNN** | আগের ধাপের তথ্য hidden state দিয়ে পরের ধাপে পাঠায় | ছোট, সহজ সিকোয়েন্স (সেন্সর, তাপমাত্রা) |
| **Stacked RNN** | একাধিক RNN স্তর উপর-নিচ বসানো | প্যাটার্ন জটিল হলে |
| **LSTM** | memory cell + gate দিয়ে অনেকক্ষণ তথ্য মনে রাখে | লম্বা নির্ভরতা (long-term), text, speech |
| **GRU** | LSTM-এর সহজ রূপ, কম gate/parameter | লম্বা নির্ভরতা দরকার কিন্তু হালকা/দ্রুত মডেল |
| **Bidirectional RNN** | সামনে + পিছনে — দুই দিক থেকে পড়ে | আগের ও পরের দুই দিকের তথ্য থাকলে (text) |

**Time-series কী?** সময় অনুসারে সাজানো সংখ্যার ধারা (যেমন প্রতিদিনের তাপমাত্রা)। আগের মান পরের মানকে প্রভাবিত করে — তাই RNN উপযুক্ত।

---

## 🔹 ১. Google Drive mount (শুধু Colab-এর জন্য)
```python
from google.colab import drive
drive.mount('/content/drive')
```
- ⚠️ **লোকাল পিসিতে এই লাইন কাজ করবে না।** লোকালে চালাতে হলে **এই cell পুরো বাদ দাও / comment করো**।
- আর নিচের সব জায়গায় path বদলে ফেলো:
  - `"/content/drive/My Drive/SWE Deep Learning/daily_temperature.csv"` → শুধু `"daily_temperature.csv"` (একই ফোল্ডারে ফাইল থাকলে)।

---

## 🔹 ২. Synthetic ডেটা তৈরি (NumPy + Pandas)

আসল সেন্সর নেই, তাই **সূত্র দিয়ে নকল (synthetic)** তাপমাত্রা বানানো হয়েছে। এটা কয়েকটা উপাদানের যোগফল:

```python
np.random.seed(42)          # প্রতিবার একই random সংখ্যা → ফল reproduce করা যায়
n = 1000                    # ১০০০ দিনের ডেটা

dates = pd.date_range(start="2025-01-07", periods=n, freq="D")   # ১০০০ টা তারিখ
day = np.arange(n)          # 0,1,2,...,999

seasonal   = 8 * np.sin(2*np.pi*day/365)   # বছরের ঋতু (৩৬৫ দিনে এক চক্র), বড় ঢেউ
short_term = 2 * np.sin(2*np.pi*day/30)    # মাসিক ছোট ওঠানামা (৩০ দিনে এক চক্র)
trend      = 0.002 * day                   # সময়ের সাথে ধীরে ধীরে বাড়ার প্রবণতা
noise      = np.random.normal(0, 1.2, n)   # এলোমেলো শব্দ (বাস্তবতা আনতে)
base_temperature = 25                      # গড় বেস তাপমাত্রা 25°C

temperature = base_temperature + seasonal + short_term + trend + noise
```
- **sin function** → ঢেউয়ের মতো ওঠানামা (ঋতু বোঝাতে)।
- **2π·day/365** → ৩৬৫ দিনে একটা পূর্ণ চক্র (এক বছর)।
- **trend** → লম্বা সময়ে সামান্য উষ্ণ হওয়া (global warming-এর মতো)।
- **noise** → বাস্তব ডেটা কখনো নিখুঁত মসৃণ হয় না, তাই random যোগ।

```python
df = pd.DataFrame({
    "date": dates,
    "day": day + 1,                        # 1 থেকে 1000
    "temperature": np.round(temperature, 2)# ২ দশমিক ঘরে
})
df.to_csv("daily_temperature.csv", index=False)   # লোকালে এই path ব্যবহার করো
print(df.head(10))   # প্রথম ১০ সারি
print(df.shape)      # (1000, 3)
```
- **DataFrame** = টেবিল (Excel-এর মতো সারি–কলাম)।
- `index=False` → বাড়তি index কলাম সেভ হবে না।

> ✅ এই CSV আমি তোমার জন্য আগেই বানিয়ে রেখেছি: `daily_temperature.csv` (DL ফোল্ডারে)।

---

## 🔹 ৩. ডেটা দেখা (Plot)
```python
plt.plot(df["day"], df["temperature"])
plt.xlabel("Day"); plt.ylabel("Temperature"); plt.title("Daily Temperature"); plt.show()
```
- RNN লাগানোর আগে চোখে দেখে নেওয়া — ঢেউ (ঋতু) + ধীরে ওপরে ওঠা দেখা যাবে।

---

## 🔹 ৪. Input–Output Sequence তৈরি (সবচেয়ে গুরুত্বপূর্ণ ধাপ)

ধারণা: আগের **৫ দিন** দেখে **৬ষ্ঠ দিন** অনুমান করব।
উদাহরণ: temp = [25.0, 25.5, 26.0, 26.5, 27.0, 27.5, ...] হলে
- X = [25.0,25.5,26.0,26.5,27.0] → y = 27.5
- X = [25.5,26.0,26.5,27.0,27.5] → y = 28.0 ... (জানালা একঘর করে সরে)

```python
df = pd.read_csv("daily_temperature.csv")       # CSV পড়া
temp = df["temperature"].values.reshape(-1, 1)   # শুধু temperature, কলাম আকারে

scaler = MinMaxScaler()                          # মান 0~1 এ আনবে
temp_scaled = scaler.fit_transform(temp)
```
- **MinMaxScaler কেন?** সব মান 0–1 এ আনলে Neural Network দ্রুত ও স্থিরভাবে শেখে। (সূত্র: (x−min)/(max−min))

```python
sequence_length = 5
X, y = [], []
for i in range(len(temp_scaled) - sequence_length):
    X.append(temp_scaled[i : i+5])       # ৫ দিনের জানালা
    y.append(temp_scaled[i+5])           # পরের দিন (টার্গেট)
X = np.array(X)   # shape: (995, 5, 1) → (নমুনা, টাইমস্টেপ, feature)
y = np.array(y)   # shape: (995, 1)
```
- **X-এর 3D আকার (samples, timesteps, features)** — RNN সবসময় 3D ইনপুট চায়। এখানে feature=1 (শুধু তাপমাত্রা)।

```python
split = int(len(X) * 0.8)        # ৮০% train, ২০% test
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
```
- ⚠️ **Time-series-এ shuffle করা হয় না!** সময়ের ক্রম ঠিক রাখতে প্রথম ৮০% train, শেষ ২০% test (ভবিষ্যৎ দিয়ে টেস্ট)।

---

## 🔹 ৫. চারটি মডেল (গঠন প্রায় একই, শুধু layer type আলাদা)

সবার কমন প্যাটার্ন:
```python
model = Sequential([
    <RNN layer>(8, input_shape=(5, 1)),   # 8 = ইউনিট/নিউরন সংখ্যা
    Dense(1)                              # 1 সংখ্যা আউটপুট (পরের দিনের temp)
])
model.compile(optimizer="adam", loss="mse")   # regression → loss = MSE
model.fit(X_train, y_train, epochs=20, verbose=1)
```
- **input_shape=(5, 1)** → ৫ টাইমস্টেপ, ১ feature।
- **Dense(1)** → একটা সংখ্যা (তাপমাত্রা) বের করবে — কোনো activation নেই কারণ এটা regression (শ্রেণিবিন্যাস নয়)।
- **loss="mse"** (Mean Squared Error) → ভুলের বর্গের গড়; সংখ্যা ভবিষ্যদ্বাণীর (regression) জন্য আদর্শ।

### (ক) Simple RNN
```python
SimpleRNN(8, input_shape=(5, 1))
```
সবচেয়ে বেসিক — আগের ধাপের hidden state পরের ধাপে বয়ে নেয়।

### (খ) LSTM
```python
LSTM(8, input_shape=(5, 1))
```
Memory cell + gate — কোন তথ্য রাখবে/ভুলবে নিজে ঠিক করে, লম্বা নির্ভরতায় ভালো।

### (গ) GRU
```python
GRU(8, input_shape=(5, 1))
```
LSTM-এর হালকা সংস্করণ, কম parameter, প্রায়ই দ্রুত।

### (ঘ) Bidirectional RNN
```python
Bidirectional(SimpleRNN(8, input_shape=(5, 1)))
```
সিকোয়েন্স **সামনে ও পিছনে** দুই দিক থেকে পড়ে, দুই দিকের তথ্য মেলায়।

---

## 🔹 ৬. সব মডেল Evaluate (তুলনা)
```python
simple_rnn_loss = simple_rnn_model.evaluate(X_test, y_test, verbose=0)
lstm_loss       = lstm_model.evaluate(X_test, y_test, verbose=0)
gru_loss        = gru_model.evaluate(X_test, y_test, verbose=0)
bi_loss         = bidirectional_rnn_model.evaluate(X_test, y_test, verbose=0)
# সবগুলোর MSE প্রিন্ট করো — যার MSE সবচেয়ে কম, সে এই ডেটায় সবচেয়ে ভালো।
```
- **MSE যত ছোট, মডেল তত ভালো।** এই সহজ ডেটায় সাধারণত সব মডেলই কাছাকাছি ভালো করে।

---

## ✅ মূল টেকঅ্যাওয়ে
1. **Colab-এর `drive.mount` লোকালে বাদ দাও**, CSV path সহজ করো।
2. Time-series → **sliding window** (৫ ইন → ১ আউট)।
3. RNN ইনপুট সবসময় **3D: (samples, timesteps, features)**।
4. **Scale করো (MinMax)**, আর time-series-এ **shuffle করো না**।
5. Regression → **loss=mse**, output **Dense(1)** (activation নেই)।
6. মডেল তুলনা = **সবচেয়ে কম MSE** জেতে।
