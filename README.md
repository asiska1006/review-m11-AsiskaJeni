# Review Paper dan GitHub: Klasifikasi Tingkat Kematangan Tandan Buah Segar (TBS) Kelapa Sawit dengan CNN

**Nama:** Asiska Jeni<br>
**NPM:** 1052600007<br>
**Mata kuliah:** Implementation of AI – Pertemuan 11

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asiska1006/review-m11-AsiskaJeni/blob/main/Asiska_Jeni_1052600007_uji_coba_mobilenetv1_sawit.ipynb)

---

## 1. Permasalahan

Kelapa sawit adalah salah satu komoditas perkebunan terbesar di Indonesia. Kualitas minyak sawit sangat bergantung pada kematangan tandan buah segar (TBS) yang dipanen. Kalau buahnya masih mentah, kandungan minyaknya sedikit. Kalau terlalu matang atau sudah busuk, kadar asam lemak bebasnya naik dan mutu minyaknya jadi turun.

Di pabrik, kematangan TBS biasanya dinilai secara manual oleh petugas sortasi dengan melihat warna buah dan jumlah buah yang sudah lepas dari tandannya (brondolan). Masalahnya, penilaian seperti ini bisa beda-beda antara satu petugas dengan petugas lain. Petugas juga bisa capek kalau truk yang datang banyak, dan prosesnya jadi lambat.

Dari situ saya tertarik melihat bagaimana masalah ini bisa dibantu dengan Deep Learning. Idenya sederhana: foto TBS dimasukkan ke model, lalu model menentukan tingkat kematangannya.

**Jenis data:** gambar (citra RGB)

## 2. Referensi

| | |
|---|---|
| **Judul paper** | Annotated Datasets of Oil Palm Fruit Bunch Piles for Ripeness Grading Using Deep Learning |
| **Penulis & tahun** | Suharjito, F. A. Junior, Y. P. Koeswandy, Debi, P. W. Nurhayati, M. Asrol, & Marimin (2023) |
| **Jurnal / konferensi** | Scientific Data, Vol. 10, Artikel 72 |
| **DOI / link paper** | https://doi.org/10.1038/s41597-023-01958-x |
| **Repositori GitHub** | https://github.com/ryanalpha/ripeness-palm-oil |
| **Notebook yang dicoba** | `MobileNetV1.ipynb` (di repo juga ada `LeNet.ipynb`, `Alexnet.ipynb`, dan `MobileNetV2.ipynb`) |

Saya memilih paper ini karena penelitinya dari Indonesia dan datanya diambil langsung di pabrik kelapa sawit di Kalimantan Selatan. Paper ini membagi TBS ke dalam 6 kelas: *unripe* (mentah), *under-ripe* (kurang matang), *ripe* (matang), *overripe* (terlalu matang), *empty bunch* (tandan kosong), dan *abnormal*.

Untuk repositorinya, saya memakai repo `ryanalpha/ripeness-palm-oil` karena kelas yang dipakai sama persis (6 kelas) dan fotonya juga mirip, yaitu tandan sawit yang diletakkan di tanah. Bedanya, repo ini bukan kode resmi dari penulis paper. Paper memakai deteksi objek (YOLOv4), sedangkan repo memakai klasifikasi gambar (MobileNet, AlexNet, LeNet). Perbedaan ini saya bahas lagi di bagian kelebihan, keterbatasan, dan insight.

## 3. Metode

### 3.1 Metode pada paper (deteksi objek dengan YOLOv4)

Fokus utama paper ini sebenarnya adalah membuat **dataset**. Penulis merekam video tumpukan TBS di halaman pabrik pakai HP, lalu mengambil gambar dari video tersebut. Setiap tandan di gambar diberi kotak (*bounding box*) dan label kelas kematangannya. Ini berbeda dari kebanyakan dataset lain yang biasanya cuma berisi satu tandan per foto.

Untuk menguji datasetnya, penulis melatih **YOLOv4**. YOLOv4 adalah model deteksi objek, jadi dalam satu gambar model bisa menemukan beberapa tandan sekaligus dan menentukan kelas masing-masing. Model diuji dengan tiga ukuran input, yaitu 320, 416, dan 512 piksel.

### 3.2 Metode pada repositori (klasifikasi gambar dengan transfer learning)

Repo acuan memakai cara yang lebih sederhana. Satu gambar berisi satu tandan, dan model hanya perlu menebak kelasnya, tanpa mencari letak tandan di gambar. Model yang dicoba ada empat:

- LeNet dan AlexNet, yaitu CNN klasik yang dilatih dari awal;
- MobileNetV1 dan MobileNetV2, yaitu CNN ringan yang sudah pernah dilatih di dataset ImageNet, lalu disesuaikan untuk 6 kelas TBS (*transfer learning*).

MobileNet dibuat supaya ringan dan cepat, jadi kalau hasilnya bagus, model ini bisa saja dipasang di HP untuk membantu petugas sortasi.

## 4. Alur Proses

```
Foto/Video TBS → Pra-pemrosesan → Pemodelan (CNN) → Evaluasi
```

### 4.1 Pra-pemrosesan

**Di paper:**
- Video direkam pakai HP dengan resolusi 1280×720, sambil memutari tumpukan TBS selama 10–15 detik. Perekaman dilakukan siang hari saat cuaca cerah, kurang lebih selama dua bulan.
- Dari setiap video diambil satu gambar per detik, lalu ukurannya diubah menjadi 416×416 piksel.
- Setiap tandan diberi kotak secara manual dengan aplikasi DarkLabel, lalu formatnya diubah ke format YOLO lewat Roboflow.
- Data dibagi menjadi 2.908 gambar latih, 835 validasi, dan 417 uji.

**Di repo (notebook MobileNetV1):**
- Gambar sudah dipisah ke folder *training*, *validation*, dan *testing* (3.384, 584, dan 139 gambar, dilihat dari output notebook).
- Ukuran gambar diubah menjadi 224×224 piksel sesuai input MobileNet.
- Nilai piksel dibagi 255 supaya berada di rentang 0–1.
- Data latih diberi augmentasi berupa *horizontal flip*.
- Label diambil dari nama folder dan diubah ke bentuk *one-hot encoding*.

### 4.2 Pemodelan

**Di paper:** YOLOv4 dengan batch 64, learning rate 0,001, dan 12.000 iterasi.

**Di repo (MobileNetV1):**
- Memakai MobileNet yang sudah dilatih di ImageNet, tapi lapisan klasifikasi aslinya dibuang.
- Di atasnya ditambahkan `GlobalAveragePooling2D`, tiga lapisan Dense (1024, 1024, dan 512 neuron dengan ReLU), lalu lapisan output Softmax untuk 6 kelas.
- Optimizer yang dipakai SGD dengan learning rate 0,0001.
- Training dijalankan maksimal 200 epoch dengan *early stopping*. Di output notebook, training berhenti di epoch 79.

### 4.3 Evaluasi

**Hasil di paper** (data uji):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| YOLOv4-320 | 0,99 | 1,00 | 0,99 |
| YOLOv4-416 | 0,97 | 1,00 | 0,98 |
| YOLOv4-512 | 0,99 | 1,00 | 0,99 |

**Hasil di repo** (MobileNetV1, 139 gambar uji, dari output notebook):

Akurasi ujinya **73%** dengan macro F1 **0,70**. Di README repo tertulis akurasinya 80%, tapi output notebook-nya menunjukkan 73% di data uji dan sekitar 74% di data validasi. Akurasi latihnya sudah sekitar 90%, jadi selisihnya cukup jauh dengan validasi. Artinya model mulai *overfitting*.

Kalau dilihat dari *confusion matrix*, kelas dengan indeks 3 paling sering salah (recall hanya 0,33), dan kebanyakan tertukar dengan kelas di sebelahnya. Kalau urutan kelasnya mengikuti nama folder secara alfabetis (default Keras), kelas itu adalah **underripe**. Menurut saya ini wajar, karena warna buah yang kurang matang memang berada di antara mentah dan matang.

## 5. Kelebihan

Menurut saya, kelebihan terbesar paper ini adalah datanya yang dekat dengan kondisi asli di Indonesia. Datanya diambil langsung di pabrik, dan kelasnya juga lengkap sampai ke tandan kosong dan buah abnormal, yang sering tidak ada di dataset lain. Datasetnya juga dibuka untuk umum, jadi bisa dipakai peneliti lain. Pendekatan deteksi objek di paper juga lebih cocok dengan kondisi di pabrik, karena TBS di sana memang datang bertumpuk, bukan satu per satu.

Dari sisi repo, kodenya pendek dan cukup mudah dipahami untuk pemula karena memakai Keras. Repo ini juga membandingkan beberapa model sekaligus, dari LeNet sampai MobileNet. Selain itu, di dalam repo ada sampel data sekitar 300 gambar, jadi notebook-nya bisa langsung dicoba tanpa harus mencari dataset sendiri.

## 6. Keterbatasan

Hasil di paper sangat tinggi (F1 0,98–0,99), tapi menurut saya perlu dilihat lebih hati-hati. Gambarnya diambil dari video, jadi gambar yang berurutan pasti sangat mirip. Kalau gambar yang hampir sama masuk ke data latih dan data uji sekaligus, skornya bisa terlihat lebih bagus dari kemampuan model yang sebenarnya. Selain itu, semua video direkam siang hari saat cerah di halaman pabrik. Penulis sendiri menyebut hasilnya bisa turun kalau dipakai di kebun yang latarnya lebih ramai. Jumlah data tandan kosong dan buah abnormal juga lebih sedikit dibanding kelas lain, dan datanya tidak diberi augmentasi.

Repo acuannya juga punya beberapa kekurangan. README-nya sangat singkat, dan tidak dijelaskan dari mana dataset lengkapnya (sekitar 4.100 gambar). Dataset lengkap itu juga tidak diunggah, hanya sampelnya saja. Akurasi yang ditulis di README (80%) juga berbeda dengan output notebook (73%). Kodenya pun sudah usang: path folder masih path Windows di komputer pembuatnya, dan beberapa sintaks Keras-nya sudah tidak bisa dipakai di versi sekarang. Terakhir, karena repo ini memakai klasifikasi, model hanya cocok untuk foto yang berisi satu tandan. Kalau dalam satu foto ada beberapa tandan, model tidak bisa memisahkannya.

## 7. Insight

1. Satu masalah yang sama ternyata bisa diselesaikan dengan cara yang berbeda. Kematangan TBS bisa dijadikan masalah klasifikasi atau deteksi objek. Klasifikasi lebih sederhana dan ringan, tapi fotonya harus rapi dan berisi satu tandan. Deteksi objek lebih rumit, tapi lebih sesuai dengan kondisi di pabrik.
2. Skor yang tinggi belum tentu berarti modelnya bagus. Paper mendapat F1 hampir sempurna, sedangkan repo hanya sekitar 73%. Bedanya bukan cuma di model, tapi juga di cara data dibagi. Saya jadi lebih paham kenapa data latih dan data uji harus benar-benar terpisah, apalagi kalau datanya berasal dari video.
3. Kelas yang posisinya di tengah paling susah ditebak. Model paling sering salah di kelas yang berdekatan, misalnya kurang matang dengan mentah atau matang. Ini mirip dengan petugas sortasi yang juga sering ragu di kelas peralihan.
4. Transfer learning sangat membantu kalau datanya tidak banyak. Dengan MobileNet yang sudah dilatih di ImageNet, model bisa mengenali warna dan tekstur buah walaupun data latihnya hanya ribuan gambar.
5. Setting training ternyata sama pentingnya dengan model. Waktu saya coba sendiri di Colab, model dan data yang sama hanya mendapat akurasi 13,6% dengan setting asli, tapi naik jadi 59,3% setelah optimizer diganti Adam dan bobot MobileNet dibekukan. Tapi akurasi latih yang langsung 100% juga menunjukkan bahwa kalau datanya sedikit, model gampang sekali menghafal.
6. Mencoba menjalankan kode orang lain ternyata tidak selalu lancar. Versi library, path folder, dan ketersediaan data bisa jadi kendala. Dari sini saya belajar pentingnya dokumentasi yang jelas di sebuah repositori.

## 8. Uji Coba di Google Colab

Notebook acuan yang saya coba adalah `MobileNetV1.ipynb` dari repo `ryanalpha/ripeness-palm-oil`. Notebook uji coba saya ada di repo ini (`Asiska_Jeni_1052600007_uji_coba_mobilenetv1_sawit.ipynb`) dan bisa dibuka lewat tombol **Open in Colab** di bagian atas README. Saya menjalankannya di Google Colab dengan GPU T4.

### 8.1 Menyiapkan repositori dan data

Pertama, saya clone repo acuan ke Colab lalu mengekstrak file `palm_oil_train_data.zip`. Isinya 6 folder sesuai kelas kematangan.

![Clone repositori dan ekstrak dataset](images/01_clone_dataset.png)

### 8.2 Kode asli langsung error

Waktu saya jalankan baris import dari notebook asli, langsung muncul error `ModuleNotFoundError: No module named 'keras.layers.core'`. Ini karena notebook-nya dibuat dengan Keras versi lama, sedangkan Colab sekarang sudah memakai versi baru. Selain itu ada beberapa bagian lain yang juga harus diganti:

- `SGD(lr=1e-4)` harus diubah jadi `SGD(learning_rate=1e-4)`, karena argumen `lr` sudah tidak dipakai lagi;
- `plot_confusion_matrix` dari scikit-learn sudah tidak ada;
- path dataset-nya masih path Windows di komputer pembuat repo (`C:\Users\ryana\...`), dan dataset lengkapnya tidak ikut diunggah.

![Error saat menjalankan kode asli](images/02_error_kode_asli.png)

### 8.3 Perbaikan yang saya lakukan

Import-nya saya ganti ke `tensorflow.keras`, argumen `lr` saya ganti `learning_rate`, dan datanya saya ambil dari sampel `palm_oil_train_data` (301 gambar). Sampel ini tidak dipisah ke folder training, validation, dan testing, jadi saya bagi sendiri 80:20 dengan `validation_split=0.2`. Hasilnya 242 gambar latih dan 59 gambar validasi.

![Memuat data](images/03_load_data.png)

### 8.4 Percobaan 1: setting sama dengan notebook asli

Di percobaan pertama, model dan setting-nya saya samakan dengan notebook asli: MobileNet dari ImageNet, tiga lapisan Dense (1024–1024–512), dan optimizer SGD dengan learning rate 0,0001. Bedanya, saya hanya melatihnya 30 epoch.

![Proses training percobaan 1](images/04_training_percobaan1.png)

![Grafik akurasi dan loss percobaan 1](images/05_grafik_percobaan1.png)

![Evaluasi percobaan 1](images/06_evaluasi_percobaan1.png)

Hasilnya kurang bagus. Akurasi latihnya cuma naik pelan sampai 34,7%, dan akurasi validasinya hanya **13,6%**. Angka ini kurang lebih sama dengan menebak secara acak dari 6 kelas (16,7%). Model bahkan tidak pernah benar menebak kelas *ripe*, *underripe*, dan *upnormal*. Dari grafiknya, loss memang turun, tapi pelan sekali.

Menurut saya penyebabnya adalah learning rate SGD yang terlalu kecil untuk data sesedikit ini. Di notebook asli, model dilatih 79 epoch dengan 106 langkah per epoch, jadi totalnya sekitar 8.400 langkah. Di percobaan saya, satu epoch cuma 8 langkah, jadi totalnya hanya 240 langkah. Modelnya belum sempat belajar banyak.

### 8.5 Percobaan 2: bobot MobileNet dibekukan dan optimizer Adam

Karena hasil percobaan 1 jelek, saya coba mengubah beberapa hal:

- bobot MobileNet saya bekukan (`trainable = False`), jadi yang dilatih hanya lapisan klasifikasi di atasnya;
- lapisan Dense saya kurangi jadi satu lapisan saja dengan 512 neuron;
- optimizer saya ganti ke Adam dengan learning rate 0,001.

![Kode percobaan 2](images/07_kode_percobaan2.png)

![Hasil percobaan 2](images/08_hasil_percobaan2.png)

Akurasi validasinya naik jadi **59,3%** (macro F1 0,59). Kelas yang paling mudah dikenali adalah *emptybunch* dan *ripe* (F1 0,70). Yang paling susah adalah *upnormal* atau buah abnormal (F1 0,32), yang sering tertukar dengan *emptybunch* dan *unripe*. Tapi akurasi latihnya sudah 100% sejak epoch ke-9, sementara akurasi validasinya hanya di kisaran 55–65%. Ini tanda model **overfitting**, karena data latihnya cuma 242 gambar.

### 8.6 Ringkasan hasil

| Percobaan | Setting | Akurasi latih | Akurasi validasi | Macro F1 |
|---|---|---|---|---|
| Notebook asli (dataset lengkap, dari output repo) | SGD lr 0,0001, 79 epoch | ±90% | ±74% (uji 73%) | 0,70 |
| Percobaan 1 (sampel 301 gambar) | SGD lr 0,0001, 30 epoch | 34,7% | 13,6% | 0,12 |
| Percobaan 2 (sampel 301 gambar) | MobileNet dibekukan + Adam lr 0,001, 30 epoch | 100% | 59,3% | 0,59 |

Dari uji coba ini ada tiga hal yang saya dapat. Pertama, kode di repo acuan harus disesuaikan dulu supaya bisa jalan di Colab. Kedua, setting optimizer sangat berpengaruh. Dengan data dan model yang sama, akurasinya bisa naik dari 13,6% ke 59,3% hanya dengan mengganti optimizer dan membekukan bobot. Ketiga, kalau datanya sedikit, model cepat sekali overfitting. Untuk mendekati hasil repo asli (73%), sepertinya perlu dataset lengkap, augmentasi yang lebih banyak, atau tambahan dropout.

**Cara menjalankan ulang notebook saya:**

1. Klik tombol **Open in Colab** di bagian atas README.
2. Ganti runtime ke GPU lewat **Runtime → Change runtime type → T4 GPU**.
3. Pilih **Runtime → Run all**. Sel di bagian 2 memang sengaja dibiarkan error (itu kode asli dari repo acuan). Kalau eksekusinya berhenti di situ, klik sel di bagian 3 lalu pilih **Runtime → Run cell and below**.

## 9. Sumber

1. Suharjito, Junior, F. A., Koeswandy, Y. P., Debi, Nurhayati, P. W., Asrol, M., & Marimin. (2023). *Annotated Datasets of Oil Palm Fruit Bunch Piles for Ripeness Grading Using Deep Learning.* Scientific Data, 10, 72. DOI: [10.1038/s41597-023-01958-x](https://doi.org/10.1038/s41597-023-01958-x). Akses terbuka: [PMC9899224](https://pmc.ncbi.nlm.nih.gov/articles/PMC9899224/)
2. Dataset paper di Science Data Bank: DOI [10.57760/sciencedb.j00001.00713](https://doi.org/10.57760/sciencedb.j00001.00713)
3. Repositori acuan: [github.com/ryanalpha/ripeness-palm-oil](https://github.com/ryanalpha/ripeness-palm-oil)

---

**Isi repositori ini:** `README.md` (review), `Asiska_Jeni_1052600007_uji_coba_mobilenetv1_sawit.ipynb` (notebook uji coba di Colab), dan folder `images/` (screenshot uji coba).
