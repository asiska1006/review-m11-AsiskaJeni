# Review M11: Klasifikasi Tingkat Kematangan Tandan Buah Segar (TBS) Kelapa Sawit dengan CNN

**Nama:** Asiska Jeni<br>
**NPM:** 1052600007<br>
**Mata kuliah:** Implementation of AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asiska1006/review-m11-AsiskaJeni/blob/main/Asiska_Jeni_1052600007_uji_coba_mobilenetv1_sawit.ipynb)

## Isi Repo

- `README.md`: review paper dan repositori acuan (dokumen ini)
- `Asiska_Jeni_1052600007_uji_coba_mobilenetv1_sawit.ipynb`: notebook uji coba di Google Colab (percobaan 1 dan 2)
- `images/`: screenshot hasil uji coba yang dipakai di README

## Cara Menjalankan Notebook

1. Klik tombol **Open in Colab** di atas, atau buka file notebook lalu klik **Open in Colab**.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Pilih **Runtime → Run all**. Sel di bagian 2 sengaja menampilkan error dari kode asli. Jika eksekusi berhenti di situ, klik sel di bagian 3 lalu pilih **Runtime → Run cell and below**.

---

## 1. Deskripsi Permasalahan

Indonesia adalah produsen minyak sawit terbesar di dunia, dan kualitas minyak yang dihasilkan sangat dipengaruhi oleh tingkat kematangan tandan buah segar (TBS) yang masuk ke pabrik. Buah yang dipanen terlalu muda kadar minyaknya masih rendah, sedangkan buah yang terlalu matang atau busuk bisa menaikkan kadar asam lemak bebas sehingga mutu minyaknya turun.

Di lapangan, penilaian kematangan (proses *grading*) biasanya masih dilakukan secara manual oleh petugas sortasi. Petugas melihat warna buah dan menghitung jumlah brondolan (buah yang lepas dari tandan). Cara ini punya beberapa masalah:

- hasilnya bisa berbeda antarpetugas karena penilaian visual bersifat subjektif;
- petugas bisa kelelahan ketika jumlah TBS yang masuk sangat banyak;
- prosesnya lambat, padahal truk pengangkut TBS terus berdatangan.

Karena itu, saya tertarik dengan pendekatan *computer vision*: kamera memotret TBS, lalu model Deep Learning menentukan kelas kematangannya secara otomatis. Jenis data yang dipakai adalah **data gambar (citra RGB)**.

## 2. Referensi yang Direview

| | |
|---|---|
| **Paper** | Suharjito, Junior, F. A., Koeswandy, Y. P., Debi, Nurhayati, P. W., Asrol, M., & Marimin. (2023). *Annotated Datasets of Oil Palm Fruit Bunch Piles for Ripeness Grading Using Deep Learning.* Scientific Data, 10, 72. |
| **DOI paper** | [10.1038/s41597-023-01958-x](https://doi.org/10.1038/s41597-023-01958-x) |
| **Repositori acuan** | [github.com/ryanalpha/ripeness-palm-oil](https://github.com/ryanalpha/ripeness-palm-oil) |
| **Notebook yang dicoba** | `MobileNetV1.ipynb` (repositori juga berisi `LeNet.ipynb`, `Alexnet.ipynb`, dan `MobileNetV2.ipynb`) |

**Alasan memilih kedua referensi ini.** Paper Suharjito dkk. dibuat oleh peneliti Indonesia dengan data dari pabrik kelapa sawit di Kalimantan Selatan, jadi sangat dekat dengan kondisi nyata di Indonesia. Paper ini menetapkan **6 kelas kematangan**: *unripe* (mentah), *under-ripe* (kurang matang), *ripe* (matang), *overripe* (terlalu matang), *empty bunch* (tandan kosong), dan *abnormal*. Repositori acuan memakai **6 kelas yang sama** dan foto TBS yang diambil dalam kondisi serupa (tandan diletakkan di tanah), lalu menyelesaikannya dengan model klasifikasi CNN.

Perlu dicatat, repositori ini **bukan kode resmi dari penulis paper**. Paper menyelesaikan masalah dengan *object detection* (YOLOv4), sedangkan repositori memakai *image classification* (MobileNet, AlexNet, LeNet). Menurut saya perbedaan ini justru menarik untuk dibandingkan, dan saya bahas di bagian kelebihan, keterbatasan, dan insight.

## 3. Ringkasan Metode

### 3.1 Metode pada paper (deteksi objek dengan YOLOv4)

Kontribusi utama paper ini adalah **dataset**, bukan model baru. Penulis merekam video tumpukan TBS di halaman pabrik kelapa sawit menggunakan *smartphone*. Mereka lalu mengambil frame dari video tersebut dan memberi kotak pembatas (*bounding box*) untuk setiap tandan beserta kelas kematangannya. Ini berbeda dengan dataset sebelumnya yang umumnya hanya berisi foto satu tandan per gambar.

Untuk membuktikan bahwa dataset ini layak dipakai, penulis melatih **YOLOv4**, yaitu model deteksi objek yang dalam satu kali proses bisa menemukan lokasi beberapa tandan sekaligus dan menentukan kelas masing-masing. YOLOv4 diuji pada tiga ukuran input: 320, 416, dan 512 piksel.

### 3.2 Metode pada repositori (klasifikasi gambar dengan transfer learning)

Repositori acuan menyelesaikan masalah yang sama dengan cara yang lebih sederhana: **satu gambar berisi satu tandan, dan model hanya menebak kelasnya** tanpa menentukan lokasinya. Model yang dicoba:

- **LeNet** dan **AlexNet**: arsitektur CNN klasik yang dilatih dari nol;
- **MobileNetV1** dan **MobileNetV2**: arsitektur CNN ringan yang sudah dilatih sebelumnya pada ImageNet (*pretrained*), kemudian disesuaikan untuk 6 kelas TBS (*transfer learning*).

MobileNet dirancang supaya ringan dan cepat. Jadi kalau berhasil, model ini berpotensi dipasang di HP atau perangkat kecil di area sortasi.

## 4. Alur Proses

```
Foto/Video TBS ──► Pra-pemrosesan ──► Pemodelan (CNN) ──► Evaluasi
```

### 4.1 Pra-pemrosesan

**Pada paper:**
- Video direkam dengan *smartphone* beresolusi 1280×720, berputar 360° mengelilingi tumpukan TBS selama 10–15 detik. Perekaman dilakukan siang hari saat cuaca cerah, selama sekitar dua bulan.
- Dari setiap video diambil satu frame per detik, lalu frame diubah ukurannya menjadi 416×416 piksel.
- Setiap tandan diberi *bounding box* secara manual dengan aplikasi DarkLabel, lalu dikonversi ke format YOLO dengan bantuan Roboflow.
- Data dibagi menjadi 2.908 gambar latih, 835 validasi, dan 417 uji.

**Pada repositori (notebook MobileNetV1):**
- Gambar dibagi ke folder *training*, *validation*, dan *testing* (3.384, 584, dan 139 gambar menurut output notebook).
- Ukuran gambar diubah menjadi 224×224 piksel sesuai input MobileNet.
- Nilai piksel dinormalisasi ke rentang 0–1 (`rescale=1./255`).
- Augmentasi sederhana berupa *horizontal flip* pada data latih.
- Label dibuat otomatis dari nama folder dan diubah ke bentuk *one-hot encoding* (`class_mode='categorical'`).

### 4.2 Pemodelan

**Pada paper:** YOLOv4 dengan batch 64, learning rate 0,001, dan 12.000 iterasi (*max batches*).

**Pada repositori (MobileNetV1):**
- Bagian dasar MobileNet *pretrained* ImageNet dipakai tanpa lapisan klasifikasi aslinya (`include_top=False`).
- Di atasnya ditambahkan `GlobalAveragePooling2D`, tiga lapisan Dense (1024, 1024, 512 neuron, aktivasi ReLU), dan lapisan output Softmax 6 kelas.
- Optimizer SGD dengan learning rate 0,0001 dan loss *categorical cross-entropy*.
- Training maksimal 200 epoch dengan *early stopping* (patience 6). Di output notebook, training berhenti di epoch 79.

### 4.3 Evaluasi

**Pada paper** (data uji):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| YOLOv4-320 | 0,99 | 1,00 | 0,99 |
| YOLOv4-416 | 0,97 | 1,00 | 0,98 |
| YOLOv4-512 | 0,99 | 1,00 | 0,99 |

**Pada repositori** (MobileNetV1, data uji 139 gambar, diambil dari output notebook):

- Akurasi uji **73%** dan macro F1 **0,70**. README repositori menyebut akurasi 80%, tetapi output notebook menunjukkan 73% di data uji dan sekitar 74% di data validasi.
- Akurasi latih mencapai sekitar 90%, sedangkan akurasi validasi tertahan di sekitar 74%. Ini tanda model mulai *overfitting*.
- Dari *confusion matrix*, kelas dengan indeks 3 paling sulit dikenali (recall hanya 0,33), dan banyak gambarnya tertukar ke kelas di sebelahnya. Jika urutan kelas mengikuti nama folder secara alfabetis seperti default Keras, kelas ini adalah **underripe**. Ini masuk akal, karena buah kurang matang memang warnanya berada di antara mentah dan matang.

## 5. Kelebihan dan Keterbatasan

### Kelebihan

- **Paper dekat dengan kondisi nyata di Indonesia.** Datanya diambil langsung di pabrik kelapa sawit Kalimantan Selatan, dengan 6 kelas yang sesuai dengan praktik sortasi di pabrik, termasuk tandan kosong dan buah abnormal yang sering diabaikan dataset lain.
- **Dataset paper dibuka untuk umum** (Science Data Bank) dan dilengkapi anotasi, sehingga peneliti lain bisa memakainya.
- **Pendekatan deteksi objek pada paper lebih realistis**, karena di pabrik TBS memang datang bertumpuk, bukan satu per satu.
- **Repositori mudah dipahami pemula.** Kodenya pendek, memakai Keras, dan membandingkan beberapa arsitektur dari yang klasik (LeNet) sampai yang modern dan ringan (MobileNet).
- **Repositori menyertakan sampel data** (`palm_oil_train_data.zip`, sekitar 300 gambar), jadi notebook bisa langsung dicoba tanpa mencari dataset sendiri.

### Keterbatasan

- **Hasil paper sangat tinggi (F1 0,98–0,99), tapi perlu dicermati.** Data berasal dari frame video yang berurutan, sehingga gambar yang mirip sekali bisa masuk ke data latih dan data uji sekaligus. Akibatnya skor bisa terlihat lebih baik daripada performa sebenarnya pada data yang benar-benar baru.
- **Kondisi perekaman terbatas.** Semua video direkam siang hari dalam cuaca cerah di halaman pabrik. Penulis sendiri mengakui performa bisa turun di kebun yang latarnya lebih kompleks.
- **Data tidak seimbang.** Kelas tandan kosong dan abnormal lebih sulit didapat sehingga jumlahnya lebih sedikit. Paper juga tidak memakai augmentasi.
- **Repositori kurang terdokumentasi.** README sangat singkat, sumber dataset lengkapnya (sekitar 4.100 gambar) tidak dijelaskan, dan dataset lengkap itu tidak ikut diunggah. Yang tersedia hanya sampel sekitar 300 gambar.
- **Klaim akurasi di README tidak sama dengan output notebook** (80% vs 73%).
- **Kode repositori sudah usang.** Notebook memakai path folder Windows lokal dan sintaks Keras/TensorFlow versi lama, sehingga tidak bisa langsung jalan di Colab tanpa perbaikan (lihat bagian 7).
- **Klasifikasi hanya cocok untuk satu tandan per gambar.** Kalau dalam satu foto ada beberapa tandan, model klasifikasi tidak bisa memisahkannya. Di sinilah pendekatan deteksi objek seperti di paper lebih unggul.

## 6. Insight yang Saya Peroleh

1. **Cara merumuskan masalah menentukan pilihan model.** Masalah yang sama (kematangan TBS) bisa diselesaikan sebagai klasifikasi atau deteksi objek. Klasifikasi lebih sederhana dan ringan, tapi butuh foto yang rapi berisi satu tandan. Deteksi objek lebih rumit, tapi lebih cocok dengan kondisi di pabrik yang tandannya bertumpuk.
2. **Skor tinggi belum tentu berarti model bagus.** Paper melaporkan F1 hampir sempurna, sedangkan repositori hanya sekitar 73%. Perbedaan ini bukan hanya soal arsitektur, tetapi juga cara data dibagi. Saya jadi sadar pentingnya memastikan tidak ada gambar yang hampir sama di data latih dan data uji, terutama kalau datanya berasal dari video.
3. **Kelas yang bertingkat lebih sulit di bagian tengahnya.** Kesalahan model paling banyak terjadi pada kelas yang posisinya berdekatan, misalnya kurang matang dengan mentah atau matang. Ini mirip dengan petugas sortasi yang juga sering ragu di kelas peralihan. Ke depan, pendekatan yang memperhitungkan urutan kelas (*ordinal classification*) mungkin bisa membantu.
4. **Transfer learning sangat membantu untuk data terbatas.** Dengan MobileNet *pretrained*, model bisa belajar fitur warna dan tekstur buah walaupun data latihnya hanya ribuan gambar.
5. **Setting training sama pentingnya dengan arsitektur.** Saat saya mencoba sendiri di Colab, model dan data yang sama memberi akurasi 13,6% dengan setting asli, tetapi 59,3% setelah optimizer diganti Adam dan bobot MobileNet dibekukan. Namun akurasi latih yang langsung 100% juga mengingatkan saya bahwa data yang sedikit membuat model mudah menghafal, bukan belajar.
6. **Dari sisi praktik,** mencoba kode orang lain mengajarkan bahwa dokumentasi, versi library, dan ketersediaan data sama pentingnya dengan modelnya. Repositori yang bagus seharusnya mencantumkan sumber data, versi library, dan hasil yang konsisten dengan notebook-nya.

## 7. Uji Coba Notebook di Google Colab

**Notebook acuan:** `MobileNetV1.ipynb` dari repositori `ryanalpha/ripeness-palm-oil`
**Notebook uji coba saya:** [buka di Google Colab](https://colab.research.google.com/drive/1CBk7wRijZfx2fiq5w-mI8BIRCyfh7JX6)
**Runtime:** Google Colab, GPU T4

### 7.1 Menyiapkan repositori dan data

Repositori di-clone ke Colab, lalu file `palm_oil_train_data.zip` diekstrak. Isinya 6 folder sesuai kelas kematangan.

![Clone repositori dan ekstrak dataset](images/01_clone_dataset.png)

### 7.2 Kode asli langsung error

Saat saya mencoba baris import dari notebook asli, muncul error `ModuleNotFoundError: No module named 'keras.layers.core'`. Notebook ini ditulis untuk Keras versi lama, sedangkan Colab sekarang memakai TensorFlow/Keras versi baru. Selain itu ada beberapa bagian lain yang juga tidak cocok lagi:

- `SGD(lr=1e-4)` harus diganti `SGD(learning_rate=1e-4)` karena argumen `lr` sudah dihapus;
- `plot_confusion_matrix` dari scikit-learn sudah tidak tersedia;
- path dataset masih berupa folder Windows di komputer pembuat repositori (`C:\Users\ryana\...`), dan dataset lengkapnya tidak ikut diunggah.

![Error saat menjalankan kode asli](images/02_error_kode_asli.png)

### 7.3 Perbaikan yang saya lakukan

Import saya ganti ke `tensorflow.keras`, argumen `lr` diganti `learning_rate`, dan data diambil dari sampel `palm_oil_train_data` (301 gambar). Karena sampel ini tidak dipisah menjadi folder training/validation/testing, saya membaginya 80:20 dengan `validation_split=0.2`, sehingga diperoleh 242 gambar latih dan 59 gambar validasi.

![Memuat data](images/03_load_data.png)

### 7.4 Percobaan 1: setting sesuai notebook asli

Arsitektur dan setting dibuat sama seperti notebook asli: MobileNet *pretrained* ImageNet, tiga lapisan Dense (1024–1024–512), optimizer SGD dengan learning rate 0,0001. Saya melatihnya selama 30 epoch.

![Proses training percobaan 1](images/04_training_percobaan1.png)

![Grafik akurasi dan loss percobaan 1](images/05_grafik_percobaan1.png)

![Evaluasi percobaan 1](images/06_evaluasi_percobaan1.png)

Hasilnya kurang baik. Akurasi latih hanya naik pelan sampai 34,7%, dan akurasi validasi hanya **13,6%**, kurang lebih sama dengan menebak acak dari 6 kelas (16,7%). Model bahkan tidak pernah menebak kelas *ripe*, *underripe*, dan *upnormal* dengan benar. Dari grafik loss terlihat loss memang turun, tetapi sangat lambat. Menurut saya penyebabnya adalah learning rate SGD yang terlalu kecil untuk data sesedikit ini. Di notebook asli, model dilatih 79 epoch dengan 106 langkah per epoch (sekitar 8.400 langkah), sedangkan di percobaan saya hanya 8 langkah per epoch (240 langkah total).

### 7.5 Percobaan 2: bobot MobileNet dibekukan dan optimizer Adam

Untuk memperbaikinya, saya mencoba setting lain:

- bobot MobileNet dibekukan (`trainable = False`), jadi yang dilatih hanya lapisan klasifikasi di atasnya;
- lapisan Dense disederhanakan menjadi satu lapisan 512 neuron;
- optimizer diganti Adam dengan learning rate 0,001.

![Kode percobaan 2](images/07_kode_percobaan2.png)

![Hasil percobaan 2](images/08_hasil_percobaan2.png)

Akurasi validasi naik menjadi **59,3%** (macro F1 0,59). Kelas *emptybunch* dan *ripe* paling mudah dikenali (F1 0,70), sedangkan *upnormal* (buah abnormal) paling sulit (F1 0,32) dan sering tertukar dengan *emptybunch* dan *unripe*. Di sisi lain, akurasi latih sudah mencapai 100% sejak epoch ke-9 sementara akurasi validasi tertahan di sekitar 55–65%. Ini tanda jelas bahwa model **overfitting**, karena data latihnya hanya 242 gambar.

### 7.6 Ringkasan hasil

| Percobaan | Setting | Akurasi latih | Akurasi validasi | Macro F1 |
|---|---|---|---|---|
| Notebook asli (dataset lengkap, dari output repositori) | SGD lr 0,0001, 79 epoch | ±90% | ±74% (uji 73%) | 0,70 |
| Percobaan 1 (sampel 301 gambar) | SGD lr 0,0001, 30 epoch | 34,7% | 13,6% | 0,12 |
| Percobaan 2 (sampel 301 gambar) | Base dibekukan + Adam lr 0,001, 30 epoch | 100% | 59,3% | 0,59 |

Kesimpulan dari uji coba ini: (1) kode repositori perlu disesuaikan dulu agar bisa berjalan di Colab; (2) setting optimizer sangat berpengaruh, karena dengan data dan model yang sama akurasi bisa naik dari 13,6% menjadi 59,3% hanya dengan mengganti optimizer dan membekukan bobot; dan (3) dengan data sesedikit ini model cepat overfitting, sehingga hasil terbaik di repositori (73%) hanya bisa didekati jika memakai dataset lengkap, augmentasi yang lebih banyak, atau regularisasi seperti dropout.

## 8. Sumber

1. Suharjito, Junior, F. A., Koeswandy, Y. P., Debi, Nurhayati, P. W., Asrol, M., & Marimin. (2023). *Annotated Datasets of Oil Palm Fruit Bunch Piles for Ripeness Grading Using Deep Learning.* Scientific Data, 10, 72. DOI: [10.1038/s41597-023-01958-x](https://doi.org/10.1038/s41597-023-01958-x). Akses terbuka: [PMC9899224](https://pmc.ncbi.nlm.nih.gov/articles/PMC9899224/)
2. Dataset paper di Science Data Bank: DOI [10.57760/sciencedb.j00001.00713](https://doi.org/10.57760/sciencedb.j00001.00713)
3. Repositori acuan: [github.com/ryanalpha/ripeness-palm-oil](https://github.com/ryanalpha/ripeness-palm-oil)
