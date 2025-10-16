let model; //menyimpan model AI
let prices = [100, 101, 102, 104, 107, 110, 113, 115, 117, 120]; // data dummy
let chart;

// Tampilkan grafik harga
function renderChart(data) {
  const ctx = document.getElementById("stockChart").getContext("2d");
  if (chart) chart.destroy();
  chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.map((_, i) => `Hari ${i + 1}`),
      datasets: [{
        label: "Harga Saham (USD)",
        data,
        borderColor: "blue",
        tension: 0.2, //mengatur kelengkungan garis pada grafik.
        fill: false //mengatur apakah area di bawah garis akan diwarnai (diisi) atau tidak
      }]
    },
    options: { responsive: true }
  });
}

// Buat model AI
function createModel() {
  model = tf.sequential(); // membuat model AI kosong
  model.add(tf.layers.dense({ units: 8, inputShape: [3], activation: "relu" }));
  model.add(tf.layers.dense({ units: 1 }));
  model.compile({ optimizer: "adam", loss: "meanSquaredError" });
  return model;
}

// Siapkan data (3 hari → prediksi hari ke-4)
function prepareData(data) {
  const xs = [];
  const ys = [];
  for (let i = 0; i < data.length - 3; i++) {
    xs.push([data[i], data[i + 1], data[i + 2]]);
    ys.push(data[i + 3]);
  }
  return { xs: tf.tensor2d(xs), ys: tf.tensor2d(ys, [ys.length, 1]) };
}

// Latih model
async function trainModel() {
  document.getElementById("status").innerText = "⏳ Melatih model...";
  model = createModel();
  const { xs, ys } = prepareData(prices);
  await model.fit(xs, ys, {
    epochs: 300, //belajar dari data sebanyak 300 kali pengulangan (putaran)
    batchSize: 4, //memproses masing2 4 data
    shuffle: true,
    callbacks: {
      onEpochEnd: (epoch, logs) => {//melakukan pengecekan
        if (epoch % 50 === 0)//setiap 50 epoch akan ditampilkan status epoch dan loss
          document.getElementById("status").innerText =
            `Epoch ${epoch} - Loss: ${logs.loss.toFixed(4)}`;
      }
    }
  });
  document.getElementById("status").innerText = "✅ Model selesai dilatih!";
  xs.dispose(); //menghapus tensor dari memori untuk menghindari browser menjadi lambat atau crash
  ys.dispose();
}

// Prediksi harga berikutnya
async function predictNext() {
  if (!model) {
    alert("Model belum dilatih!");
    return;
  }

  const last3 = prices.slice(-3); //mengambil 3 data terakhir
  const input = tf.tensor2d([last3], [1, 3]); // Ubah data 3 harga terakhir (last3) jadi tensor 2 dimensi (baris × kolom), supaya bisa dimasukkan ke model AI TensorFlow.js.
  const pred = model.predict(input); 
  const nextPrice = pred.dataSync()[0]; // mengambil hasil prediksi dari tensor pred dan mengakses nilai pertama (indeks 0) dari array yang dihasilkan oleh metode dataSync().

  prices.push(nextPrice);
  renderChart(prices);

  document.getElementById("result").innerHTML =
    `💡 Prediksi harga berikutnya: <b>$${nextPrice.toFixed(2)}</b>`;

  input.dispose();
  pred.dispose();
}

// Event listener tombol
document.getElementById("trainBtn").addEventListener("click", trainModel);
document.getElementById("predictBtn").addEventListener("click", predictNext);

// Jalankan awal
renderChart(prices);
