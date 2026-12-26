# RoV-KNN-Skin-Classifier

RoV Skin KNN Classifier คือโปรเจกต์ภาษาไทย/Python ที่ใช้ **ResNet18** ดึง embedding (แบบ L2-normalized) ร่วมกับ **K-Nearest Neighbors (KNN)** เพื่อจับคู่และจำแนกภาพสกินจากเกม Arena of Valor (RoV) โดยเปรียบเทียบการประมวลผลระหว่างโหมด **RGB** และ **Grayscale** ด้วยระยะทางแบบ cosine distance บันทึกผลเป็นไฟล์ `.csv` และ Markdown พร้อมสร้างกราฟเปรียบเทียบ[cite: 12, 13, 14, 15]

### การตั้งค่าชุดข้อมูลและการทดลอง

| รายการ | รายละเอียด |
| --- | --- |
| โมเดลหลัก (Backbone) | `ResNet18` ที่เทรนมาแล้ว (`ResNet18_Weights.DEFAULT`, เปลี่ยนชั้นสุดท้ายเป็น `Identity`) |
| การปรับขนาดเวกเตอร์ | L2-normalized embeddings |
| ขนาดภาพนำเข้า | `224 x 224` พร้อม normalize ตามค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของ ImageNet |
| โหมดที่เปรียบเทียบ | `rgb` และ `grayscale` (`Grayscale(num_output_channels=3)`) |
| อัลกอริทึม | `KNeighborsClassifier`, `metric="cosine"`, `n_neighbors=1` (บันทึก Top-3 เพื่อนบ้านใกล้เคียง) |
| โฟลเดอร์ภาพทดสอบ | `test_skins/` (รองรับ `.jpg`, `.jpeg`, `.png`, `.webp`) |
| ไฟล์ผลลัพธ์รอบปัจจุบัน | `predictions_rgb.csv`, `predictions_grayscale.csv`, `summary_table.md`, `rgb_vs_grayscale_distance.png` |
| การประเมินเพิ่มเติม | มี `outputs/ground_truth.csv` (`test_file,true_hero`) จะสร้าง Confusion Matrix แบบ normalize ตามแถวให้อัตโนมัติ[cite: 12, 13, 14, 15] |

โปรเจกต์นี้เน้นการค้นหาภาพอ้างอิงที่ใกล้เคียงที่สุดจากฐานข้อมูลในเครื่อง ไม่ใช่การพยากรณ์ความน่าจะเป็นหลายคลาสแบบสอบเทียบแล้ว[cite: 12, 13]

## โครงสร้างโปรเจกต์

```text
rov_knn_project/
|-- train_knn.py                      ## สคริปต์รวมการเทรน ทำนาย พล็อตกราฟ และสรุปผล
|-- dataset/                          ## โฟลเดอร์ภาพสกินอ้างอิงแยกตามฮีโร่
|-- test_skins/                       ## ภาพทดสอบสำหรับทำนาย
|-- outputs/
|   |-- predictions_rgb.csv           ## ผลทำนายโหมด RGB และ JSON ของ Top-3
|   |-- predictions_grayscale.csv     ## ผลทำนายโหมด Grayscale และ JSON ของ Top-3
|   |-- summary_table.md              ## ตารางสรุปผลแบบ Markdown
|   `-- rgb_vs_grayscale_distance.png ## กราฟเปรียบเทียบ Top-1 cosine distance
|-- requirements.txt                  ## รายการแพ็กเกจ Python
|-- .gitignore                        ## ยกเว้นสภาพแวดล้อมจำลองและไฟล์แคช
`-- README.md
```

รัน `python train_knn.py` เพื่อสกัด embedding ทั้งโหมด RGB และ Grayscale บันทึกไฟล์ CSV ทั้งสองชุด สร้างกราฟระยะทาง และอัปเดต `summary_table.md`[cite: 12, 13, 14, 15]

### ผลการจำแนกและค้นหา

ไฟล์ผลลัพธ์รอบปัจจุบันมีภาพทดสอบ 1 ไฟล์ (`images (15).jpeg`) ค่าระยะทาง cosine distance ยิ่งน้อยยิ่งใกล้เคียงกับภาพอ้างอิงมากขึ้น[cite: 12, 13, 14, 15]

| test_file | RGB pred | RGB dist | Grayscale pred | Grayscale dist |
| --- | --- | ---: | --- | ---: |
| `images (15).jpeg` | Krixi | 0.3053 | Krixi | 0.2443 |[cite: 12, 13, 15]

ทั้งสองโหมดทำนาย `images (15).jpeg` เป็น **Krixi** เหมือนกัน การเปลี่ยนจาก RGB เป็น Grayscale ทำให้ระยะทาง Top-1 ลดลงจาก `0.3053` เหลือ `0.2443` (ต่างกัน `0.0610`)[cite: 12, 13, 14, 15]

<table>
  <tr>
    <td align="center">
      <img src="outputs/rgb_vs_grayscale_distance.png" alt="RoV Skin KNN: RGB vs Grayscale Distance">
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>Top-1 Cosine Distance (RGB เทียบกับ Grayscale)</b><br/>
      ค่ายิ่งต่ำยิ่งหมายถึงความใกล้เคียงกับเพื่อนบ้านในปริภูมิ embedding สูงขึ้น
    </td>
  </tr>
</table>

### เพื่อนบ้านใกล้เคียง 3 อันดับแรก (`images (15).jpeg`)

| ลำดับ | ตัวเลือกโหมด RGB | ระยะทาง RGB | ตัวเลือกโหมด Grayscale | ระยะทาง Grayscale |
| ---: | --- | ---: | --- | ---: |
| 1 | `Krixi/images (4).jpeg` (Krixi) | 0.3053 | `Krixi/c22e9e559ea25f728071ae0e832556ca.png` (Krixi) | 0.2443 |
| 2 | `Florentino/Lavender_Fantasy_Florentino.webp` (Florentino) | 0.3078 | `Florentino/Lavender_Fantasy_Florentino.webp` (Florentino) | 0.2486 |
| 3 | `Krixi/c22e9e559ea25f728071ae0e832556ca.png` (Krixi) | 0.3120 | `Krixi/images (5).jpeg` (Krixi) | 0.2578 |[cite: 12, 13]

ในทั้งสองโหมด `Florentino/Lavender_Fantasy_Florentino.webp` ติดอันดับ 2 และมีระยะห่างจากอันดับ 1 ของ Krixi เพียงเล็กน้อย (ห่างกัน `0.0025` ใน RGB และ `0.0043` ใน Grayscale)[cite: 12, 13]

## เทคโนโลยีที่ใช้

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## การติดตั้งและการรัน

### 1. เตรียมสภาพแวดล้อม

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### 2. ติดตั้งแพ็กเกจ

```bash
pip install -r requirements.txt
```

### 3. รันโปรเจกต์

```bash
python train_knn.py
```

ไฟล์ภายใต้ `outputs/` จะถูกสร้างและเขียนทับใหม่อัตโนมัติเมื่อรันซ้ำ ส่วนการสร้าง Confusion Matrix จะถูกข้ามหากยังไม่มีไฟล์ `outputs/ground_truth.csv` ที่มีคอลัมน์ `true_hero`[cite: 12, 13, 14, 15]

## สรุปผล

จากภาพทดสอบ `images (15).jpeg` ในรอบปัจจุบัน โมเดล ResNet18 ร่วมกับ cosine 1-NN ทำนายเป็น **Krixi** ได้ทั้งโหมด RGB (`0.3053`) และ Grayscale (`0.2443`) แม้ Grayscale จะช่วยลดระยะทาง Top-1 ลงได้ แต่ส่วนต่างที่แคบกับ `Florentino/Lavender_Fantasy_Florentino.webp` สะท้อนว่าโทนสีหรือสไตล์ของสกินที่คล้ายกันยังทำให้เกิดผู้สมัครใกล้เคียงได้ การเพิ่มจำนวนภาพทดสอบ ใส่ `outputs/ground_truth.csv` และทดลองค่า `K` ที่หลากหลายขึ้นจะช่วยให้ประเมินผลได้ครอบคลุมยิ่งขึ้น[cite: 12, 13, 14, 15]

## อ้างอิง

[1] [ผลทำนาย RGB](outputs/predictions_rgb.csv), [ผลทำนาย Grayscale](outputs/predictions_grayscale.csv) และ [ตารางสรุป Markdown](outputs/summary_table.md) ไฟล์ผลลัพธ์ในเครื่องที่สร้างจาก `train_knn.py`[cite: 12, 13, 14, 15]

---

Research | Teaching | Innovation