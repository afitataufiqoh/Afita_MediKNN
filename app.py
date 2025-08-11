# Import Library
from flask import Flask, request, render_template, redirect, url_for, flash, session, jsonify
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import relationship
from datetime import date, datetime
from sqlalchemy import ForeignKey
from flask import make_response
from fpdf import FPDF
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Inisiasi Model
model_knn = joblib.load("knn_model.pkl") 
scaler = joblib.load("scaler_pkl.pkl")
# Inisiasi Database
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+mysqlconnector://root:@localhost/mediknn'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False  
app.secret_key = 'rahasia_anda'

db = SQLAlchemy(app)

# Define Tabel User
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

    patients = relationship('Patient', back_populates='user', cascade="all, delete-orphan")

    def __init__(self, name, email, password):
        self.name = name
        self.email = email
        self.password = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password, password)

# Define Tabel Pasien
class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    nama_pasien = db.Column(db.String(100))
    no_rm = db.Column(db.String(50))
    umur = db.Column(db.String(10))
    jenis_kelamin = db.Column(db.String(10))
    tanggal_lahir = db.Column(db.String(20))
    tanggal_pemeriksaan = db.Column(db.String(20))
    gejala_klinis = db.Column(db.Text)
    tindak_lanjut = db.Column(db.Text)
    rujuk_ke = db.Column(db.String(100))
    obat_antibiotika = db.Column(db.String(100))
    obat_lain = db.Column(db.String(100))
    klasifikasi = db.Column(db.String(100))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    user = relationship('User', back_populates='patients')

with app.app_context():
    db.create_all()

# Membuat Link dan Menampilkan Halaman Index 
@app.route('/')
def index():
    return render_template('index.html')

# Membuat Link Registrasi dan fungsi Daftar Akun
@app.route('/register', methods=['GET', 'POST'])
def register():
    # Mengambil data register dan proses daftar akun
    # Get Menampilkan
    # Post Ngirim data
    if request.method == 'POST':
        name = request.form['name'].strip()
        email = request.form['email'].strip().lower()
        password = request.form['password']

        if User.query.filter_by(email=email).first():
            flash('Email sudah terdaftar. Silakan gunakan email lain.', 'danger')
            return redirect(request.referrer)

        new_user = User(name=name, email=email, password=password)
        db.session.add(new_user)
        db.session.commit()

        flash('Registrasi berhasil! Silakan login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')


# Membuat Link Login dan fungsi Login
@app.route('/login', methods=['POST', 'GET'])
def login():
    if request.method=="POST":
        email = request.form['email']
        password = request.form['password']

        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            return redirect(url_for('dashboard', username=user.name))
        else:
            flash('Email atau password salah!', 'danger')
            return redirect(request.referrer) 
    return render_template('login.html')

GEJALA_LIST =['Batuk', 'Hidung Tersumbat', 'Sakit Tenggorokan', 'Demam', 'Sesak Nafas', 'Pilek', 'Sakit Kepala', 'Suara Serak', 'Nafsu Makan Menurun', 'Mual/Muntah']


# Membuat Link Dashboard dan Menampilkan Data
@app.route('/dashboard/<username>')
def dashboard(username):
    user = User.query.filter_by(name=username).first_or_404()
    data_klasifikasi = Patient.query.order_by(Patient.id.desc()).all()
    GEJALA_LIST = [
        "Batuk", "Hidung tersumbat", "Sakit tenggorokan", "Demam", "Sesak napas",
    "Sakit Kepala/Pusing", "Suara serak", "Pilek", "Nafsu makan menurun", "Mual/Muntah"
    ]
    return render_template("dashboard.html", data=data_klasifikasi, user=user, gejala_list=GEJALA_LIST)

# Membuat Link Klasifikasi dan fungsi klasifikasi
@app.route('/klasifikasi', methods=['POST'])
def klasifikasi():
    gejala_dipilih = request.form.getlist('gejala_klinis')

    fitur_input = [1 if gejala in gejala_dipilih else 0 for gejala in GEJALA_LIST]

    featured_scaler = scaler.transform([fitur_input])

    hasil_klasifikasi = model_knn.predict(featured_scaler)[0]

    # return jsonify({'Hasil': str(hasil_klasifikasi)})

    user_id = session.get('user_id')

    data = Patient(
        nama_pasien=request.form.get('nama_pasien'),
        no_rm=request.form.get('no_rm'),
        umur=request.form.get('umur'),
        jenis_kelamin=request.form.get('jenis_kelamin'),
        tanggal_lahir=request.form.get('tanggal_lahir'),
        tanggal_pemeriksaan=request.form.get('tanggal_pemeriksaan'),
        gejala_klinis=", ".join(gejala_dipilih),
        tindak_lanjut=", ".join(request.form.getlist('tindak_lanjut')),
        rujuk_ke=request.form.get('rujuk_ke'),
        obat_antibiotika=request.form.get('obat_antibiotika'),
        obat_lain=request.form.get('obat_lain'),
        klasifikasi=hasil_klasifikasi,
        user_id=user_id  
    )

    db.session.add(data)
    db.session.commit()

    session['success'] = True
    return redirect(url_for('dashboard', username=session['user_name']))

@app.route('/edit/<int:id>', methods=['POST'])
def edit_pasien(id):
    pasien = Patient.query.get_or_404(id)

    # Ambil list gejala dan tindak lanjut dari form
    gejala_dipilih = request.form.getlist('gejala_klinis[]') or []
    tindak_lanjut_dipilih = request.form.getlist('tindak_lanjut[]') or []

    # Standar referensi gejala
    GEJALA_LIST = [
         "Batuk", "Hidung tersumbat", "Sakit tenggorokan", "Demam", "Sesak napas",
    "Sakit Kepala/Pusing", "Suara serak", "Pilek", "Nafsu makan menurun", "Mual/Muntah"
    ]

    # Buat fitur input berdasarkan gejala yang dicentang
    fitur_input = [1 if gejala in gejala_dipilih else 0 for gejala in GEJALA_LIST]


    # Jalankan model klasifikasi
    hasil_klasifikasi = model_knn.predict([fitur_input])[0]

    # Update field di database
    pasien.nama_pasien = request.form.get('nama_pasien')
    pasien.no_rm = request.form.get('no_rm')
    pasien.umur = request.form.get('umur')
    pasien.jenis_kelamin = request.form.get('jenis_kelamin')
    pasien.tanggal_lahir = request.form.get('tanggal_lahir')
    pasien.tanggal_pemeriksaan = request.form.get('tanggal_pemeriksaan')
    pasien.gejala_klinis = ", ".join(gejala_dipilih)
    pasien.tindak_lanjut = ", ".join(tindak_lanjut_dipilih)
    pasien.rujuk_ke = request.form.get('rujuk_ke')
    pasien.obat_antibiotika = request.form.get('obat_antibiotika')
    pasien.obat_lain = request.form.get('obat_lain')
    pasien.klasifikasi = hasil_klasifikasi
    pasien.user_id = session.get('user_id')

    # Commit ke database
    db.session.commit()

    # # Optional: debug response
    # return jsonify({
    #     'nama_pasien': pasien.nama_pasien,
    #     'no_rm': pasien.no_rm,
    #     'umur': pasien.umur,
    #     'jenis_kelamin': pasien.jenis_kelamin,
    #     'tanggal_lahir': pasien.tanggal_lahir,
    #     'tanggal_pemeriksaan': pasien.tanggal_pemeriksaan,
    #     'gejala_klinis': gejala_dipilih,
    #     'fitur_input': fitur_input,
    #     'klasifikasi': hasil_klasifikasi,
    #     'tindak_lanjut': tindak_lanjut_dipilih,
    #     'rujuk_ke': pasien.rujuk_ke,
    #     'obat_antibiotika': pasien.obat_antibiotika,
    #     'obat_lain': pasien.obat_lain
    # })

    session['success-edit'] = True
    return redirect(url_for('dashboard', username=session['user_name']))

# Membuat Link Dashboard dan Menampilkan Data
@app.route('/hapus/<int:id>')
def hapus_pasien(id):
    user_id = session.get('user_id')
    pasien = Patient.query.get_or_404(id)
    db.session.delete(pasien)
    db.session.commit()
    session['successhapus'] = True  
    return redirect(url_for('dashboard', username=session['user_name']))

def center_multicell(pdf, text, width):
    page_width = pdf.w - 2 * pdf.l_margin
    x = pdf.get_x() + (page_width - width) / 2
    y = pdf.get_y()
    pdf.set_xy(x, y)
    pdf.multi_cell(width, 7, text, align='C')

# Membuat Surat PDF
@app.route('/cetak/<int:id>')
def cetak_pasien(id):
    pasien = Patient.query.get_or_404(id)
    user = User.query.get(pasien.user_id) 

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Times", size=12)

    logo_path = os.path.join("static", "logo.png")
    # logo_rs = os.path.join("static", "rumahsakit.png")
    pdf.image(logo_path, x=10, y=10, w=20)
    # pdf.image(logo_rs, x=180, y=10, w=20)

    pdf.set_font("Times", 'B', 14)
    center_multicell(pdf, "PEMERINTAH KABUPATEN JEMBER", 120)
    center_multicell(pdf, "DINAS KESEHATAN", 120)
    center_multicell(pdf, "PUSKESMAS SUKORAMBI", 120)
    pdf.set_font("Times", '', 12)
    center_multicell(pdf, "Jl. Mujahir No. 2 Sukorambi, Jember, Jawa Timur, 68151", 120)
    pdf.set_font("Times", '', 12)

    telepon_text = "Telepon (0331) 480431, pos-el "
    email_text = "puskesmassukorambi123@gmail.com "

    telepon_width = pdf.get_string_width(telepon_text) + 2
    email_width = pdf.get_string_width(email_text) + 2
    space_between = 10

    total_width = telepon_width + space_between + email_width
    page_width = pdf.w - 2 * pdf.l_margin
    start_x = (page_width - total_width) / 2 + pdf.l_margin

    pdf.set_x(start_x)

    pdf.set_text_color(0, 0, 0)
    pdf.cell(telepon_width, 10, telepon_text, ln=0)

    pdf.set_text_color(0, 0, 255)
    pdf.cell(email_width, 10, email_text, ln=1)
    pdf.set_text_color(0,0,0)
    y = pdf.get_y()

    pdf.set_line_width(1)  
    pdf.line(10, y +2,200,y+2)

    pdf.ln(6)
    pdf.set_font("Times", 'B', 14)
    pdf.cell(0, 10, "Formulir Triase Penyakit ISPA", ln=True, align='C')

    pdf.ln(6)
    pdf.set_font("Times", '', 12)
    pdf.cell(0, 10, f"No. RM: {pasien.no_rm}", ln=True)
    pdf.cell(0, 10, f"Nama Pasien: {pasien.nama_pasien}", ln=True)
    pdf.cell(0, 10, f"Umur: {pasien.umur} tahun", ln=True)
    pdf.cell(0, 10, f"Jenis Kelamin: {pasien.jenis_kelamin}", ln=True)
    pdf.cell(0, 10, f"Tanggal Lahir: {pasien.tanggal_lahir}", ln=True)
    pdf.cell(0, 10, f"Tanggal Pemeriksaan: {pasien.tanggal_pemeriksaan}", ln=True)

    pdf.ln(5)
    pdf.set_font("Times", 'B', 12)
    pdf.cell(0, 10, "Gejala Klinis:", ln=True)
    pdf.set_font("Times", '', 12)
    pdf.multi_cell(0, 10, pasien.gejala_klinis)

    pdf.ln(5)
    pdf.set_font("Times", 'B', 12)
    pdf.cell(0, 10, "Tindak Lanjut:", ln=True)
    pdf.set_font("Times", '', 12)
    pdf.multi_cell(0, 10, pasien.tindak_lanjut or "-")

    pdf.ln(5)
    pdf.set_font("Times", 'B', 12)
    pdf.cell(0, 10, "Riwayat Obat yang Pernah Dikonsumsi:", ln=True)
    pdf.set_font("Times", '', 12)
    pdf.cell(0, 10, f"Antibiotika: {pasien.obat_antibiotika or '-'}", ln=True)
    pdf.cell(0, 10, f"Obat Lain: {pasien.obat_lain or '-'}", ln=True)

    pdf.ln(5)
    pdf.set_font("Times", 'B', 12)
    pdf.cell(0, 10, "Klasifikasi:", ln=True)
    pdf.set_font("Times", '', 12)
    pdf.cell(0, 10, f"{pasien.klasifikasi or '-'}", ln=True)

    pdf.set_font("Times", 'B', 12)
    pdf.cell(190, 10, "Penanggung Jawab:", ln=True, align='R')
    pdf.set_font("Times", '', 12)
    pdf.cell(190, 10, user.name if user else "Tidak Diketahui", ln=True, align='R')

    response = make_response(pdf.output(dest='S').encode('latin1'))
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = f'inline; filename=deteksi_ispa_{pasien.no_rm}.pdf'
    return response

# Membuat fungsi Logout
@app.route('/logout')
def logout():
    session.clear()
    flash('Berhasil logout!', 'success')
    return redirect(url_for('login'))

if __name__=="__main__":
    app.run(debug=True)

